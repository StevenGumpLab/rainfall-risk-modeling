"""T15：以 22 的县日设计、07 原日期、08 双标签、DataV 驻地和 03d 人口构造
预设情景，与 22 后验和 23 阈值比较。24 的同日结果用于核对 LOCO 容差。
输出 robustness.csv/md；各项改变及其理由见 METHOD。缓存以实际拟合数据校验。
"""
import hashlib
import inspect
import json
import os
from pathlib import Path
import runpy
from time import monotonic

import numpy as np
import pandas as pd
import pymc as pm
from scipy.special import expit, logit
from sklearn.preprocessing import StandardScaler
import xarray as xr

S = Path(__file__).resolve().parent
final = runpy.run_path(str(S / "22_final_fit.py"))
threshold = runpy.run_path(str(S / "23_thresholds.py"))
B = final["bayes"]
OUT = final["OUT"]
P = final["loco"]["P"]
CACHE = OUT / "_t15_cache"
TR, ANT = "lr_rain_max_3h", "lr_rain_prev_7d"
DIST = "dist_city_seat_km"
POP = "log1p_pop_steep500"
METHOD = '# 稳健性分析\n\n## 方法\n\n以 22 的 183 县数据、固定变量及先验重拟合，四链各预热及保留 1000 次，目标接受率 0.90，按变更 4 重试并检查严格收敛。种子 42。R1 按 12 的 DataV center 大圆距离加入标准化协变量，预测固定为全省县中位数。R2 换严格标签。R3 对距离最高四分位县的正例在原 Bernoulli 似然上用 Potential 补加 (权重−1) 倍对数似然。R4 拆开 07 合并的原始日期，按原日期去重重建汛期宽标签。R5 对 M 将 log 总人口换成 log1p 陡坡 500 m 缓冲人口，以保留零人口县；并列原 M 与主 C2。\n\n前期中位数档取各县完整汛期前 7 天雨量中位数，全省再取县中位数。全省地形、暴露各取县中位数，以 20 点 Gauss–Hermite 对市州及县随机截距积分，逐抽样在 0–200 mm 求根，以有解抽样给等尾 90% 区间。各县按实际协变量（R1 距离固定）、已见两级效应与正斜率抽样反解，比较 2% 阈值中位数的 Spearman 相关及最低 20 县重合数。三档概率为 1%、2%、5%。\n\nLOCO 决策以汛期内同县日期计数。容差命中触发日 TP 可多次对应同一事件，FP 为未命中触发日。FN 为本日及前后一天均未触发的出险县日，另报去重命中事件数及其占 136 个事件的比例。净收益 = (TP − FP × pt/(1−pt))/24156；其容差版本反映触发日计分。全部情景仅用于稳健性分析。\n'


def get_data():
    d = final["dataset"]()
    extra = pd.read_csv(P / "model_table.csv", usecols=["adcode","date","name","flood_damage"])
    d = d.merge(extra, on=["adcode","date"], validate="one_to_one")
    assert len(d) == 24156 and d.flood_damage.sum() == 129 and d.flood_damage.le(d.flood).all()
    reporting = runpy.run_path(str(S / "12_reporting_bias_diag.py"))
    county = d.groupby("adcode").city_code.first()
    cities = reporting["centers"](510000)
    seats = {k:v for c in county.unique() for k,v in reporting["centers"](c).items()}
    dist = pd.Series({k:reporting["distance"](seats[k], cities[c]) for k,c in county.items()})
    d[DIST] = d.adcode.map(dist)
    d["remote"] = d[DIST] >= dist.quantile(.75)
    assert d.loc[d.remote,"adcode"].nunique() == 46
    pop = pd.read_csv(S.parent / "data/raw/gee/sichuan_county_worldpop2025_buffer.csv").set_index("adcode",verify_integrity=True)
    assert pop.pop2025_steepbuf500.ge(0).all()
    d[POP] = np.log1p(d.adcode.map(pop.pop2025_steepbuf500))
    ev = pd.read_csv(P / "events_county_day.csv")
    dates = ev.assign(date_raw=ev.date_raw.str.split(";")).explode("date_raw")
    assert len(dates) == ev.n_records.sum() and dates.date_raw.notna().all()
    key = pd.MultiIndex.from_frame(d[["adcode","date"]])
    assert np.array_equal(key.isin(pd.MultiIndex.from_frame(ev[["adcode","date"]])),d.flood)
    d["raw_flood"] = key.isin(pd.MultiIndex.from_frame(dates[["adcode","date_raw"]])).astype(int)
    assert d.notna().all().all()
    return d


def model(data, case):
    if case != "R1":
        graph, _, sc = B["build"](data, "M" if case == "R5" else "C2")
        if case.startswith("R3_"):
            ix = np.flatnonzero(data.remote & data.flood.eq(1))
            weight = float(case.split("_")[1])
            with graph:
                logp = pm.logp(graph["event"], data.flood.to_numpy())
                pm.Potential("extra_remote_positive", (weight-1)*logp[ix].sum())
        return graph, sc
    cols = [TR, ANT, DIST]
    sc = StandardScaler().fit(data[cols])
    cities, ci = np.unique(data.city_code, return_inverse=True)
    counties, co = np.unique(data.adcode, return_inverse=True)
    with pm.Model(coords=dict(city=cities,county=counties,term=cols)) as graph:
        alpha = pm.Normal("alpha",logit(.005),1.5)
        beta = pm.Normal("beta",0,1,dims="term")
        eta = alpha + pm.math.dot(sc.transform(data[cols]),beta)
        for level, ix in [("city",ci),("county",co)]:
            sigma = pm.HalfNormal("sigma_"+level,1)
            raw = pm.Normal("z_"+level,0,1,dims=level)
            eta = eta + pm.Deterministic("u_"+level,sigma*raw,dims=level)[ix]
        pm.Bernoulli("event",logit_p=eta,observed=data.flood.to_numpy())
    return graph, sc


def cached_fit(data, case, seed, sampler=None):
    CACHE.mkdir(exist_ok=True)
    path = CACHE / f"{case}_{seed}.nc"
    digest = hashlib.sha256(pd.util.hash_pandas_object(data,index=True).values.tobytes())
    digest.update(repr(tuple(data.columns)).encode())
    digest.update(inspect.getsource(model).encode())
    digest.update((final["loco"]["FROZEN"]/"18_bayes_cv.py").read_bytes())
    signature = digest.hexdigest()
    if not path.exists():
        graph, sc = model(data,case)
        history = []
        if sampler is None:
            fit, _ = B["sample"](graph,seed,1000,history,scheme="T15",model=case)
            assert history[-1]["converged_strict"], history[-1]
        else:
            fit = sampler(graph,seed,history,case)
        fit.attrs.update(signature=signature,history=json.dumps(history),
                         scaler_columns=",".join(sc.feature_names_in_),scaler_mean=sc.mean_,scaler_scale=sc.scale_)
        tmp = path.with_suffix(".tmp")
        fit.to_netcdf(tmp,engine="h5netcdf")
        os.replace(tmp,path)
    fit = xr.open_datatree(path,engine="h5netcdf")
    assert fit.attrs["signature"] == signature
    return fit


def county_frame(data):
    g = data.groupby("adcode")
    base = g.first()
    base["ant_mm"] = g.rain_prev_7d.median()
    return base


def equation(b, sc, s, terms):
    def z(col, value):
        mu, sd = sc[col]
        return (value-mu)/sd
    beta = dict(zip(terms, s["beta"].T,strict=True))
    offset = s["alpha"] + beta[ANT]*z(ANT,np.log1p(b["ant_mm"]))
    slope = beta[TR].copy()
    for col in terms[2:]:
        if col == "trigger_x_susc_mtn":
            slope += beta[col]*z("susc_mtn_tr",b["susc_mtn_tr"])
        else:
            offset = offset + beta[col]*z(col,b[col])
    return offset,slope


def boundaries(fit, base, province_ant, targets):
    s = B["posterior_arrays"](fit)
    sc = threshold["scale"](fit)
    terms = list(fit.posterior.term.values)
    ref = base.median(numeric_only=True)
    ref["ant_mm"] = province_ant
    offset,slope = equation(ref,sc,s,terms)
    mu,sd = sc[TR]
    nodes,w = np.polynomial.hermite.hermgauss(20)
    noise = np.sqrt(2)*np.hypot(s["sigma_city"],s["sigma_county"])[:,None]*nodes
    def probability(lograin):
        eta = offset + slope*(lograin-mu)/sd
        return expit(eta[:,None]+noise) @ (w/np.sqrt(np.pi))
    province = []
    for p in targets:
        ok = (slope>0) & (probability(0)<=p) & (probability(np.log1p(200))>=p)
        lo = np.zeros(len(slope))
        hi = np.full_like(lo,np.log1p(200))
        for _ in range(43):
            mid = (hi+lo)/2
            below = probability(mid)<p
            lo,hi = np.where(below,mid,lo),np.where(below,hi,mid)
        np.testing.assert_allclose(probability(mid)[ok],p,atol=1e-10,rtol=0)
        assert ok.any()
        q = np.quantile(np.expm1(mid[ok]),[.05,.5,.95])
        province.append(dict(p=p,p05=q[0],median=q[1],p95=q[2],valid_draws=ok.sum()))
    counties = []
    for code,b in base.iterrows():
        offset,slope = equation(b,sc,s,terms)
        for level,k in [("county",code),("city",b.city_code)]:
            ix = fit.posterior[level].to_index().get_loc(k)
            offset = offset + s["u_"+level][:,ix]
        lo,mid,hi,frac = threshold["solve"](.02,offset,slope,sc[TR])
        counties.append(dict(adcode=code,p05=lo,median=mid,p95=hi,positive_share=frac))
    return pd.DataFrame(province),pd.DataFrame(counties).set_index("adcode")


def tolerance(d):
    pred = pd.read_csv(OUT / "loco_predictions.csv")
    pred = d[["adcode","date","flood"]].merge(pred,on=["adcode","date","flood"],validate="one_to_one")
    pred = pred.sort_values(["adcode","date"])
    assert len(pred)==24156 and pred.groupby("adcode").size().eq(132).all()
    dates = pd.to_datetime(pred.date).groupby(pred.adcode).diff().dropna()
    assert dates.dt.total_seconds().eq(86400).all() and pred.C2_marg.between(0,1).all()
    def expand(a):
        out = a.copy()
        out[:,1:] |= a[:,:-1]
        out[:,:-1] |= a[:,1:]
        return out
    y = pred.flood.to_numpy(bool).reshape(183,132)
    check = pd.read_csv(OUT/"decision_curves.csv").query("model=='C2'").set_index("p_t")
    rows = []
    for p in [.01,.02,.05]:
        signal = (pred.C2_marg>=p).to_numpy().reshape(y.shape)
        for days in [0,1]:
            hits = (signal & (expand(y) if days else y)).sum()
            found = (y & (expand(signal) if days else signal)).sum()
            fp,fn = signal.sum()-hits,y.sum()-found
            nb = (hits-fp*p/(1-p))/y.size
            if days==0:
                np.testing.assert_allclose([hits,fp,fn,nb],check.loc[p,["TP","FP","FN","NB"]].to_numpy(dtype=float))
            rows.append(dict(p=p,days=days,TP=hits,FP=fp,FN=fn,event_hits=found,event_recall=found/y.sum(),NB=nb))
    return pd.DataFrame(rows)


def main():
    start = monotonic()
    report = OUT/"robustness.md"
    report.write_text(METHOD)
    d = get_data()
    base = county_frame(d)
    old = pd.read_csv(P/"thresholds_county.csv").query("p_star==.02 and antecedent=='median'").set_index("adcode")
    refs = {"C2":old.threshold_median_mm}
    tables = {k:[] for k in ["diagnostics","coefficient","province","ranking"]}
    for case in ["C2","M","R1","R2","R3_1.5","R3_2","R3_3","R4","R5"]:
        data = d.copy()
        if case=="R2":
            data["flood"] = d.flood_damage
        if case=="R4":
            data["flood"] = d.raw_flood
        if case=="R5":
            data["log_pop2025"] = d[POP]
        frame = county_frame(data)
        frame[DIST] = base[DIST].median()
        baseline = case in ["C2","M"]
        with (xr.open_datatree(OUT/f"posterior_final_{case}.nc",engine="h5netcdf") if baseline else cached_fit(data,case,42)) as fit:
            if baseline:
                _,diag = B["diagnostics"](fit)
                history = [dict(seed=42,attempt=1,converged_strict=True,**diag)]
            else:
                history = json.loads(fit.attrs["history"])
            for entry in history:
                tables["diagnostics"].append(dict(case=case,events=int(data.flood.sum()),**entry))
            s = B["posterior_arrays"](fit)
            params = dict(zip(fit.posterior.term.values,s["beta"].T,strict=True))
            if case=="R5":
                params[POP] = params.pop("log_pop2025")
            for name,values in (params | {k:s[k] for k in ["sigma_city","sigma_county"]}).items():
                lo,med,hi = np.quantile(values,[.05,.5,.95])
                tables["coefficient"].append(dict(case=case,term=name,mean=values.mean(),p05=lo,median=med,p95=hi))
            province,county = boundaries(fit,frame,base.ant_mm.median(),[.01,.02,.05])
            tables["province"].extend(province.assign(case=case).to_dict("records"))
            if case=="C2":
                np.testing.assert_allclose(county["median"],refs["C2"].loc[county.index],rtol=1e-12)
            if case=="M":
                refs["M"] = county["median"].copy()
            for ref in (["C2","M"] if case in ["M","R5"] else ["C2"]):
                estimate,reference = county["median"],refs[ref]
                tables["ranking"].append(dict(case=case,reference=ref,r=estimate.corr(reference,method="spearman"),
                    overlap20=len(set(estimate.nsmallest(20).index)&set(reference.nsmallest(20).index))))
    frames = {k:pd.DataFrame(v) for k,v in tables.items()}
    frames["tolerance"] = tolerance(d)
    pd.concat([f.assign(section=k) for k,f in frames.items()],ignore_index=True).to_csv(OUT/"robustness.csv",index=False)
    lines = [METHOD,f"缓冲人口为零共 {base[POP].eq(0).sum()} 县。偏远县 {base.remote.sum()} 个，其中被报道出险县日 {d.loc[d.remote,'flood'].sum()} 个。",
             "参数为标准化尺度的后验均值、中位数及等尾 90% 区间，阈值单位为毫米。"]
    for key,title in zip(frames,["采样诊断","系数与随机效应标准差","全省边际阈值","县级排序对比","同日及前后一天容差"],strict=True):
        lines.extend(["","## "+title,"",*final["table"](frames[key])])
    cuts = frames["province"].query("p == 0.02").set_index("case")["median"]
    lines += ["",f"主 C2 的 2% 阈值为 {cuts['C2']:.2f} mm。偏远县正例加权 1.5、2、3 倍时依次为 "
              f"{cuts['R3_1.5']:.2f}、{cuts['R3_2']:.2f}、{cuts['R3_3']:.2f} mm。"
              f"恢复原始日期后有 {int(d.raw_flood.sum())} 个出险县日，2% 阈值为 {cuts['R4']:.2f} mm。",
              f"七次情景拟合（含各次重试）累计采样和诊断 {frames['diagnostics'].seconds.sum():.1f} 秒。"]
    lines += ["",f"本次执行（已有后验可复用）用时 {monotonic()-start:.1f} 秒。建议清单条目：27｜预设稳健性情景、边际临界雨量与 LOCO 日期容差。"]
    report.write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
