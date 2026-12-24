"""读取 15 的训练县日表、固定分折和 16 的选窗。主模型 M 和仅雨量 C2
使用非中心化 PyMC NUTS；新地区按每抽样两层方差之和做 20 点 Gauss–Hermite
求积，同时保留置零敏感性概率。随机五折使用已见单元的后验效应。
输出 bayes_cv 报告、逐折指标和 M/C2 折外概率，按预先定义判定 H1/H3/H4。
"""
import hashlib
import json
import os
from tempfile import NamedTemporaryFile
from pathlib import Path
import runpy
from time import monotonic

import arviz_stats as azs
import numpy as np
import pandas as pd
import pymc as pm
from scipy.special import expit, logit
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

SCRIPTS = Path(__file__).resolve().parent
cv = runpy.run_path(str(SCRIPTS/"15_cv_design.py"))
P, OUT = cv["P"], cv["OUT"]


def load_data():
    d = pd.read_csv(P/"train_analysis.csv")
    cv["check_training"](d)
    selected = json.loads((P/"selected_window.json").read_text())
    assert selected == dict(trigger="lr_rain_max_3h",antecedent="lr_rain_prev_7d")
    return d


def build(train, kind):
    cols = ["lr_rain_max_3h","lr_rain_prev_7d"]
    if kind == "M":
        cols += ["susc_mtn_tr","susc_flat_tr","log_pop2025"]
    assert kind in ("M","C2")
    sc = StandardScaler().fit(train[cols])
    def design(frame):
        z = sc.transform(frame[cols])
        if kind == "M":
            z = np.column_stack([z[:,:4],z[:,0]*z[:,2],z[:,4]])
        return z
    z = design(train)
    cities, ci = np.unique(train.city_code,return_inverse=True)
    counties, co = np.unique(train.adcode,return_inverse=True)
    names = cols[:4]+["trigger_x_susc_mtn",cols[-1]] if kind=="M" else cols
    with pm.Model(coords=dict(city=cities,county=counties,term=names)) as model:
        alpha = pm.Normal("alpha",logit(.005),1.5)
        beta = pm.Normal("beta",0,1,dims="term")
        effects = []
        for level, index in [("city",ci),("county",co)]:
            sigma = pm.HalfNormal("sigma_"+level,1)
            raw = pm.Normal("z_"+level,0,1,dims=level)
            effect = pm.Deterministic("u_"+level,sigma*raw,dims=level)
            effects.append(effect[index])
        eta = alpha + pm.math.dot(z,beta) + effects[0] + effects[1]
        pm.Bernoulli("event",logit_p=eta,observed=train.flood.to_numpy())
    return model, design, sc


def diagnostics(fit):
    post = fit.posterior.dataset
    sets = [azs.rhat(post),azs.ess(post,method="bulk"),azs.ess(post,method="tail")]
    rows = []
    for name, var in post.data_vars.items():
        dims = [dim for dim in var.dims if dim not in ["chain","draw"]]
        assert len(dims)<=1
        labels = var[dims[0]].values if dims else [""]
        for i,label in enumerate(labels):
            vals = [float(np.ravel(ds[name].values)[i]) for ds in sets]
            rows.append((name,str(label),*vals))
    table = pd.DataFrame(rows,columns=["parameter","unit","rhat","bulk","tail"])
    assert np.isfinite(table[["rhat","bulk","tail"]]).all().all()
    diag = dict(rhat=table.rhat.max(),bulk=table.bulk.min(),tail=table["tail"].min(),
                divergences=int(fit.sample_stats.diverging.sum()))
    return table,diag


def sample(graph, seed, draws, history, **tags):
    schedule = [(draws,.9),(2000,.97)]
    for attempt,(tune,target) in enumerate(schedule,1):
        start = monotonic()
        with graph:
            fit = pm.sample(chains=4,cores=4,tune=tune,draws=draws,random_seed=seed,
                            target_accept=target,nuts_sampler="pymc",progressbar=False,blas_cores=4,
                            compute_convergence_checks=False)
        table, diag = diagnostics(fit)
        row = dict(**tags,attempt=attempt,tune=tune,draws=draws,target=target,seed=seed,
                   seconds=monotonic()-start,**diag)
        row["converged_strict"] = bool(diag["rhat"]<1.01 and min(diag["bulk"],diag["tail"])>400 and diag["divergences"]==0)
        history.append(row)
        print(row,flush=True)
        if attempt==2 and tags["scheme"]!="full" and diag["divergences"]>0:
            schedule.append((3000,.99))
        if row["converged_strict"] or (attempt==3 and diag["divergences"]>0):
            return fit,table
    raise RuntimeError(f"两次收敛检查未过，暂停：{history[-2:]}")


def posterior_arrays(fit):
    post = fit.posterior.dataset.stack(s=("chain","draw"))
    return {k:post[k].transpose("s",...).values for k in post.data_vars}


def predict(fit, x, frame, seen):
    s = posterior_arrays(fit)
    nodes,weights = np.polynomial.hermite.hermgauss(20)
    scale = np.sqrt(2*(s["sigma_city"]**2+s["sigma_county"]**2))
    cond, marg = [], []
    if seen:
        ci = pd.Index(fit.posterior.city.values).get_indexer(frame.city_code)
        co = pd.Index(fit.posterior.county.values).get_indexer(frame.adcode)
        assert min(ci.min(),co.min())>=0
    else:
        assert not frame.city_code.isin(fit.posterior.city.values).any()
        assert not frame.adcode.isin(fit.posterior.county.values).any()
    for start in range(0,len(x),128):
        sl = slice(start,start+128)
        eta = s["alpha"][:,None]+s["beta"] @ x[sl].T
        if seen:
            eta += s["u_city"][:,ci[sl]]+s["u_county"][:,co[sl]]
        cond.extend(expit(eta).mean(axis=0))
        if not seen:
            mean = sum(w*expit(eta+(node*scale)[:,None]).mean(axis=0) for node,w in zip(nodes,weights))
            marg.extend(mean/np.sqrt(np.pi))
    return np.asarray(cond),np.asarray(marg)


def markdown(frame):
    return runpy.run_path(str(SCRIPTS/"17_controls_cv.py"))["md_table"](frame)


def evaluate(d, kind, scheme, rep, fold, tr, va, draws, history, fingerprint, pilot=None):
    train, val = d.iloc[tr],d.iloc[va]
    seed = 42 + rep*4 + fold
    cache = OUT/"_cv_cache"
    cache.mkdir(exist_ok=True)
    path = cache/f"{scheme}_{kind}_{rep}_{fold}_{seed}_{draws}.npz"
    if path.exists():
        with np.load(path,allow_pickle=False) as entry:
            assert str(entry["fingerprint"])==fingerprint
            np.testing.assert_array_equal(entry["validation_index"],va)
            cond = entry["cond"]
            marg = entry["marg"]
            attempts = json.loads(str(entry["history"]))
        if pilot is None:
            history.extend(attempts)
    else:
        graph, design, _ = build(train,kind)
        offset = len(history)
        if pilot is None:
            fit,_ = sample(graph,seed,draws,history,scheme=scheme,rep=rep,fold=fold,model=kind)
            attempts = history[offset:]
        else:
            fit = pilot
            attempts = [r for r in history if r["scheme"]==scheme and r["model"]==kind and r["rep"]==rep and r["fold"]==fold]
        cond,marg = predict(fit,design(val),val,scheme=="random")
        with NamedTemporaryFile(dir=cache,delete=False) as f:
            np.savez_compressed(f,fingerprint=fingerprint,validation_index=va,adcode=val.adcode.to_numpy(),
                                date=val.date.to_numpy(dtype=str),flood=val.flood.to_numpy(),cond=cond,marg=marg,
                                history=json.dumps(attempts))
        os.replace(f.name,path)
    seen = scheme=="random"
    oof = val[["adcode","date","flood"]].assign(rep=rep,fold=fold,p_cond=cond)
    modes = {"seen":cond} if seen else {"marg":marg,"cond":cond}
    if not seen:
        oof["p_marg"] = marg
    rows = [dict(scheme=scheme,model=kind,rep=rep,fold=fold,mode=mode,
                 **cv["probability_metrics"](val.flood,probs)) for mode,probs in modes.items()]
    return oof,rows


def compare(oof, metrics, history):
    from scipy.stats import spearmanr
    keys = ["rep","fold","adcode","date","flood"]
    c3 = pd.read_csv(OUT/"cv_oof_C3.csv")
    aligned = oof.merge(c3,on=keys,validate="one_to_one")
    assert len(aligned)==len(c3)==92400
    risk = pd.read_csv(P/"risk_index_county.csv",usecols=["adcode","R_mtn"]).set_index("adcode",verify_integrity=True)
    idx = ["rep","fold"]
    marg = metrics[metrics["mode"].eq("marg")]
    loss = marg.pivot(index=idx,columns="model",values="log_loss")
    stats = []
    for (rep,fold),g in aligned.groupby(idx):
        c = cv["probability_metrics"](g.flood,g.p)
        m = marg[marg.model.eq("M")].set_index(idx).loc[(rep,fold)]
        county = g.groupby("adcode")[["p_marg","flood"]].sum()
        rho_m = spearmanr(county.p_marg,county.flood).statistic
        rho_r = spearmanr(risk.loc[county.index,"R_mtn"],county.flood).statistic
        stats.append(dict(rep=rep,fold=fold,abs_slope_m=abs(m.cal_slope-1),abs_slope_c3=abs(c["cal_slope"]-1),
                          abs_log_oe_m=abs(np.log(m.oe)),abs_log_oe_c3=abs(np.log(c["oe"])),
                          rho_m=rho_m,rho_r=rho_r))
    pair = pd.DataFrame(stats)
    assert np.isfinite(pair).all().all()
    final = pd.DataFrame(history).groupby(["scheme","model","rep","fold"]).tail(1)
    bad = final[final.scheme.eq("grouped") & ~final.converged_strict]
    valid = ~pair.set_index(idx).index.isin(bad.set_index(idx).index)
    def judge(loss,pair):
        n = len(pair)
        if not n:
            return ["没有可用折，无法判定。"]
        h1 = int((loss.M<loss.C2).sum())
        h3 = int(((pair.abs_slope_m<pair.abs_slope_c3)&(pair.abs_log_oe_m<pair.abs_log_oe_c3)).sum())
        h4 = int((pair.rho_m>pair.rho_r).sum())
        def verdict(ok):
            return "成立" if ok else "不成立"
        lines = [f"H1 {verdict(h1*10>=7*n and loss.M.mean()<loss.C2.mean())}。M 与 C2 平均对数损失 {loss.M.mean():.7f}、{loss.C2.mean():.7f}，M 较低 {h1}/{n} 折。",
                 f"H3 {verdict(h3*10>=7*n)}。两项同时改善 {h3}/{n} 折。M、C3 的平均 |斜率−1| 为 {pair.abs_slope_m.mean():.5f}、{pair.abs_slope_c3.mean():.5f}；平均 |ln(O/E)| 为 {pair.abs_log_oe_m.mean():.5f}、{pair.abs_log_oe_c3.mean():.5f}。",
                 f"H4 {verdict(h4*10>=7*n and pair.rho_m.mean()>pair.rho_r.mean())}。各验证折县级预计县日数与实际县日数的平均 Spearman r 为 {pair.rho_m.mean():.5f}，R_mtn 为 {pair.rho_r.mean():.5f}，M 较高 {h4}/{n} 折。"]
        return lines
    lines = ["全部验证折", "", *judge(loss,pair), "", "剔除同一折中任一分层模型未完全达标的折（合格折至少 70% 胜出）", "",
             *judge(loss.loc[pair.loc[valid].set_index(idx).index],pair.loc[valid])]
    return lines,pair


def main():
    import argparse
    import xarray as xr
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot-dir",type=Path,help="读取本次首折两模型完整采样和耗时记录")
    args = parser.parse_args()
    start = monotonic()
    d = load_data()
    fingerprint = hashlib.sha256(b"t11-amendment4-v1"+b"".join((P/f).read_bytes() for f in ["train_analysis.csv","cv_folds.csv","selected_window.json"])).hexdigest()
    splits = list(cv["fixed_folds"](d))
    rep,fold,tr,va = splits[0]
    history, pilots = [], {}
    if args.pilot_dir:
        history = json.loads((args.pilot_dir/"t11_sichuan_pilot_history.json").read_text())
        for r in history:
            r["converged_strict"] = r["divergences"]==0 and r["rhat"]<1.01 and min(r["bulk"],r["tail"])>400
        for kind in ["M","C2"]:
            fits = [r for r in history if r["model"]==kind]
            assert fits[-1]["seed"]==42 and fits[-1]["draws"]==1000 and fits[-1]["divergences"]==0
            with xr.open_datatree(args.pilot_dir/f"t11_sichuan_pilot_{kind}.nc",engine="h5netcdf") as stored:
                pilots[kind] = stored.load().copy(deep=True)
            post = pilots[kind].posterior
            assert set(post.county.values)==set(d.iloc[tr].adcode) and set(post.city.values)==set(d.iloc[tr].city_code)
            np.testing.assert_array_equal(pilots[kind].observed_data.event.values,d.flood.iloc[tr])
    else:
        for kind in ["M","C2"]:
            graph,_,_ = build(d.iloc[tr],kind)
            pilots[kind],_ = sample(graph,42,1000,history,scheme="grouped",rep=0,fold=0,model=kind)
    pilot_seconds = sum(r["seconds"] for r in history)
    estimate = 20*pilot_seconds
    draws = 500 if estimate>4*3600 else 1000
    rows, oofs = [], {"M":[],"C2":[]}
    for rep,fold,tr,va in splits:
        for kind in oofs:
            pilot = pilots.get(kind) if rep==fold==0 and draws==1000 else None
            oof,results = evaluate(d,kind,"grouped",rep,fold,tr,va,draws,history,fingerprint,pilot)
            oofs[kind].append(oof)
            rows.extend(results)
    for fold,(tr,va) in enumerate(StratifiedKFold(5,shuffle=True,random_state=42).split(d,d.flood)):
        _,results = evaluate(d,"M","random",0,fold,tr,va,draws,history,fingerprint)
        rows.extend(results)
    frames = {}
    for kind,chunks in oofs.items():
        o = pd.concat(chunks,ignore_index=True)[["rep","fold","adcode","date","flood","p_marg","p_cond"]]
        assert len(o)==92400 and not o.duplicated(["rep","adcode","date"]).any()
        assert o[["p_marg","p_cond"]].apply(lambda c:c.between(0,1).all()).all()
        frames[kind]=o
    metrics = pd.DataFrame(rows)
    assert len(metrics)==85
    hypotheses,pair = compare(frames["M"],metrics,history)
    for kind,o in frames.items():
        o.to_csv(OUT/f"cv_oof_{kind}.csv",index=False)
    prob_cols = list(rows[0])[5:]
    avg = metrics.groupby(["scheme","model","mode"])[prob_cols].mean()
    controls = pd.read_csv(OUT/"controls_cv_folds.csv")
    c3 = controls[controls.model.eq("C3")].groupby("scheme")[prob_cols].mean()
    delta = pd.DataFrame({"指标":prob_cols,"M 随机减分组":avg.loc[("random","M","seen")]-avg.loc[("grouped","M","marg")],
                          "C3 随机减分组":c3.loc["random"]-c3.loc["grouped"]})
    rules=[]
    for kind in ["C1","C4"]:
        rule = pd.read_csv(OUT/f"cv_oof_{kind}.csv")
        rules.append(dict(model=kind,**cv["binary_metrics"](rule.flood,rule.pred)))
    diagnostics_table = pd.DataFrame(history)
    csv = metrics.merge(pair,on=["rep","fold"],how="left")
    csv.loc[~((csv.model=="M") & (csv["mode"]=="marg")),pair.columns[2:]]=np.nan
    csv = csv.merge(diagnostics_table.groupby(["scheme","model","rep","fold"]).tail(1),on=["scheme","model","rep","fold"],validate="many_to_one")
    csv.to_csv(OUT/"bayes_cv_folds.csv",index=False)
    duration = monotonic()-start+(pilot_seconds if args.pilot_dir else 0)
    report = ["# 分层模型的训练县交叉验证","",f"首折 M、C2 含重试共 {pilot_seconds:.1f} 秒，外推 40 次拟合 {estimate/3600:.2f} 小时，采用四链各 {draws} 次预热及保留抽样。总耗时 {duration:.1f} 秒。",
              "按训练折标准化。以 20 点 Gauss–Hermite 对新市州与新县随机截距积分，置零预测作敏感性。随机五折使用已见单元的后验随机效应。各折等权取均值，指标用于当日出险判别。",
              "",*markdown(avg.reset_index()),"", "## T10 对照", "",*markdown(c3.reset_index()),"",*markdown(pd.DataFrame(rules)),
              "", "## 随机分折差值","",*markdown(delta),"","## 预设假设","",*hypotheses,"","## 各次拟合收敛诊断","",*markdown(diagnostics_table)]
    (OUT/"bayes_cv.md").write_text("\n".join(report)+"\n")
    print(*hypotheses,sep="\n")


if __name__=="__main__":
    main()
