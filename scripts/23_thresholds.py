"""从 22 的全省后验和县日协变量反解 C2 县级雨量阈值，写 thresholds_county.csv、
thresholds.md 和代表性县的 M 条件阈值曲线。只对有效正斜率抽样反解，使阈值有
向上越界的含义；全省步骤只读 22、23 的已有输出，因为最终后验未保存各县前期雨量情景，
故从 23 县表读取并核验。--province-only 保留既有县表和 M 曲线。
保留有符号分位数和外推、不确定性、地理及事件信息。
"""
import runpy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from scipy.special import expit, logit

final=runpy.run_path(str(Path(__file__).with_name("22_final_fit.py")))
OUT=final["OUT"]
P=final["loco"]["P"]
table=final["table"]
METHOD = """# 各县临界雨量与山区易发性

## 方法

GSMaP 县域平均、被报道的出险；方法演示，不作业务预警使用。C2 对每个县、每个抽样反解 z* = [logit(p*) − α − u_c(i) − v_i − β2·z_ant(a_i)] / β1，再反标准化并用 expm1 换回 mm。a_i 为该县汛期全部 132 天前 7 天雨量的中位数或 P90，p* 为 0.01、0.02、0.05。

- `below_zero`：阈值 < 0 mm（即无雨时概率已超过 p*），写“无雨即超过”；
- `extrapolated`：阈值中位数 > 该县 2026 汛期观测最大 3 小时雨量的 2 倍，写“超出观测范围”；
- `wide_interval`：90% 区间上限 / 下限 > 3，写“不确定性高”；
- `plateau`：甘孜、阿坝两州的县，写“降水产品精度较低”（曾岁康、雍斌 2019）；
- `n_events`：该县汛期出险县-日数（0 事件的县，阈值主要由部分池化决定）。

保留原始有符号 mm 后验分位数不截零，below_zero 按中位数<0；wide_interval 当下限>0 时用上/下>3，下限≤0且上限>0 时标为高不确定，全区间≤0 时只标 below_zero。若某抽样的有效触发斜率≤0（M 为 β触发+β交互·z_mtn），该抽样不能解释为“超过此雨量即超概率”，单列比例并仅在正斜率抽样中取阈值分位数。M 前期取各县132天中位数再取183县中位数，其余静态量每县一次取中位数，三分位代表值取各组内中位数，曲线横轴为全省重新计算的未标准化 susc_mtn。

阈值在 log1p 尺度反解后用 expm1 换回 mm，所以负值的下界是 −1 mm，报告里说明负值只表示“无雨时概率已超过 p*”，不是物理雨量；正斜率抽样比例对 C2 和 M 都报告，若任何县或曲线点的正斜率比例 < 95%，在表中加标记。"""


def scale(fit):
    names=fit.attrs["scaler_columns"].split(",")
    return dict(zip(names,zip(fit.attrs["scaler_mean"],fit.attrs["scaler_scale"])))


def solve(p,offset,slope,trigger_scale):
    ok=slope>0
    assert ok.any()
    mu,sd=trigger_scale
    # The inverse transform is strictly increasing: quantile the actual draws in mm.
    mm=np.expm1(mu+sd*(logit(p)-offset[ok])/slope[ok])
    q=np.quantile(mm,[.05,.5,.95])
    assert np.isfinite(q).all() and q[0]>=-1
    return (*q,ok.mean())


def province_results():
    county = pd.read_csv(P/"thresholds_county.csv")
    by_county = county.groupby(["adcode", "antecedent"]).antecedent_mm
    assert county.adcode.nunique() == 183 and set(county.antecedent) == {"median", "p90"}
    assert by_county.ngroups == 366 and county.antecedent_mm.notna().all() and by_county.nunique().eq(1).all()
    scenarios = by_county.first().groupby("antecedent").median()
    checked = county[county.p_star.eq(.02) & county.antecedent.eq("median")]
    assert len(checked) == checked.adcode.nunique() == 183
    corr = checked[["n_events", "observed_max_3h_mm"]].corrwith(checked.threshold_median_mm, method="spearman")
    with xr.open_datatree(OUT/"posterior_final_C2.nc", engine="h5netcdf") as f:
        draws = final["bayes"]["posterior_arrays"](f)
        sc = scale(f)
        assert list(f.posterior.term.values) == ["lr_rain_max_3h", "lr_rain_prev_7d"]
    nodes, weights = np.polynomial.hermite.hermgauss(20)
    weights /= np.sqrt(np.pi)
    noise = np.sqrt(2)*np.hypot(draws["sigma_city"], draws["sigma_county"])[:,None]*nodes
    rain_mu, rain_sd = sc["lr_rain_max_3h"]
    ant_mu, ant_sd = sc["lr_rain_prev_7d"]
    slope = draws["beta"][:,0]/rain_sd
    assert np.all(slope > 0)
    rows = []
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
    fig, axes = plt.subplots(1,2,figsize=(11,4.7),sharey=True,layout="constrained")
    for (scenario, ant_mm), ax in zip(scenarios.items(), axes):
        intercept = draws["alpha"] + draws["beta"][:,1]*(np.log1p(ant_mm)-ant_mu)/ant_sd - slope*rain_mu
        def probability(log_rain, marginal):
            eta = intercept + slope*log_rain
            if marginal:
                return expit(eta[:,None]+noise) @ weights
            return expit(eta)
        for marginal in [True,False]:
            pmin = probability(0.,marginal)
            pmax = probability(np.log1p(200.),marginal)
            for target in [.01,.02,.05]:
                valid = (pmin <= target) & (target <= pmax)
                lo = np.zeros_like(intercept)
                hi = np.full_like(intercept,np.log1p(200.))
                for _ in range(43):
                    mid = (lo+hi)/2
                    below = probability(mid,marginal) < target
                    lo = np.where(below,mid,lo)
                    hi = np.where(below,hi,mid)
                log_r = (lo+hi)/2
                np.testing.assert_allclose(probability(log_r,marginal)[valid],target,rtol=0,atol=1e-10)
                if valid.any():
                    q = np.quantile(np.expm1(log_r[valid]),[.05,.5,.95])
                else:
                    q = [np.nan]*3
                rows.append(dict(口径="边际" if marginal else "典型县",前期档=scenario,前期雨量_mm=ant_mm,
                                 p_star=target,P5_mm=q[0],中位数_mm=q[1],P95_mm=q[2],
                                 有解数=int(valid.sum()),无解数=int((~valid).sum()),无解比例=(~valid).mean()))
                if marginal and np.isfinite(q[1]):
                    ax.axhline(target,color="#adb6bb",ls=":",lw=.7)
                    ax.plot(q[1],target,"o",ms=5,color="#8d351b")
                    ax.annotate(f"{target:.0%}：{q[1]:.1f} mm", (q[1], target),
                                xytext=({.01: .015, .02: .10, .05: .20}[target], {.01: .28, .02: .35, .05: .42}[target]),
                                textcoords="axes fraction", fontsize=8,
                                arrowprops=dict(arrowstyle="-", color="#895f52", lw=.7))
        grid=np.linspace(0,60,121)
        bounds=np.array([np.quantile(probability(np.log1p(r),True),[.05,.5,.95]) for r in grid])
        ax.fill_between(grid,bounds[:,0],bounds[:,2],color="#c5dce6",label="90% 可信区间")
        ax.plot(grid,bounds[:,1],color="#125671",label="后验中位数")
        ax.set(xlim=(0,60),ylim=(0,None),xlabel="当天最大 3 小时雨量（mm，GSMaP 县域平均）",
               title=f"前期 7 天雨量：{'中位数' if scenario == 'median' else 'P90'} {ant_mm:.1f} mm")
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    axes[0].set_ylabel("全省边际出险概率（被报道的出险）")
    axes[0].legend(fontsize=8)
    fig.savefig(OUT/"fig_province_threshold.png",dpi=180)
    plt.close(fig)
    return ["# 四川省临界雨量", "", "## 全省临界雨量（主推）", "",
            "使用 183 县最终 C2 的 4000 个后验抽样。对市州和县随机截距按各抽样的方差之和做 20 点 Gauss–Hermite 积分；典型县对照把两项置零。"
            "每个抽样在 0–200 mm 对应的 log1p 范围二分求根，分位数仅使用有解抽样。median 与 p90 分别为各县前期 7 天雨量中位数、P90 再取全省县中位数。"
            "雨量单位为 GSMaP 县域平均最大 3 小时雨量，结局为被报道的出险。仅作方法演示。",
            "",*table(pd.DataFrame(rows)),"","![全省边际概率与抽样阈值中位数](fig_province_threshold.png)","",
            f"变更 8 将全省边际口径列为主要结果。183 县的 2% 阈值与出险县日数 Spearman r = {corr.n_events:.2f}，与汛期最大 3 小时雨量 r = {corr.observed_max_3h_mm:.2f}。"
            "县间差异主要反映事件记录频率，可能包含报道差异；各县区间宽，详见附录。"]


def write_province_report(text):
    # Accept both the T13 report and a previous T13b rendering.
    appendix = text.split("## 附录：各县临界雨量",1)[-1]
    appendix = appendix.strip().replace("### 方法","## 方法",1).replace("### C2 各县结果","## C2 各县结果",1)
    method = appendix.index("## 方法")
    split = appendix.find("## M 的地形条件效应",method)
    if split >= 0:
        m_section = appendix[split:].strip()
        county_section = appendix[method:split].strip()
    else:
        m_section = text[text.index("## M 的地形条件效应"):text.index("## 附录：各县临界雨量")].strip()
        county_section = appendix[method:].strip()
    county_section = county_section.replace("## 方法\n","### 方法\n",1).replace("\n## C2 各县结果","\n### C2 各县结果")
    lines = province_results() + ["",m_section,"","## 附录：各县临界雨量","",county_section]
    (OUT/"thresholds.md").write_text("\n".join(lines)+"\n")


def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--province-only",action="store_true")
    if parser.parse_args().province_only:
        write_province_report((OUT/"thresholds.md").read_text())
        return
    d=final["dataset"]()
    county=d.groupby("adcode")
    base=county.first()[["city_code","city_name","log_pop2025","susc_flat_tr","susc_mtn_tr"]].copy()
    base["name"]=pd.read_csv(P/"model_table.csv",usecols=["adcode","name"]).groupby("adcode").name.first()
    base["observed_max_3h_mm"]=county.rain_max_3h.max()
    base["n_events"]=county.flood.sum()
    base["median"]=county.rain_prev_7d.median()
    base["p90"]=county.rain_prev_7d.quantile(.90)
    trig="lr_rain_max_3h"
    ant="lr_rain_prev_7d"
    rows=[]
    with xr.open_datatree(OUT/"posterior_final_C2.nc",engine="h5netcdf") as f:
        sc=scale(f)
        s=final["bayes"]["posterior_arrays"](f)
        assert list(f.posterior.term.values)==[trig,ant]
        for code,b in base.iterrows():
            u=s["u_city"][:,f.posterior.city.to_index().get_loc(b.city_code)]
            v=s["u_county"][:,f.posterior.county.to_index().get_loc(code)]
            for a in ["median","p90"]:
                z=(np.log1p(b[a])-sc[ant][0])/sc[ant][1]
                offset=s["alpha"]+u+v+s["beta"][:,1]*z
                for p in [.01,.02,.05]:
                    lo,mid,hi,frac=solve(p,offset,s["beta"][:,0],sc[trig])
                    rows.append(dict(adcode=code,name=b["name"],city_code=b.city_code,city_name=b.city_name,
                                     p_star=p,antecedent=a,antecedent_mm=b[a],threshold_p05_mm=lo,
                                     threshold_median_mm=mid,threshold_p95_mm=hi,observed_max_3h_mm=b.observed_max_3h_mm,
                                     below_zero=mid<0,extrapolated=mid>2*b.observed_max_3h_mm,
                                     wide_interval=(hi/lo>3 if lo>0 else hi>0),plateau=b.city_code in [513200,513300],
                                     n_events=b.n_events,positive_slope_share=frac,positive_slope_below95=frac<.95))
    thresholds=pd.DataFrame(rows)
    assert len(thresholds)==1098 and not thresholds.duplicated(["adcode","p_star","antecedent"]).any()
    thresholds.to_csv(P/"thresholds_county.csv",index=False)
    flags=thresholds.assign(zero_events=thresholds.n_events.eq(0)).groupby(["p_star","antecedent"])[
        ["below_zero","extrapolated","wide_interval","plateau","zero_events","positive_slope_below95"]].sum()
    def distribution(grouping):
        return thresholds.groupby(grouping).threshold_median_mm.quantile([.25,.5,.75]).unstack().set_axis(["Q1_mm","P50_mm","Q3_mm"],axis=1).reset_index()
    lines=[METHOD,"","## C2 各县结果","",f"正斜率抽样比例 {thresholds.positive_slope_share.min():.4%}（全部县与情景相同）。"
           "分布表以各县后验中位数为统计单位。","",*table(distribution(["p_star","antecedent"])),"","### 标记县数","",*table(flags.reset_index()),
           "","### 分市州分布","",*table(distribution(["city_name","p_star","antecedent"]))]
    with xr.open_datatree(OUT/"posterior_final_M.nc",engine="h5netcdf") as f:
        sc=scale(f)
        s=final["bayes"]["posterior_arrays"](f)
        beta=dict(zip(f.posterior.term.values,s["beta"].T))
        def z(col,v):
            return (v-sc[col][0])/sc[col][1]
        ref=base[["median","susc_flat_tr","log_pop2025"]].median()
        const=s["alpha"]+beta[ant]*z(ant,np.log1p(ref["median"]))
        for col in ["susc_flat_tr","log_pop2025"]:
            const+=beta[col]*z(col,ref[col])
        def at(m):
            mz=z("susc_mtn_tr",m)
            lo,mid,hi,frac=solve(.02,const+beta["susc_mtn_tr"]*mz,beta[trig]+beta["trigger_x_susc_mtn"]*mz,sc[trig])
            return dict(susc_mtn=m,p05_mm=lo,median_mm=mid,p95_mm=hi,positive_slope_share=frac,positive_slope_below95=frac<.95)
        values=base.susc_mtn_tr
        curve=pd.DataFrame([at(m) for m in np.linspace(*values.quantile([.05,.95]),50)])
        levels=pd.qcut(values,3,labels=["低","中","高"])
        groups=pd.DataFrame([dict(group=g,**at(x.median())) for g,x in values.groupby(levels,observed=True)])
    fig,ax=plt.subplots(figsize=(7,4.8),layout="constrained")
    ax.fill_between(curve.susc_mtn,curve.p05_mm,curve.p95_mm,color="#c1d9e2",label="90% credible interval")
    ax.plot(curve.susc_mtn,curve.median_mm,color="#175576",label="Posterior median")
    ax.set(xlabel="Mountain susceptibility (183-county reference)",ylabel="Maximum 3-hour rainfall threshold (mm)",title="Representative county at p* = 0.02")
    ax.legend(); fig.savefig(OUT/"fig_threshold_vs_susc.png",dpi=180); plt.close(fig)
    lines+=["","## M 的地形条件效应","",f"随机截距均取 0，代表性前期雨量 {ref['median']:.3f} mm，低洼易发性 {ref.susc_flat_tr:.5f}，log 人口 {ref.log_pop2025:.5f}。"
            "这是其他条件相同时的条件效应，不是对具体县的预测。阶段 3 显示 M 的预测表现与 C2 相当，未显示更好。","",
            "![M 的阈值曲线](fig_threshold_vs_susc.png)","","### 三分位组代表值","",*table(groups),"","### 曲线 50 个点","",*table(curve)]
    write_province_report("\n".join(lines))


if __name__=="__main__":
    main()
