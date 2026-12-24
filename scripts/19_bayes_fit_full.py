"""仅对 train_analysis.csv 的训练县运行先验预测、全训练 M/C2 后验及市州 PPC。
按 18 相同模型和选窗，四链各 1000+1000，已见县后验模拟包含两层随机效应及
Bernoulli 观测变异。输出可重载的 posterior_M/C2.nc、bayes_fit_full.md 和
fig_ppc_city.png。模型标准化参数随各后验保存，供阶段 3 一致变换。
"""
from pathlib import Path
import runpy
from time import monotonic

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit,logit
import xarray as xr

bayes = runpy.run_path(str(Path(__file__).with_name("18_bayes_cv.py")))
OUT = bayes["OUT"]


def predictive_counts(x,ci,co,alpha,beta,u,v,rng):
    counts = np.empty((len(alpha),ci.max()+1),dtype=int)
    expected = np.empty(len(alpha))
    for first in range(0,len(alpha),32):
        sl = slice(first,first+32)
        prob = expit(alpha[sl,None]+beta[sl] @ x.T+u[sl][:,ci]+v[sl][:,co])
        expected[sl] = prob.mean(axis=1)
        events = rng.random(prob.shape)<prob
        for city in range(counts.shape[1]):
            counts[sl,city] = events[:,ci==city].sum(axis=1)
    return counts,expected


def prior_check(x,ci,co):
    rng = np.random.default_rng(42)
    n = 4000
    alpha = rng.normal(logit(.005),1.5,n)
    beta = rng.normal(size=(n,x.shape[1]))
    u = abs(rng.normal(size=(n,1)))*rng.normal(size=(n,ci.max()+1))
    v = abs(rng.normal(size=(n,1)))*rng.normal(size=(n,co.max()+1))
    counts,p = predictive_counts(x,ci,co,alpha,beta,u,v,rng)
    return p, counts.sum(axis=1)/len(ci)


def summary(fit,diag):
    s = bayes["posterior_arrays"](fit)
    rows = []
    for name in ["alpha","beta","sigma_city","sigma_county","u_city","u_county","z_city","z_county"]:
        vs = s[name].reshape(len(s[name]),-1)
        labels = diag.loc[diag.parameter.eq(name),"unit"].to_list()
        for i,label in enumerate(labels):
            v = vs[:,i]
            lo,hi = np.quantile(v,[.05,.95])
            row = dict(parameter=name,unit=label,mean=v.mean(),sd=v.std(ddof=1),p05=lo,p95=hi)
            if name=="beta":
                odds = np.exp(v)
                row.update(OR_mean=odds.mean(),OR_p05=np.quantile(odds,.05),OR_p95=np.quantile(odds,.95))
            rows.append(row)
    return diag.merge(pd.DataFrame(rows),on=["parameter","unit"],validate="one_to_one")


def main():
    start = monotonic()
    d = bayes["load_data"]()
    cities,ci = np.unique(d.city_code,return_inverse=True)
    counties,co = np.unique(d.adcode,return_inverse=True)
    assert len(cities)==16 and len(counties)==140
    history=[]
    report=["# 全训练县分层拟合","", "140 县，18,480 县日，宽口径阳性 94。标准化参数只来自训练县。种子 42，四链各 1000 次预热和 1000 次保留。"
            "参数区间为等尾 90% 可信区间，OR 汇总逐抽样取指数。实际模型用于当日出险判别。"]
    for kind in ["M","C2"]:
        model, design, sc = bayes["build"](d,kind)
        x = design(d)
        prior_p,prior_rate = prior_check(x,ci,co)
        report += ["", f"## {kind} 先验预测", "",
                   "按给定先验独立生成 4000 套参数，在训练协变量上模拟县日。"
                   f"隐含平均概率 P5/P50/P95 = {np.quantile(prior_p,[.05,.5,.95]).round(5).tolist()}，"
                   f"模拟正例率对应 {np.quantile(prior_rate,[.05,.5,.95]).round(5).tolist()}，"
                   f"模拟正例率超过 20% 的比例 {np.mean(prior_rate>.2):.2%}。"]
        fit,diag = bayes["sample"](model,42,1000,history,scheme="full",rep=0,fold=0,model=kind)
        fit.attrs.update(scaler_columns=",".join(sc.feature_names_in_),scaler_mean=sc.mean_,scaler_scale=sc.scale_)
        path = OUT/f"posterior_{kind}.nc"
        fit.to_netcdf(path,engine="h5netcdf")
        with xr.open_datatree(path,engine="h5netcdf") as recovered:
            xr.testing.assert_identical(fit.posterior.dataset,recovered.posterior.dataset)
        report += ["", f"## {kind} 全参数收敛与后验摘要","",*bayes["markdown"](summary(fit,diag).fillna(""))]
        if kind=="M":
            s = bayes["posterior_arrays"](fit)
            counts,_ = predictive_counts(x,ci,co,s["alpha"],s["beta"],s["u_city"],s["u_county"],np.random.default_rng(43))
            q = np.quantile(counts,[.05,.5,.95],axis=0)
            observed = d.groupby("city_code").flood.sum().loc[cities].to_numpy()
            tbl=pd.DataFrame(dict(city_code=cities,observed=observed,p05=q[0],p50=q[1],p95=q[2]))
            report += ["", "## M 市州后验预测检验", "", "按已见市州和县的后验随机截距模拟二元结果，各市州汇总。"
                       f"{np.sum((q[0]<=observed)&(observed<=q[2]))}/16 个市州观测数落在 90% 预测区间。",
                       "", *bayes["markdown"](tbl),"","![市州后验预测检查](fig_ppc_city.png)"]
            fig,ax=plt.subplots(figsize=(7,6),layout="constrained")
            i=np.arange(len(cities))
            ax.errorbar(q[1],i,xerr=[q[1]-q[0],q[2]-q[1]],fmt="o",color="#276081",label="Predictive median and 90% interval")
            ax.scatter(observed,i,marker="x",color="#9e3d1e",label="Observed")
            ax.set_yticks(i,cities)
            ax.set_ylabel("Prefecture code"); ax.set_xlabel("Event county-days")
            ax.legend(); fig.savefig(OUT/"fig_ppc_city.png",dpi=180); plt.close(fig)
    report += ["","## 拟合运行记录","",*bayes["markdown"](pd.DataFrame(history)),"",
               f"脚本耗时 {monotonic()-start:.1f} 秒。M、C2 写盘后均重新打开并逐项断言全部后验抽样、坐标与内存一致。"]
    (OUT/"bayes_fit_full.md").write_text("\n".join(report)+"\n")


if __name__=="__main__":
    main()
