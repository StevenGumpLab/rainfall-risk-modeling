"""T12 唯一冻结测试。先核验 checkpoint B 文件，使用后验属性还原训练变换；
C3、H2 的两个 L2 及 C4 阈值只在训练县拟合。三个预定子集分别在县级重抽，
保持同县 132 天相关性，同次抽样供所有模型使用。输出 test_predictions.csv、
test_metrics.csv、test_results.md、fig_test_calibration.png、首次运行凭据 TEST_RUN.json。
"""
import hashlib
import json
import runpy
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
P = ROOT/"data/processed"
OUT = ROOT/"outputs/model"
FROZEN = OUT/"frozen_before_test"
POP = ROOT/"data/raw/gee/sichuan_county_worldpop2025_buffer.csv"
PROBS = ["M_marg","M_cond","C2_marg","C2_cond","C3"]
RULES = ["C1","C4"]
SUBSETS = ["全部","甘孜","其余四市州"]
METHODS = [
    "① 三个子集各自在本子集县内有放回抽同等县数、每县保留 132 天，1000 次 seed=42，各模型共用同一批抽样；无正例的重抽跳过并计数；常数情形只跳过对应 Spearman；完全分离导致斜率无定义标 NA，并列出每个指标的有效次数。",
    "② 校准图按各模型自身概率等频五组，横轴组均预测概率（对数），纵轴实际率（线性）；甘孜和其余四市州也给 H4 相关与全部指标；H2 两个 L2 模型的测试损失用同一批抽样给区间。",
    "③ 方向表以冻结前交叉验证的实测方向为参照（例如交叉验证中 C2 损失低于 M），测试方向相同记“一致”，不把“不成立”当作反命题；H1 损失与 ROC 分列，H3 两项分列，H4 以 M 对 R_mtn 为准、C2 附报；两项方向不同记“部分一致”。",
]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify():
    manifest = FROZEN/"SHA256SUMS.txt"
    inputs = {"SHA256SUMS.txt":digest(manifest)}
    for line in manifest.read_text().splitlines():
        if line.startswith("frozen_at_utc="):
            stamp = line.split("=")[1]
            continue
        expected,key = line.split(maxsplit=1)
        path = ROOT/key if "/" in key else FROZEN/key
        assert digest(path)==expected,key
        inputs[key] = expected
        if key in ["posterior_M.nc","posterior_C2.nc","selected_window.json"]:
            assert digest((P if key.endswith("json") else OUT)/key)==expected,key
    assert {"posterior_M.nc","posterior_C2.nc","selected_window.json",*(f"data/processed/{s}.csv" for s in ["model_table","train_analysis","risk_index_county"])} <= inputs.keys()
    inputs[str(POP.relative_to(ROOT))]=digest(POP)
    print("SHA-256 verified",stamp,flush=True)
    return stamp,inputs


def predictions():
    # Frozen helper modules internally resolve neighboring scripts via __file__.
    bayes = runpy.run_path(str(FROZEN/"18_bayes_cv.py"))
    controls = runpy.run_path(str(FROZEN/"17_controls_cv.py"))
    windows = controls["windows"]
    train = pd.read_csv(P/"train_analysis.csv")
    bayes["cv"]["check_training"](train)
    chosen = json.loads((FROZEN/"selected_window.json").read_text())
    assert chosen==dict(trigger="lr_rain_max_3h",antecedent="lr_rain_prev_7d")
    cols=["adcode","date","city_code","flood","rain_max_3h","rain_sum_24h","rain_prev_7d","susc_mtn_tr","susc_flat_tr"]
    path=P/"model_table.csv"
    splits=pd.read_csv(path,usecols=["split"]).split
    test=pd.read_csv(path,skiprows=(splits.index[splits.ne("test")]+1).tolist(),usecols=cols+["split"])
    assert test.split.eq("test").all() and set(test.city_code)=={510600,510700,510800,512000,513300}
    assert len(test)==5676 and test.adcode.nunique()==43 and test.groupby("adcode").date.nunique().eq(132).all()
    assert test.flood.isin([0,1]).all() and not test.adcode.isin(train.adcode).any()
    pop=pd.read_csv(POP,usecols=["adcode","pop2025_total"]).set_index("adcode",verify_integrity=True)
    test["log_pop2025"]=np.log(test.adcode.map(pop.pop2025_total))
    for rain in ["rain_max_3h","rain_sum_24h","rain_prev_7d"]:
        test["lr_"+rain]=np.log1p(test[rain])
    assert test.notna().all().all()
    result=test[["adcode","date","city_code","flood"]].copy()
    for model in ["M","C2"]:
        with xr.open_datatree(FROZEN/f"posterior_{model}.nc",engine="h5netcdf") as fit:
            names=fit.attrs["scaler_columns"].split(",")
            z=(test[names].to_numpy()-fit.attrs["scaler_mean"])/fit.attrs["scaler_scale"]
            term_values={col:z[:,i] for i,col in enumerate(names)}
            if model=="M":
                term_values["trigger_x_susc_mtn"]=term_values[chosen["trigger"]]*term_values["susc_mtn_tr"]
            x=np.column_stack([term_values[t] for t in fit.posterior.term.values])
            result[model+"_cond"],result[model+"_marg"]=bayes["predict"](fit,x,test,False)
    for trigger in [chosen["trigger"],"lr_rain_sum_24h"]:
        cols=windows["predictor_columns"](trigger,chosen["antecedent"])
        model=make_pipeline(windows["design_pipeline"](),LogisticRegression(C=1.,tol=1e-10,max_iter=1000))
        model.fit(train[cols],train.flood)
        result["H2_"+trigger.removeprefix("lr_rain_")]=model.predict_proba(test[cols])[:,1]
        if trigger==chosen["trigger"]:
            design=windows["design_pipeline"]()
            _,beta=controls["firth_flic"](design.fit_transform(train[cols]),train.flood)
            result["C3"]=expit(beta[0]+design.transform(test[cols])@beta[1:])
    q75=train.drop_duplicates("adcode").susc_mtn_tr.quantile(.75)
    p90=test.groupby("adcode").rain_sum_24h.transform("quantile",q=.9)
    result["C1"]=(test.rain_sum_24h.ge(p90)&test.susc_mtn_tr.ge(q75)).astype(int)
    events=train.loc[train.flood.eq(1),"rain_max_3h"].to_numpy()
    q05=np.quantile(events,.05)
    result["C4"]=test.rain_max_3h.ge(q05).astype(int)
    boot=np.random.default_rng(42).choice(events,size=(1000,len(events)),replace=True)
    ci=np.quantile(np.quantile(boot,.05,axis=1),[.05,.95])
    risk=pd.read_csv(P/"risk_index_county.csv",usecols=["adcode","R_mtn"]).set_index("adcode",verify_integrity=True)
    result["R_mtn"]=test.adcode.map(risk.R_mtn)
    assert np.isfinite(result.drop(columns="date")).all().all()
    return result.sort_values(["adcode","date"]).reset_index(drop=True),q75,q05,ci


def calibration(y,z):
    a,b=z[y==1],z[y==0]
    if min(len(a),len(b))==0:
        return np.nan,np.nan
    intercept=brentq(lambda v:expit(z+v).mean()-y.mean(),-60-z.max(),60-z.min())
    if min(a)>=max(b) or max(a)<=min(b):
        return np.nan,intercept
    # Profile out the intercept. Centering the input improves numerical stability.
    x=z-z.mean()
    def score(s):
        t=s*x
        off=brentq(lambda v:expit(t+v).mean()-y.mean(),-55-t.max(),55-t.min())
        return np.dot(y-expit(t+off),x)
    limit=1.
    while score(-limit)*score(limit)>0:
        limit*=2
    return brentq(score,-limit,limit),intercept


def measures(y,p):
    both=y.min()!=y.max()
    z=logit(np.clip(p,1e-15,1-1e-15))
    slope,intercept=calibration(y,z)
    return dict(log_loss=np.mean(np.logaddexp(0,z)-y*z),brier=np.mean((y-p)**2),
                roc_auc=roc_auc_score(y,p) if both else np.nan,
                ap=average_precision_score(y,p) if y.sum() else np.nan,prevalence=y.mean(),
                cal_slope=slope,cal_intercept=intercept,oe=y.sum()/p.sum(),
                pod_fpr1=np.mean(p[y==1]>=np.quantile(p[y==0],.99)) if both else np.nan,
                pod_fpr5=np.mean(p[y==1]>=np.quantile(p[y==0],.95)) if both else np.nan)


def subset_metrics(frame,name):
    counties,counts=np.unique(frame.adcode,return_counts=True)
    assert (counts==132).all() and frame.adcode.is_monotonic_increasing
    n=len(counties)
    y0=frame.flood.to_numpy()
    arrays={c:frame[c].to_numpy() for c in PROBS+RULES+["H2_max_3h","H2_sum_24h"]}
    grouped=frame.groupby("adcode")
    county_values=grouped[["M_marg","C2_marg","flood"]].sum().assign(R_mtn=grouped.R_mtn.first()).to_numpy()
    def calculate(idx):
        rows=(idx[:,None]*132+np.arange(132)).ravel()
        y=y0[rows]
        vals={}
        for c in PROBS:
            vals.update({(c,k):v for k,v in measures(y,arrays[c][rows]).items()})
        for c in RULES:
            pred=arrays[c][rows]
            pod=pred[y==1].mean() if y.sum() else np.nan
            pofd=pred[y==0].mean() if (y==0).any() else np.nan
            vals.update({(c,k):v for k,v in dict(pod=pod,pofd=pofd,tss=pod-pofd,triggers=pred.sum()).items()})
        for c in ["H2_max_3h","H2_sum_24h"]:
            p=arrays[c][rows]
            vals[c,"log_loss"]=-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))
        for c,j in [("M_marg",0),("C2_marg",1),("R_mtn",3)]:
            a,b=county_values[idx,j],county_values[idx,2]
            vals[c,"county_rho"]=spearmanr(a,b).statistic if np.ptp(a)>0 and np.ptp(b)>0 else np.nan
        return vals
    point=calculate(np.arange(n))
    samples={k:[] for k in point}
    rng=np.random.default_rng(42)
    skipped=0
    for _ in range(1000):
        idx=rng.integers(n,size=n)
        if county_values[idx,2].sum()==0:
            skipped+=1
            continue
        for key,value in calculate(idx).items():
            if np.isfinite(value):
                samples[key].append(value)
    results=[]
    for (col,metric),value in point.items():
        sample=samples[col,metric]
        ci=np.quantile(sample,[.025,.975]) if sample else [np.nan,np.nan]
        model,_,mode=col.partition("_")
        if col=="R_mtn": model,mode="T03","R_mtn"
        results.append(dict(model=model,mode=mode,subset=name,metric=metric,estimate=value,
                            lower95=ci[0],upper95=ci[1],valid_boot=len(sample),skipped_no_events=skipped))
    print(name,"completed",flush=True)
    return results


def plot_calibration(d):
    fig,ax=plt.subplots(figsize=(7,5),layout="constrained")
    for c,marker in zip(PROBS,["o","^","s","v","D"]):
        groups=pd.qcut(d[c],5,duplicates="drop")
        means=d.groupby(groups,observed=True)[[c,"flood"]].mean()
        ax.plot(means[c],means.flood,marker=marker,label=c)
    ax.set_xscale("log")
    lo,hi=ax.get_xlim()
    xs=np.geomspace(lo,hi,100)
    ax.plot(xs,xs,"--",color="grey",label="Perfect calibration")
    ax.set(xlabel="Mean predicted probability (log scale)",ylabel="Observed event fraction",ylim=(0,None))
    ax.legend(); fig.savefig(OUT/"fig_test_calibration.png",dpi=180); plt.close(fig)


def report(metrics,d,stamp,q75,q05,ci):
    lines=["# 冻结模型测试评估","",f"本结果为唯一一次测试，模型冻结于 {stamp}。","","## 方法","",*METHODS,"",
           f"C1 训练县易发性上四分位 {q75:.6f}；C4 训练阳性县日最大三小时雨量 P5 为 {q05:.4f} mm，训练县日 bootstrap 90% 区间 [{ci[0]:.4f}, {ci[1]:.4f}] mm。",
           "M、C2 使用冻结后验和后验内标准化参数。marg 为新单元的 20 节点边际预测，cond 为随机效应置零。"
           "C3 使用训练集 Firth + FLIC。AP 为 average precision。校准截距固定斜率为 1。各模型评估当日出险判别。"]
    lookup=metrics[metrics.subset.eq("全部")].set_index(["model","mode","metric"]).estimate
    def v(m,k,mode=""):
        return lookup[m,mode,k]
    def direction(h,judgment,metric,cvbest,a,b,av,bv,smaller=True):
        best="持平" if av==bv else (a if (av<bv)==smaller else b)
        return (h,judgment,metric,cvbest,f"{a} {av:.6f} / {b} {bv:.6f}，{best}","一致" if best==cvbest else "不一致")
    dirs=[direction("H1","不成立","对数损失","C2","M","C2",v("M","log_loss","marg"),v("C2","log_loss","marg")),
          direction("H1","不成立","ROC-AUC","C2","M","C2",v("M","roc_auc","marg"),v("C2","roc_auc","marg"),False),
          direction("H2","成立","L2 对数损失","3h","3h","24h",v("H2","log_loss","max_3h"),v("H2","log_loss","sum_24h")),
          direction("H3","不成立","斜率与 1 的绝对差","C3","M","C3",abs(v("M","cal_slope","marg")-1),abs(v("C3","cal_slope")-1)),
          direction("H3","不成立","ln(O/E) 绝对值","C3","M","C3",abs(np.log(v("M","oe","marg"))),abs(np.log(v("C3","oe")))),
          direction("H4","不成立","县级 Spearman r","T03","M","T03",v("M","county_rho","marg"),v("T03","county_rho","R_mtn"),False)]
    lines+=["","## 假设方向复核","","|假设|交叉验证判定|指标|验证均值方向占优者|测试值及占优者|方向一致性|","|---|---|---|---|---|---|"]
    lines+=["|"+"|".join(row)+"|" for row in dirs]
    for h in ["H1","H3"]:
        outcomes={r[-1] for r in dirs if r[0]==h}
        lines.append(f"\n{h} 两项方向"+(outcomes.pop() if len(outcomes)==1 else "部分一致")+"。")
    lines+=["","![冻结测试校准曲线](fig_test_calibration.png)"]
    def number(x):
        return f"{x:.6f}" if np.isfinite(x) else "NA（正例不足或指标无定义）"
    for name,frame in subset_frames(d):
        block=metrics[metrics.subset.eq(name)]
        lines+=["",f"## {name}","",f"{frame.adcode.nunique()} 县、{len(frame)} 县日、{frame.flood.sum()} 个阳性；正例率 {frame.flood.mean():.4%}。无阳性重抽跳过 {block.skipped_no_events.iloc[0]}/1000 次。",
                "","|模型|预测方式|指标|点估计|95% 县聚类区间|有效重抽数|","|---|---|---|---:|---|---:|"]
        for r in block.itertuples():
            lines.append(f"|{r.model}|{r.mode}|{r.metric}|{number(r.estimate)}|[{number(r.lower95)}, {number(r.upper95)}]|{r.valid_boot}|")
    (OUT/"test_results.md").write_text("\n".join(lines)+"\n")


def subset_frames(d):
    ganzi=d.city_code.eq(513300)
    return zip(SUBSETS,[d,d.loc[ganzi],d.loc[~ganzi]])


def main():
    stamp,hashes=verify()
    record=OUT/"TEST_RUN.json"
    fields=dict(script_sha256=digest(Path(__file__)),input_sha256=hashes,frozen_at_utc=stamp)
    if record.exists():
        saved=json.loads(record.read_text())
        assert all(saved[k]==val for k,val in fields.items()),"凭据与本次输入或脚本不一致"
    else:
        with record.open("x") as f:
            json.dump(dict(run_at_utc=datetime.now(timezone.utc).isoformat(),**fields),f,ensure_ascii=False,indent=2)
            f.write("\n")
    d,q75,q05,ci=predictions()
    d.to_csv(OUT/"test_predictions.csv",index=False)
    rows=[]
    for name,frame in subset_frames(d):
        rows.extend(subset_metrics(frame,name))
    metrics=pd.DataFrame(rows)
    metrics.to_csv(OUT/"test_metrics.csv",index=False)
    plot_calibration(d)
    report(metrics,d,stamp,q75,q05,ci)


if __name__=="__main__":
    main()
