"""输入 08 县日表及冻结 C2 设定；先划分原地区，再按标签分层模拟训练数据量。
逐次只以抽中县日拟合，固定完整汛期降雨条件使阈值可比。测试仅用于描述评估。
输出 learning_curve.csv/md 和中文图；外推的假定、可定义条件及理由见 METHOD。
"""
from pathlib import Path
import json
import runpy
from time import monotonic

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymc as pm
from sklearn.model_selection import StratifiedShuffleSplit

R = runpy.run_path(str(Path(__file__).with_name("27_robustness.py")))
B, OUT = R["B"], R["OUT"]
METHOD = '# 数据需求学习曲线\n\n## 方法\n\n在原 16 个训练市州内按出险标签分层、无放回抽取 25%、50%、75%、100% 县日，前三档各 10 次，末档一次。每次只以子样本拟合标准化与 C2；种子为 42 加零起重复编号。四链各预热及保留 1000 次，目标接受率 0.90，沿用变更 4 重试。对原 5 个测试市州积分两层随机截距，计算对数损失与校准斜率；测试已经结束，此处只作描述。\n\n固定 T13b 的全省 183 县前期雨量中位数及各训练县完整汛期前期中位数。全省 2% 边际阈值按 20 点 Gauss–Hermite 积分，在 0–200 mm 逐抽样求根；训练县阈值按已见两级效应与正斜率抽样反解。以等尾 90% 区间 P95/P5 衡量相对宽度，P5≤0 时比值不可定义，统计个数。训练县是否有事件按当次子样本确定。\n\n按总监澄清，任务书“含常数”为笔误。主式为无截距最小二乘 log(ratio)=c/√E，假定 E 无穷时区间比趋于 1。另拟合 log(ratio)=a+c/√E 检查敏感性，若不能随 E 增加下降到 1.5 则记无有限解。各重复编号分别合并同一个 100% 点拟合，取目标事件数的 P5/P95 描述抽样散布。外推超出观测范围，仅作量级参考。\n'
METRICS = dict(log_loss="测试对数损失",cal_slope="测试校准斜率",province_ratio="全省边际区间比",
               all_ratio="训练县区间比中位数",event_ratio="有事件县区间比中位数",zero_ratio="零事件县区间比中位数")


METHOD += "\n学习子样本第二次仍有任一诊断不达标，则同种子以 3000 次预热、目标接受率 0.99 再拟合一次，保留 1000 次抽样。末次仍未严格达标者标记保留，另列仅严格收敛拟合的外推。\n"


def learning_sample(graph,seed,history,case):
    for attempt,(tune,target) in enumerate([(1000,.90),(2000,.97),(3000,.99)],1):
        start = monotonic()
        with graph:
            fit = pm.sample(chains=4,cores=4,tune=tune,draws=1000,random_seed=seed,
                            target_accept=target,nuts_sampler="pymc",progressbar=False,
                            blas_cores=4,compute_convergence_checks=False)
        _,diag = B["diagnostics"](fit)
        strict = bool(diag["rhat"]<1.01 and min(diag["bulk"],diag["tail"])>400 and diag["divergences"]==0)
        history.append(dict(model=case,scheme="T15",attempt=attempt,tune=tune,target=target,
                            seed=seed,draws=1000,seconds=monotonic()-start,converged_strict=strict,**diag))
        print(history[-1],flush=True)
        if strict or attempt==3:
            return fit


def evaluate(train,test,base,ant,fraction,rep):
    seed = 42+rep
    if fraction < 1:
        draw = StratifiedShuffleSplit(n_splits=1,train_size=fraction,random_state=seed)
        ix,_ = next(draw.split(train,train.flood))
        sample = train.iloc[np.sort(ix)]
    else:
        sample = train
    events = int(sample.flood.sum())
    assert len(sample)==round(len(train)*fraction) and abs(events-train.flood.sum()*fraction)<=1
    assert sample.adcode.nunique()==140 and sample.city_code.nunique()==16 and sample.index.is_unique
    case = f"learning_{int(100*fraction)}"
    with R["cached_fit"](sample,case,seed,sampler=learning_sample) as fit:
        sc = R["threshold"]["scale"](fit)
        x = np.column_stack([(test[col]-mu)/sd for col,(mu,sd) in sc.items()])
        _,prob = B["predict"](fit,x,test,False)
        assert len(prob)==5676 and np.isfinite(prob).all()
        metrics = B["cv"]["probability_metrics"](test.flood,prob)
        province,county = R["boundaries"](fit,base,ant,[.02])
        province = province.iloc[0]
        ratio = county.p95.div(county.p05.where(county.p05>0))
        counts = sample.groupby("adcode").flood.sum().loc[ratio.index]
        hist = json.loads(fit.attrs["history"])
        last = hist[-1]
        row = dict(fraction=fraction,rep=rep,seed=seed,rows=len(sample),events=events,
                   log_loss=metrics["log_loss"],cal_slope=metrics["cal_slope"],
                   province_ratio=province.p95/province.p05 if province.p05>0 else np.nan,
                   province_undefined=int(province.p05<=0),province_valid_draws=int(province.valid_draws),
                   attempts=len(hist),sampling_seconds=sum(h["seconds"] for h in hist),
                   **{k:last[k] for k in ["rhat","bulk","tail","divergences","converged_strict"]})
        for prefix,group in [("all",ratio),("event",ratio[counts>0]),("zero",ratio[counts==0])]:
            row[prefix+"_ratio"] = group.median()
            row[prefix+"_undefined"] = int(group.isna().sum())
            row[prefix+"_count"] = len(group)
        print(case,rep,row,flush=True)
        return row


def regress(frame,metric,intercept):
    x = 1/np.sqrt(frame.events.to_numpy())
    y = np.log(frame[metric].to_numpy())
    assert np.isfinite(y).all()
    design = np.column_stack([x,np.ones_like(x)]) if intercept else x[:,None]
    params = np.linalg.lstsq(design,y,rcond=None)[0]
    c,a = params[0],params[1] if intercept else 0.
    gap = np.log(1.5)-a
    return a,c,(c/gap)**2 if c>0 and gap>0 else np.inf


def extrapolate(frame):
    rows = []
    full = frame[frame.fraction==1]
    for metric in ["all_ratio","event_ratio"]:
        for intercept in [False,True]:
            # 每个比例等权，先在各档对 log(ratio) 取均值；共享的完整样本点只占一档。
            point = frame.groupby("fraction").agg(events=("events","mean"),
                     ratio=(metric,lambda s:np.exp(np.log(s).mean()))).rename(columns={"ratio":metric})
            a,c,est = regress(point,metric,intercept)
            spread = [regress(pd.concat([group,full]),metric,intercept)[2]
                      for _,group in frame[frame.fraction<1].groupby("rep")]
            values = np.sort(spread)
            # 无有限解视作 +∞，避免有限值筛选带来的幸存者偏差。
            def quantile(p):
                idx = p*(len(values)-1)
                low,high = int(np.floor(idx)),int(np.ceil(idx))
                if not np.isfinite(values[high]):
                    return np.inf
                return values[low]+(idx-low)*(values[high]-values[low])
            rows.append(dict(metric=metric,free_intercept=intercept,a=a,c=c,E=est,
                             repeat_p05=quantile(.05),repeat_p95=quantile(.95),
                             repeats_no_solution=int(np.isinf(values).sum())))
    return pd.DataFrame(rows)


def figure(frame):
    plt.rcParams["font.sans-serif"] = ["PingFang SC","Heiti SC","Arial Unicode MS"]
    fig,axes = plt.subplots(2,3,figsize=(12,6.7),layout="constrained")
    for ax,(key,title) in zip(axes.flat,METRICS.items(),strict=True):
        ax.scatter(frame.events,frame[key],s=21,color="#267d84",alpha=.58)
        med = frame.groupby("fraction")[["events",key]].median()
        ax.plot(med.events,med[key],color="#214765",lw=1.6)
        ax.set(xlabel="训练出险县日数",ylabel=title)
        ax.grid(axis="y",alpha=.22)
    fig.savefig(OUT/"fig_learning_curve.png",dpi=180)
    plt.close(fig)


def main():
    start = monotonic()
    report = OUT/"learning_curve.md"
    report.write_text(METHOD)
    d = R["final"]["dataset"]()
    train,test = d[d.split=="train"],d[d.split=="test"]
    assert len(train)==18480 and train.flood.sum()==94 and len(test)==5676 and test.flood.sum()==42
    assert set(train.city_code).isdisjoint(test.city_code)
    base = R["county_frame"](train)
    ant = R["county_frame"](d).ant_mm.median()
    rows = [evaluate(train,test,base,ant,1.,0)]
    # 以最大的完整训练集记录估算全部 31 次用时，包含预测与阈值计算。
    estimate = 31*max(monotonic()-start,rows[0]["sampling_seconds"])
    repeats = 5 if estimate>4*3600 else 10
    for rep in range(repeats):
        for fraction in [.25,.5,.75]:
            rows.append(evaluate(train,test,base,ant,fraction,rep))
    frame = pd.DataFrame(rows).sort_values(["fraction","rep"])
    assert len(frame)==1+3*repeats and frame.loc[~frame.converged_strict,"attempts"].eq(3).all()
    assert not frame.duplicated(["fraction","rep"]).any() and np.isfinite(frame[list(METRICS)]).all().all()
    frame.to_csv(OUT/"learning_curve.csv",index=False)
    ext = pd.concat([extrapolate(frame).assign(scope="全部拟合"),
                     extrapolate(frame[frame.converged_strict]).assign(scope="严格收敛")],ignore_index=True)
    figure(frame)
    table = R["final"]["table"]
    summary = frame.groupby("fraction")[["events",*METRICS]].median().reset_index()
    lines = [METHOD,f"全省固定前期雨量 {ant:.5f} mm。以完整拟合估算 31 次共 {estimate/3600:.2f} 小时，实际采用每档 {repeats} 次，100% 档一次。","",
             "## 各档重复的中位数","",*table(summary),"","![各档散点和中位数](fig_learning_curve.png)","",
             "## 各次结果与收敛诊断","","区间比取各组中 P5>0 的县；undefined 为各组不可定义数。",*table(frame),"",
             "## 区间比降至 1.5 的事件数","","中心估计在各档先平均 log(ratio)，四档等权拟合。E 为训练出险县日数；repeat_p05/p95 为按重复编号外推的散布。自由截距式当 a≥log(1.5) 或 c≤0 时无有限解。","",
             f"严格收敛 {int(frame.converged_strict.sum())}/{len(frame)}，两种口径见下表。", "", *table(ext.replace(np.inf,"无有限解")),"","外推超出观测范围，仅作量级参考。图中散点为每次重复，实线连接各档中位数。测试结果未参与模型或阈值选择。","",
             f"脚本用时 {monotonic()-start:.1f} 秒。建议清单条目：28｜分层县日学习曲线、区间比与事件数外推。"]
    report.write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
