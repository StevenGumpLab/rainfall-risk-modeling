"""逐市州留出预测 → decision_curves.csv、decision_curves.md、fig_decision_curve.png。
在同一组阈值比较三模型、全部与从不转移；按县重抽计算 C2 净收益逐点区间。
成本、损失情景以县日为单位，保留负的相对经济价值。
"""
from pathlib import Path
import runpy
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parents[1]/"outputs/model"
METHOD = """# 逐市州留出预测的决策曲线

## 方法

输入为 T12b 的全部 24,156 个样本外县日，使用 C2、M 边际概率和 C3。按预测概率 ≥ p_t 判为转移。净收益 NB = TP/n − (FP/n)·p_t/(1−p_t)。阈值 0.001 至 0.05，40 个对数等距点，补入指定情景后去重。

经济价值按单位损失 L=1、转移成本 C=p_t、命中可避免损失，E模型=p_t(TP+FP)/n+FN/n，E气候=min(p_t,正例率)、E完美=p_t·正例率，V=(E气候−E模型)/(E气候−E完美)，保留负值；C2 NB 区间只重抽县、所有阈值共用同批抽样。

L=1、C=p_t 时，总是转移的费用为 p_t、从不转移为正例率 s，故 E气候=min(p_t,s)，E完美=p_t·s，E模型=p_t(TP+FP)/n+FN/n，V 保留负值。按 183 县有放回抽取同等县数，每次保留各县全部 132 天，1000 次，种子 42，报告逐阈值的 95% 百分位区间。转移数按每一万县日折算，不代表人数。"""


def main():
    d=pd.read_csv(OUT/"loco_predictions.csv").sort_values(["adcode","date"])
    assert len(d)==24156 and d.groupby("adcode").size().eq(132).all() and d.adcode.nunique()==183
    assert not d.duplicated(["adcode","date"]).any() and d.flood.sum()==136
    y=d.flood.to_numpy(dtype=bool)
    n=len(d); s=y.mean()
    thresholds=np.unique(np.r_[np.geomspace(.001,.05,40),.01,.02,.05])
    assert len(thresholds)==42
    boot=np.random.default_rng(42).integers(183,size=(1000,183))
    rows=[]
    for label,col in [("C2","C2_marg"),("M","M_marg"),("C3","C3"),("all",None),("none",None)]:
        prob=d[col].to_numpy() if col else np.full(n,float(label=="all"))
        assert np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
        for t in thresholds:
            active=prob>=t
            hits=active&y; false=active&~y
            tp,fp=hits.sum(),false.sum()
            fn=y.sum()-tp
            odds=t/(1-t)
            nb=(tp-fp*odds)/n
            cost=t*(tp+fp)/n+fn/n
            climate=min(t,s)
            value=(climate-cost)/(climate-t*s)
            lo=hi=np.nan
            if label=="C2":
                sums=(hits.astype(float)-false*odds).reshape(183,132).sum(axis=1)
                lo,hi=np.quantile(sums[boot].sum(axis=1)/n,[.025,.975])
            rows.append(dict(model=label,p_t=t,NB=nb,NB_lower95=lo,NB_upper95=hi,V=value,TP=tp,FP=fp,FN=fn,
                             TP_per10000=tp*10000/n,FP_per10000=fp*10000/n,FN_per10000=fn*10000/n,
                             avoided_FP_per10000=(n-y.sum()-fp)*10000/n))
    frame=pd.DataFrame(rows)
    frame.to_csv(OUT/"decision_curves.csv",index=False)
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),layout="constrained")
    colors=["#00668a","#bf531c","#41794e","#777777","#222222"]
    for (label,g),color in zip(frame.groupby("model",sort=False),colors):
        for ax,var in zip(axes,["NB","V"]):
            ax.plot(g.p_t,g[var],label=label,color=color,ls="--" if label in ["all","none"] else "-")
        if label=="C2":
            axes[0].fill_between(g.p_t,g.NB_lower95,g.NB_upper95,color=color,alpha=.18,label="C2 95% interval")
    for ax,title in zip(axes,["Net benefit","Relative economic value"]):
        ax.set(xscale="log",xlabel="Threshold probability (cost / loss)",ylabel=title)
        ax.legend(fontsize=8)
    fig.savefig(OUT/"fig_decision_curve.png",dpi=180); plt.close(fig)
    table=runpy.run_path(str(Path(__file__).with_name("21_loco.py")))["table"]
    sel=frame[frame.p_t.isin([.01,.02,.05])]
    lines=[METHOD,"","![决策曲线与相对经济价值](fig_decision_curve.png)","","## 指定成本损失情景","",
           *table(sel[["model","p_t","TP_per10000","FP_per10000","FN_per10000","avoided_FP_per10000","NB","NB_lower95","NB_upper95","V"]]),
           "","区间仅计算 C2 的净收益。全部 42 个阈值及原始计数见 [决策曲线数据](decision_curves.csv)。"]
    (OUT/"decision_curves.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
