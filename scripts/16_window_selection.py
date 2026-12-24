"""从 train_analysis.csv 和固定 cv_folds.csv 对四个预设窗口计算 20 折验证损失，
输出 window_selection.md、window_selection_folds.csv、selected_window.json。
每折的标准化先于交互构造，避免从验证市州估计参数。按预设一标准误规则选窗，
在选定前期窗口下单独判定 H2；选择与假设判定的标准不同。
"""
from itertools import product
import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

cv = runpy.run_path(str(Path(__file__).with_name("15_cv_design.py")))
TRIG = ["lr_rain_sum_24h","lr_rain_max_3h"]
ANTE = ["lr_rain_prev_7d","lr_rain_prev_14d"]


def predictor_columns(trigger, antecedent):
    assert trigger in TRIG and antecedent in ANTE
    return [trigger, antecedent, "susc_mtn_tr", "susc_flat_tr", "log_pop2025"]


def add_interaction(z):
    return np.column_stack([z,z[:,0]*z[:,2]])


def design_pipeline():
    return make_pipeline(StandardScaler(), FunctionTransformer(add_interaction))


def main():
    data = pd.read_csv(cv["P"]/"train_analysis.csv")
    cv["check_training"](data)
    rows = []
    for rep, fold, tr, va in cv["fixed_folds"](data):
        for trigger, antecedent in product(TRIG,ANTE):
            x = data[predictor_columns(trigger,antecedent)]
            model = make_pipeline(design_pipeline(), LogisticRegression(C=1.,tol=1e-10,max_iter=1000))
            model.fit(x.iloc[tr],data.flood.iloc[tr])
            loss = log_loss(data.flood.iloc[va],model.predict_proba(x.iloc[va])[:,1])
            rows.append((rep,fold,trigger,antecedent,loss))
    scores = pd.DataFrame(rows,columns=["rep","fold","trigger","antecedent","log_loss"])
    assert len(scores)==80 and not scores.duplicated(list(scores.columns[:-1])).any()
    summary = scores.groupby(["trigger","antecedent"]).log_loss.agg(["mean","sem"])
    best = summary["mean"].idxmin()
    short = (TRIG[1],summary.loc[TRIG[1],"mean"].idxmin())
    gap = summary.loc[short,"mean"]-summary.loc[best,"mean"]
    se = summary.loc[best,"sem"]
    chosen = short if gap < se else best
    lines = ["# 降雨窗口选择与 H2", "", "仅用训练县。每折按训练行标准化五个主变量，随后计算标准化触发量 × 标准化山区易发性。L2 逻辑回归 C=1。衡量的是当日出险判别。",
             "", "|触发|前期|20 折平均对数损失|标准误|", "|---|---|---:|---:|"]
    for (t,a), row in summary.iterrows():
        lines.append(f"|{t}|{a}|{row['mean']:.9f}|{row['sem']:.9f}|")
    lines += ["", "## 配对比较", "", "|前期|3 小时损失较低折数|24 小时损失较低折数|相等折数|",
              "|---|---:|---:|---:|"]
    for a in ANTE:
        pair = scores[scores.antecedent.eq(a)].pivot(index=["rep","fold"],columns="trigger",values="log_loss")
        delta = pair[TRIG[1]]-pair[TRIG[0]]
        lines.append(f"|{a}|{(delta<0).sum()}|{(delta>0).sum()}|{(delta==0).sum()}|")
        if a == chosen[1]:
            wins = int((delta<0).sum())
            supported = summary.loc[(TRIG[1],a),"mean"] < summary.loc[(TRIG[0],a),"mean"] and wins>=14
    verdict = "成立" if supported else "不成立"
    lines += ["", f"最小平均损失组合为 {best[0]} + {best[1]}。最佳 3 小时组合相对它的损失差为 {gap:.9f}，"
              f"判定界限为最小损失组合自身的标准误 {se:.9f}（样本标准差/√20），严格小于界限时优先 3 小时。",
              f"选定 {chosen[0]} + {chosen[1]}。在此前期窗口，3 小时组合有 {wins}/20 折损失更低。**H2 {verdict}**。",
              "", "一标准误规则参照 Hastie, Tibshirani & Friedman, The Elements of Statistical Learning (2009), §7.10。"
              "分组验证折重复使用同一批县，折间不独立，SE 仅用于事先约定的判定界限。"
              "选窗与对照共用训练折，选后指标用于内部比较。"]
    scores.to_csv(cv["OUT"]/"window_selection_folds.csv",index=False)
    (cv["OUT"]/"window_selection.md").write_text("\n".join(lines)+"\n")
    (cv["P"]/"selected_window.json").write_text(json.dumps(dict(trigger=chosen[0],antecedent=chosen[1]),indent=2)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
