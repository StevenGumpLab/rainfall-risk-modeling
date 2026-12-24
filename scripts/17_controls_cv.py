"""读取训练县分析表、固定市州折、选定窗口，生成 controls_cv 报告、逐折指标及四份 OOF。
C1 的雨量 P90 是本县整个汛期的无标签描述量，易发性 Q75 在训练折逐县计算。
C3 折内标准化，Firth 修正得分减轻小样本偏差，FLIC 单独校正截距以恢复训练基率。
C4 在训练折阳性县日的毫米尺度上估计 P5，县日 bootstrap 衡量阈值不确定性。
随机分层五折沿用同一 C3 模型，以量化分折方式导致的性能差异。
"""
import json
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

windows = runpy.run_path(str(Path(__file__).with_name("16_window_selection.py")))
cv = windows["cv"]


def firth_flic(x, y):
    x = np.column_stack([np.ones(len(x)), x])
    y = np.asarray(y)
    beta = np.zeros(x.shape[1])
    beta[0] = logit(y.mean())

    def information(b):
        eta = x @ b
        w = expit(eta)*expit(-eta)
        info = x.T @ (w[:,None]*x)
        sign, logdet = np.linalg.slogdet(info)
        objective = np.sum(y*eta-np.logaddexp(0,eta))+.5*logdet if sign>0 else -np.inf
        return w, info, objective

    for _ in range(200):
        w, info, objective = information(beta)
        h = w*np.einsum("ij,jk,ik->i",x,np.linalg.inv(info),x,optimize=True)
        p = expit(x @ beta)
        score = x.T @ (y-p+h*(.5-p))
        step = np.linalg.solve(info,score)
        if np.max(np.abs(step)) < 1e-8:
            break
        for _ in range(30):
            if information(beta+step)[2] >= objective-1e-10:
                break
            step *= .5
        else:
            raise ArithmeticError("Firth 步长回退失败")
        beta += step
    else:
        raise ArithmeticError("Firth 修正得分未收敛")
    corrected = beta.copy()
    offset = x[:,1:] @ beta[1:]
    corrected[0] = cv["offset_intercept"](y,offset)
    assert abs(expit(corrected[0]+offset).mean()-y.mean()) < 1e-6
    return beta, corrected


def firth_selftest():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(10000,3))
    y = rng.binomial(1,expit(-.8+x @ [.4,-.6,.3]))
    firth, flic = firth_flic(x,y)
    mle = LogisticRegression(C=np.inf,tol=1e-11,max_iter=1000).fit(x,y)
    diff = np.abs(firth-np.r_[mle.intercept_,mle.coef_.ravel()]).max()
    error = abs(expit(flic[0]+x @ flic[1:]).mean()-y.mean())
    assert diff < .02 and error < 1e-6
    return f"模拟样本 n=10000，Firth 与无惩罚 MLE 最大系数差 {diff:.8f}（要求 <0.02），FLIC 基率绝对误差 {error:.3g}（要求 <1e-6）。"


def md_table(frame):
    lines = ["|"+"|".join(frame.columns)+"|","|"+"|".join(["---"]*len(frame.columns))+"|"]
    for row in frame.itertuples(index=False,name=None):
        lines.append("|"+"|".join(f"{v:.6f}" if isinstance(v,float) else str(v) for v in row)+"|")
    return lines


def main():
    data = pd.read_csv(cv["P"]/"train_analysis.csv")
    cv["check_training"](data)
    tests = [cv["metric_selftest"](),firth_selftest()]
    selected = json.loads((cv["P"]/"selected_window.json").read_text())
    x = data[windows["predictor_columns"](**selected)]
    raw = data[selected["trigger"].removeprefix("lr_")]
    y = data.flood.to_numpy()
    assert data.groupby("adcode").susc_mtn_tr.nunique().eq(1).all()
    p90 = data.groupby("adcode").rain_sum_24h.transform("quantile",q=.9)
    schemes = [("grouped", list(cv["fixed_folds"](data)))]
    random = StratifiedKFold(n_splits=5,shuffle=True,random_state=42)
    schemes.append(("random", [(0,i,tr,va) for i,(tr,va) in enumerate(random.split(x,y))]))
    scores = []
    predictions = {k:[] for k in ["C1","C3","C4","C3_random"]}
    for scheme, splits in schemes:
        for rep,fold,tr,va in splits:
            design = windows["design_pipeline"]()
            _, beta = firth_flic(design.fit_transform(x.iloc[tr]),y[tr])
            p = expit(beta[0]+design.transform(x.iloc[va]) @ beta[1:])
            ids = data.iloc[va][["adcode","date","flood"]].assign(rep=rep,fold=fold)
            ids = ids[["rep","fold","adcode","date","flood"]]
            prefix = dict(scheme=scheme,rep=rep,fold=fold,n=len(va),events=int(y[va].sum()))
            probabilities = cv["probability_metrics"](y[va],p)
            scores.append(dict(**prefix,model="C3",**probabilities))
            key = "C3" if scheme=="grouped" else "C3_random"
            predictions[key].append(ids.assign(p=p))
            if scheme == "random":
                continue
            q75 = data.iloc[tr].drop_duplicates("adcode").susc_mtn_tr.quantile(.75)
            c1 = (data.rain_sum_24h.iloc[va].ge(p90.iloc[va]) & data.susc_mtn_tr.iloc[va].ge(q75)).astype(int)
            events = raw.iloc[tr].to_numpy()[y[tr]==1]
            threshold = np.quantile(events,.05)
            rng = np.random.default_rng(42)
            samples = rng.choice(events,size=(1000,len(events)),replace=True)
            low, high = np.quantile(np.quantile(samples,.05,axis=1),[.05,.95])
            c4 = raw.iloc[va].ge(threshold).astype(int)
            for model,pred,params in [
                ("C1",c1,dict(susc_q75=q75)),
                ("C4",c4,dict(threshold_mm=threshold,lower90_mm=low,upper90_mm=high)),
            ]:
                predictions[model].append(ids.assign(pred=pred))
                scores.append(dict(**prefix,model=model,**params,**cv["binary_metrics"](y[va],pred)))
    scores = pd.DataFrame(scores)
    assert len(scores)==65
    report = ["# 当日出险判别对照", "", "仅使用 140 个训练县。市州分组 4 折 × 5 次，随机县日按 flood 分层 5 折、种子 42。"
              "C3 固定窗口为 "+selected["trigger"]+" + "+selected["antecedent"]+"。标准化在每个训练折拟合后构造交互。",
              "C1 采用县内汛期 132 天雨量 P90 和训练折各县山区易发性 Q75。C4 在训练折出险县日按等概率有放回抽取同样本量，"
              "固定种子 42，用 1000 次 P5 的第 5/95 百分位形成 90% 区间。阈值等号计入触发。",
              "概率指标取各折等权均值。AP 为 average precision，基线为各折正例率，O/E 为观测数除以预测数。"
              "校准斜率含自由截距，校准截距固定斜率为 1；固定误报率检出率以验证负例概率的 99%、95% 分位为切点。"
              "这些验证阈值仅描述判别能力。分组各折重复使用同一批县，选窗标准误仅作约定界限。",
              "", "## 自测", "", *tests,"", "## C3 等权折均值", ""]
    prob_cols = list(probabilities)
    means = scores[scores.model.eq("C3")].groupby("scheme")[prob_cols].mean()
    comparison = pd.DataFrame({"指标":means.columns,"分组":means.loc["grouped"],
                               "随机":means.loc["random"],"随机减分组":means.loc["random"]-means.loc["grouped"]})
    report += md_table(comparison)
    pooled = []
    for key, frames in predictions.items():
        pred = pd.concat(frames,ignore_index=True)
        reps = 1 if key=="C3_random" else 5
        assert len(pred)==reps*len(data) and not pred.duplicated(["rep","adcode","date"]).any()
        assert pred.groupby("rep").flood.sum().eq(94).all() and pred.notna().all().all()
        pred.to_csv(cv["OUT"]/f"cv_oof_{key}.csv",index=False)
        if key in ["C1","C4"]:
            pooled.append(dict(model=key,hits=int((pred.flood*pred.pred).sum()),triggers=int(pred.pred.sum()),
                               **cv["binary_metrics"](pred.flood,pred.pred)))
    report += ["", "## C1、C4 合计", "", "将 20 个验证折混淆计数加总；每个训练县日出现 5 次，共 92,400 行、470 个阳性。","",
               *md_table(pd.DataFrame(pooled)), "", "## C1、C4 分折指标与阈值", ""]
    for name, extra in [("C1",["susc_q75"]),("C4",["threshold_mm","lower90_mm","upper90_mm"])]:
        report += ["", f"### {name}", "", *md_table(scores.loc[scores.model.eq(name),["rep","fold","n","events",*extra,"pod","pofd","tss"]])]
    scores.to_csv(cv["OUT"]/"controls_cv_folds.csv",index=False)
    (cv["OUT"]/"controls_cv.md").write_text("\n".join(report)+"\n")
    print("\n".join(tests))
    print(comparison.to_string(index=False))
    print(pd.DataFrame(pooled).to_string(index=False))


if __name__ == "__main__":
    main()
