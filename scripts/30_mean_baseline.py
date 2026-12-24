"""平均概率法基准（分析计划变更 11，计划外、测试后补充的对照，不改任何已有模型）。

输入（均为已有输出，不重拟合任何模型）：
  outputs/model/cv_oof_C2.csv          20 折市州分组交叉验证的县日、折号与标签
  outputs/model/bayes_cv_folds.csv     M、C2 分组交叉验证逐折指标（边际预测）
  outputs/model/controls_cv_folds.csv  C3 分组交叉验证逐折指标
  outputs/model/test_predictions.csv   一次性测试的逐行预测
  outputs/model/loco_predictions.csv   逐个留出市州的逐行样本外预测
输出：
  outputs/model/mean_baseline.csv        三种方案下平均概率法的指标与各模型技能评分
  outputs/model/mean_baseline_dc.csv     平均概率法在决策曲线 42 个阈值上的 NB、V
  outputs/model/mean_baseline.md
口径：
  平均概率法对每个待评价县日给同一个概率＝“训练部分”的平均出险率：
  交叉验证用该折训练市州，测试用 140 个训练县，逐个留出市州用其余 20 个市州。
  它不看雨量，ROC-AUC 恒为 0.5、PR-AUC 等于正例率，校准斜率无定义。
  技能评分＝1 − 模型损失 / 平均概率法损失（对数损失与 Brier 各算一次）；
  交叉验证逐折计算后取 20 折均值，测试与逐个留出市州用合并值。
"""
from pathlib import Path

import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parents[1] / "outputs/model"


def loss(y, p):
    p = np.broadcast_to(p, y.shape).astype(float)
    return dict(log_loss=float(-np.mean(y*np.log(p) + (1-y)*np.log1p(-p))),
                brier=float(np.mean((y-p)**2)), oe=float(y.sum()/p.sum()))


def main():
    rows = []
    # 1. 20 折交叉验证
    oof = pd.read_csv(OUT/"cv_oof_C2.csv", usecols=["rep", "fold", "flood"])
    assert len(oof) == 92400 and oof.groupby("rep").flood.sum().eq(94).all()
    bayes = pd.read_csv(OUT/"bayes_cv_folds.csv").query("scheme=='grouped' and mode=='marg'")
    c3 = pd.read_csv(OUT/"controls_cv_folds.csv").query("scheme=='grouped' and model=='C3'")
    assert len(bayes) == 40 and len(c3) == 20
    folds = []
    for (rep, fold), g in oof.groupby(["rep", "fold"]):
        y = g.flood.to_numpy()
        p_train = (94 - y.sum()) / (18480 - len(y))
        b0 = loss(y, p_train)
        rec = dict(rep=rep, fold=fold, p_train=p_train, **{f"B0_{k}": v for k, v in b0.items()})
        for name, src in [("M", bayes[bayes.model == "M"]), ("C2", bayes[bayes.model == "C2"]), ("C3", c3)]:
            r = src[(src.rep == rep) & (src.fold == fold)]
            assert len(r) == 1
            for k in ["log_loss", "brier"]:
                rec[f"{name}_skill_{k}"] = 1 - r[k].iloc[0] / b0[k]
        folds.append(rec)
    folds = pd.DataFrame(folds)
    assert len(folds) == 20
    cv = dict(scheme="20折交叉验证", p_mean=folds.p_train.mean(),
              **{k[3:]: folds[k].mean() for k in ["B0_log_loss", "B0_brier", "B0_oe"]})
    for name in ["M", "C2", "C3"]:
        for k in ["log_loss", "brier"]:
            cv[f"{name}_skill_{k}"] = folds[f"{name}_skill_{k}"].mean()
            cv[f"{name}_skill_{k}_folds_pos"] = int((folds[f"{name}_skill_{k}"] > 0).sum())
    rows.append(cv)

    # 2. 一次性测试与 3. 逐个留出市州
    for scheme, file, cols in [("一次性测试", "test_predictions.csv", {"M": "M_marg", "C2": "C2_marg", "C3": "C3"}),
                               ("逐个留出市州", "loco_predictions.csv", {"M": "M_marg", "C2": "C2_marg", "C3": "C3"})]:
        d = pd.read_csv(OUT/file)
        y = d.flood.to_numpy()
        if scheme == "一次性测试":
            assert len(d) == 5676 and y.sum() == 42
            p0 = np.full(len(d), 94/18480)
        else:
            assert len(d) == 24156 and y.sum() == 136
            city = d.groupby("city_code").flood.agg(["sum", "size"])
            p0 = d.city_code.map((136 - city["sum"]) / (24156 - city["size"])).to_numpy()
        b0 = loss(y, p0)
        rec = dict(scheme=scheme, p_mean=p0.mean(), **b0)
        for name, col in cols.items():
            m = loss(y, d[col].to_numpy())
            for k in ["log_loss", "brier"]:
                rec[f"{name}_skill_{k}"] = 1 - m[k] / b0[k]
        rows.append(rec)
        if scheme == "逐个留出市州":
            loco_y, loco_p0 = y.astype(bool), p0
    res = pd.DataFrame(rows)
    res.to_csv(OUT/"mean_baseline.csv", index=False)

    # 决策曲线：与 24 相同的阈值与公式
    dc = pd.read_csv(OUT/"decision_curves.csv")
    thresholds = np.sort(dc.p_t.unique())
    assert len(thresholds) == 42
    n, s = len(loco_y), loco_y.mean()
    out = []
    for t in thresholds:
        act = loco_p0 >= t
        tp, fp = (act & loco_y).sum(), (act & ~loco_y).sum()
        fn = loco_y.sum() - tp
        cost = t*(tp+fp)/n + fn/n
        climate = min(t, s)
        out.append(dict(model="B0", p_t=t, NB=(tp - fp*t/(1-t))/n,
                        V=(climate-cost)/(climate-t*s), TP=tp, FP=fp, FN=fn))
    pd.DataFrame(out).to_csv(OUT/"mean_baseline_dc.csv", index=False)

    lines = ["# 平均概率法基准（变更 11）", "", __doc__.split("口径：")[1].strip(), "",
             "| 方案 | 平均概率 | 对数损失 | Brier | O/E | 技能(对数损失) M / C2 / C3 | 技能(Brier) M / C2 / C3 |",
             "|---|---|---|---|---|---|---|"]
    for r in res.itertuples():
        lines.append(f"|{r.scheme}|{r.p_mean:.5f}|{r.log_loss:.5f}|{r.brier:.6f}|{r.oe:.3f}|"
                     f"{r.M_skill_log_loss:.3f} / {r.C2_skill_log_loss:.3f} / {r.C3_skill_log_loss:.3f}|"
                     f"{r.M_skill_brier:.4f} / {r.C2_skill_brier:.4f} / {r.C3_skill_brier:.4f}|")
    lines += ["", "交叉验证中技能评分为正的折数（对数损失）：" +
              "，".join(f"{m} {int(cv[f'{m}_skill_log_loss_folds_pos'])}/20" for m in ["M", "C2", "C3"])]
    (OUT/"mean_baseline.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
