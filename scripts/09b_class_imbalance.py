"""09b 类别不平衡实验：当日出险判别（含当日雨量，不能解释为提前预警）。

输入 data/processed/model_table.csv（先读 split 再跳过测试记录）、feature_sets.json
中的 v2_index 全部 32 项，避免全训练集特征筛选偏差。输出 outputs/model/imbalance_cv.csv、
imbalance_report.md、fig_imbalance_calibration.png。--smoke 只跑首 4 折，不写正式输出。
宽口径 flood 为主，严格口径 flood_damage 对全部组合复跑，沿用宽口径的 09 分折。
每个外训练折按市州再均分 4 折，用内层折外预测定阈值，减少小验证集的阈值波动。
A 原样、B 折内类别权重、C/D 保留全部正例并抽 10/50 倍负例、E 在 C 上按真实
负例保留率还原先验。欠采样只在 Pipeline.fit 内发生；LR 在实际拟合样本上标准化。
三个固定种子先逐行平均（E 先逐种子校正），以减小抽样波动。RF 参数复用 09。
报告折均值和样本标准差，保留未采样的验证分布；校准回归含截距、无正则，
仅在计算 logit 时将概率截至 [1e-12,1-1e-12]。校准诊断不改变预测。
"""
import argparse
import json
import runpy
from pathlib import Path
from time import monotonic

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, fbeta_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

PREVIOUS = runpy.run_path(str(Path(__file__).with_name("09_rf_feature_importance.py")))
P, OUT = PREVIOUS["P"], PREVIOUS["OUTD"]
LABELS = ("flood", "flood_damage")
LEARNERS = ("LR", "RF")
SCHEMES = "ABCDE"
SEEDS = (42, 43, 44)
METRICS = ["base_rate", "pr_auc", "roc_auc", "brier", "slope", "intercept", "eo",
           "recall", "precision", "f2"]


def load_train():
    sets = json.loads((P / "feature_sets.json").read_text())
    feats = sum(sets["v2_index"].values(), [])
    path = P / "model_table.csv"
    split = pd.read_csv(path, usecols=["split"]).split
    assert set(split) == {"train", "test"}
    tr = pd.read_csv(path, skiprows=(split.index[split.eq("test")] + 1).tolist(),
                     usecols=["adcode", "date", "city_code", "split", *LABELS, *feats])
    assert tr.split.eq("train").all() and len(tr) == 18480 and tr.adcode.nunique() == 140
    assert tr.city_code.nunique() == 16 and not tr.duplicated(["adcode", "date"]).any()
    assert tr.notna().all().all() and len(set(feats)) == len(feats) == 32
    assert np.isfinite(tr[feats]).all().all()
    assert tr[list(LABELS)].isin([0, 1]).all().all() and tuple(tr[list(LABELS)].sum()) == (95, 92)
    return tr, tr[feats].to_numpy()


class FoldClassifier(ClassifierMixin, BaseEstimator):
    """Pipeline 的最终估计器；采样、缩放、权重仅在传入 fit 的数据上确定。"""

    def __init__(self, learner, scheme, seed):
        self.learner = learner
        self.scheme = scheme
        self.seed = seed

    def fit(self, X, y):
        positive, negative = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        assert positive.size and negative.size
        self.retention_ = 1.0
        if self.scheme in ("C", "D"):
            n = min((10 if self.scheme == "C" else 50) * len(positive), len(negative))
            sampled = np.random.default_rng(self.seed).choice(negative, n, replace=False)
            idx = np.sort(np.r_[positive, sampled])
            self.retention_ = n / len(negative)
            X, y = X[idx], y[idx]
        if self.learner == "LR":
            weight = "balanced" if self.scheme == "B" else None
            self.model_ = make_pipeline(StandardScaler(), LogisticRegression(
                C=1.0, class_weight=weight, tol=1e-9, max_iter=2000))
        else:
            params = PREVIOUS["RF_PARAMS"].copy()
            params["class_weight"] = "balanced_subsample" if self.scheme == "B" else None
            self.model_ = RandomForestClassifier(**params)
        self.model_.fit(X, y)
        self.classes_ = self.model_.classes_
        return self

    def predict_proba(self, X):
        return self.model_.predict_proba(X)


def fit_predict(X, y, fit, val, learner, audit=False):
    """返回原始分布上的逐种子预测；E 与 C 复用完全相同的抽样和拟合。"""
    predictions = {s: [] for s in SCHEMES}
    train_eo = None
    for scheme in "ABCD":
        for seed in SEEDS if scheme in "CD" else SEEDS[:1]:
            model = Pipeline([("fold_model", FoldClassifier(learner, scheme, seed))])
            model.fit(X[fit], y[fit])
            p = model.predict_proba(X[val])[:, 1]
            predictions[scheme].append(p)
            if audit and learner == "LR" and scheme == "A":
                train_eo = model.predict_proba(X[fit])[:, 1].sum() / y[fit].sum()
            if scheme == "C":
                r = model[-1].retention_
                predictions["E"].append(p * r / (1 - p + p * r))
    return predictions, train_eo


def inner_splits(groups, fit, fold):
    cities = np.unique(groups[fit])
    assert len(cities) == 12
    rng = np.random.default_rng(42 + fold)
    for part in np.array_split(rng.permutation(cities), 4):
        held = np.isin(groups[fit], part)
        yield fit[~held], fit[held]


def choose_threshold(y, p):
    prec, rec, thresholds = precision_recall_curve(y, p)
    viable = np.flatnonzero(rec[:-1] >= .7)
    best = viable[np.lexsort((-rec[viable], -prec[viable]))[0]]
    return thresholds[best]


def evaluate(y, p, threshold):
    logits = logit(np.clip(p, 1e-12, 1 - 1e-12))
    calibration = LogisticRegression(C=np.inf, tol=1e-11, max_iter=2000).fit(logits[:, None], y)
    pred = p >= threshold
    return dict(pr_auc=average_precision_score(y, p), roc_auc=roc_auc_score(y, p),
                brier=brier_score_loss(y, p), slope=calibration.coef_[0, 0],
                intercept=calibration.intercept_[0], eo=p.sum() / y.sum(),
                expected=p.sum(), recall=recall_score(y, pred),
                precision=precision_score(y, pred, zero_division=0), f2=fbeta_score(y, pred, beta=2))


def run_cv(tr, X, smoke):
    groups = tr.city_code.to_numpy()
    splits = PREVIOUS["grouped_splits"](tr.flood.to_numpy(), groups)[:4 if smoke else 20]
    rows, pooled = [], {}
    for fold, (repeat, fit, val) in enumerate(splits):
        assert not np.intersect1d(groups[fit], groups[val]).size
        assert np.array_equal(np.sort(np.r_[fit, val]), np.arange(len(tr)))
        for label in LABELS:
            y = tr[label].to_numpy()
            n_val, pos_val = len(val), int(y[val].sum())
            for learner in LEARNERS:
                inner = pd.DataFrame(index=fit, columns=list(SCHEMES), dtype=float)
                for i_fit, i_val in inner_splits(groups, fit, fold):
                    assert not np.intersect1d(groups[i_fit], groups[i_val]).size
                    assert inner.loc[i_val].isna().all().all()
                    pred, _ = fit_predict(X, y, i_fit, i_val, learner)
                    for s in SCHEMES:
                        inner.loc[i_val, s] = np.mean(pred[s], axis=0)
                assert np.isfinite(inner).all().all()
                thresholds = {s: choose_threshold(y[fit], inner[s]) for s in SCHEMES}
                pred, train_eo = fit_predict(X, y, fit, val, learner, audit=True)
                for s in SCHEMES:
                    p = np.mean(pred[s], axis=0)
                    assert len(p) == n_val and y[val].sum() == pos_val
                    assert np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all()
                    ap_sd = (np.std([average_precision_score(y[val], z) for z in pred[s]], ddof=1)
                             if s in "CDE" else None)
                    rows.append(dict(label=label, learner=learner, scheme=s, fold=fold, repeat=repeat,
                                     n_val=n_val, pos_val=pos_val, base_rate=pos_val / n_val,
                                     threshold=thresholds[s], seed_ap_sd=ap_sd,
                                     lr_a_train_eo=train_eo if s == "A" else None,
                                     **evaluate(y[val], p, thresholds[s])))
                    pooled.setdefault((label, learner, s), []).append((y[val], p))
        print(f"完成外折 {fold + 1}/{len(splits)}", flush=True)
    return pd.DataFrame(rows), pooled


def calibration_plot(pooled):
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), sharex=True, sharey=True)
    for row, label in enumerate(LABELS):
        for col, learner in enumerate(LEARNERS):
            ax = axes[row, col]
            ax.plot([0, 1], [0, 1], "--", color="0.6", lw=1)
            for scheme, marker in zip(SCHEMES, "os^DP"):
                y, p = (np.concatenate(a) for a in zip(*pooled[label, learner, scheme]))
                ordered = np.argsort(p, kind="stable")
                bins = np.array_split(ordered, 10)
                ax.plot([p[i].mean() for i in bins], [y[i].mean() for i in bins],
                        marker=marker, ms=4, lw=1, label=scheme)
            ax.set(xscale="symlog", yscale="symlog", title=f"{label} · {learner}")
            ax.set_xscale("symlog", linthresh=.001)
            ax.set_yscale("symlog", linthresh=.001)
            ax.set_xlim(-.0001, 1)
            ax.set_ylim(-.0001, 1)
            ticks = [0, .001, .01, .1, 1]
            ax.set_xticks(ticks, labels=["0", ".001", ".01", ".1", "1"])
            ax.set_yticks(ticks, labels=["0", ".001", ".01", ".1", "1"])
            ax.grid(alpha=.2)
            if row == 1:
                ax.set_xlabel("Mean predicted probability")
            if col == 0:
                ax.set_ylabel("Observed event rate")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncol=5)
    fig.suptitle("Out-of-fold calibration · 10 equal-count bins · 20 folds")
    fig.tight_layout(rect=[0, .045, 1, .96])
    fig.savefig(OUT / "fig_imbalance_calibration.png", dpi=180)
    plt.close(fig)


def audit_and_report(df, smoke):
    folds = 4 if smoke else 20
    keys = ["label", "learner", "scheme"]
    assert len(df) == 20 * folds and not df.duplicated(keys + ["fold"]).any()
    assert df.groupby(keys).size().eq(folds).all()
    assert np.isfinite(df[METRICS + ["threshold"]]).all().all()
    assert df.loc[df.scheme.isin(list("CDE")), "seed_ap_sd"].notna().all()
    totals = df.groupby(keys + ["repeat"])[["n_val", "pos_val", "expected"]].sum()
    assert totals.n_val.eq(18480).all()
    for label, pos in zip(LABELS, (95, 92)):
        assert totals.loc[label].pos_val.eq(pos).all()
    lines = ["# T06 类别不平衡实验", "",
             "训练集 18,480 个县日，140 县、16 市州。v2_index 全部 32 项；当日出险判别。宽口径 flood 为主，严格口径 flood_damage 复用全部分折和种子。",
             "", "外层按市州 4 折 × 5 次，表中为 20 个外层验证折指标的等权均值 ± 样本标准差。PR-AUC 用 average precision，随机猜测列为验证折基率。各折验证保留原始行数和正例数。",
             "", "A 原样，B 类别加权，C/D 负正比 10:1 / 50:1，E 为 C 加先验校正。欠采样仅在训练时使用，固定种子 42、43、44。每个种子先生成概率（E 先校正），再逐行平均。CSV 的 seed_ap_sd 为三个种子的验证 AP 样本标准差；A/B 无抽样种子波动，该列留空。",
             "", "每个外训练折内按市州再做 4 折，打乱种子为 42 加外折编号（从 0 起）。在内层折外预测上选择召回率至少 0.7 时精确率最高的阈值，并列取召回更高者。整外训练折重拟合，外层只评估。校准截距、斜率由带截距的无正则逻辑回归给出。SMOTE 可能在时空相关的县日之间合成不存在的县日，未纳入比较（van den Goorbergh 等，2022，JAMIA）。"]
    passed = True
    for label in LABELS:
        part = df[df.label.eq(label)]
        means = part.groupby(["learner", "scheme"])[METRICS].mean()
        sds = part.groupby(["learner", "scheme"])[METRICS].std()
        lines += ["", f"## {label}", "", "| 学习器 | 方案 | 随机猜测 | PR-AUC | ROC-AUC | Brier | 校准斜率 | 校准截距 | E/O | 召回率 | 精确率 | F2 |",
                  "|---|---|" + "---:|" * len(METRICS)]
        for key, m in means.iterrows():
            lines.append("| " + " | ".join([*key, *[f"{m[c]:.5f} ± {sds.loc[key, c]:.5f}" for c in METRICS]]) + " |")
        summary = totals.loc[(label, "LR", "A")]
        eo = (summary.expected / summary.pos_val).mean()
        train_eo = part.loc[part.lr_a_train_eo.notna(), "lr_a_train_eo"]
        ok = .8 <= eo <= 1.25 and train_eo.between(.95, 1.05).all()
        passed &= ok
        lines += ["", f"LR-A 合并折外 E/O（每次重复汇总再平均）为 {eo:.6f}，逐折均值 {means.loc[('LR','A'),'eo']:.6f}。训练拟合比均值 {train_eo.mean():.6f}，范围 {train_eo.min():.6f}–{train_eo.max():.6f}；验收{'通过' if ok else '不通过'}。"]
        for learner in LEARNERS:
            c, e = [means.loc[(learner, s), "eo"] for s in "CE"]
            ok = abs(e - 1) < abs(c - 1)
            passed &= ok
            lines.append(f"\n{learner} 的 E/O 折均值由 C 的 {c:.5f} 变为 E 的 {e:.5f}；距 1 的绝对偏差由 {abs(c-1):.5f} 变为 {abs(e-1):.5f}。")
        best = {"PR-AUC 最高": ("pr_auc", means.pr_auc.idxmax()), "Brier 最低": ("brier", means.brier.idxmin()),
                "斜率距 1 最近": ("slope", (means.slope-1).abs().idxmin()),
                "截距距 0 最近": ("intercept", means.intercept.abs().idxmin()),
                "|ln(E/O)| 最小": ("eo", np.log(means.eo).abs().idxmin())}
        lines += ["", "按 20 折均值分别比较："]
        for caption, (metric, key) in best.items():
            lines.append(f"\n- {caption}：{'-'.join(key)}，{metric} = {means.loc[key, metric]:.6f}。")
    lines += ["", "![分标签、学习器的折外校准图](fig_imbalance_calibration.png)", "",
              "每个点是 20 折合并预测按概率排序后的一个等频箱；并列概率按原顺序分配。横轴为箱内平均概率，纵轴为实际出险率，虚线为理想校准线。两轴在 0–0.001 为线性，其上为对数。每个县日在 5 次重复中各出现一次。"]
    return "\n".join(lines) + "\n", passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="首个重复的 4 折，自检且不写正式文件")
    args = parser.parse_args()
    started = monotonic()
    tr, X = load_train()
    with threadpool_limits(limits=1, user_api="blas"):
        df, pooled = run_cv(tr, X, args.smoke)
    report, passed = audit_and_report(df, args.smoke)
    if not args.smoke:
        OUT.mkdir(exist_ok=True, parents=True)
        df.to_csv(OUT / "imbalance_cv.csv", index=False)
        calibration_plot(pooled)
        elapsed = monotonic() - started
        (OUT / "imbalance_report.md").write_text(report + f"\n完整版运行用时 {elapsed:.1f} 秒。\n", encoding="utf-8")
        assert passed, "经验指标未通过，见报告"
    print(f"完成 {len(df)} 行，耗时 {monotonic() - started:.1f} 秒，经验指标检查 {passed}", flush=True)


if __name__ == "__main__":
    main()
