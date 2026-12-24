"""09 随机森林特征重要性（只用训练集）→ 筛选建议

输入  data/processed/model_table.csv、data/processed/feature_sets.json（08）
用法  python scripts/09_rf_feature_importance.py [v2_index|v1_raw|v3_rel] [flood_damage|flood]
      默认 v2_index 和出险 flood_damage；flood 为含险情的宽口径对照。
输出  outputs/model/rf_importance_<set>_<label>.csv          每个候选特征的重要性和筛选结果
      outputs/model/rf_cv_scores_<set>_<label>.csv
      outputs/model/fig_rf_importance_<set>_<label>.png      置换重要性图
      data/processed/selected_features_<set>_<label>.json    建议保留的特征

做法
  1. 只用 split == train 的样本，测试集完全不碰，避免特征筛选把测试集信息漏进模型。
  2. 在训练集内按市州分组 4 折（把 16 个市州随机打乱后均分 4 组）：每折用 3 折训练随机森林，
     在留出的 1 折上算置换重要性（打乱该特征后 PR-AUC 下降多少，每次打乱重复 5 次取均值）。
     灾情样本只有约 95 个，单次 4 折结果很不稳，所以换 5 种随机分折各跑一遍，共 20 折。
     （没用 StratifiedGroupKFold：组只有 16 个时它的 shuffle 几乎不改变分折，换种子得到的是同一组折。）
     每个验证折至少要有 MIN_POS_VAL 个灾情样本，否则重抽。
     置换重要性比随机森林自带的不纯度重要性（MDI）可靠：MDI 偏向取值多的连续变量，
     而且只反映训练集上的拟合，不反映泛化。MDI 也一并输出，作对照。
  3. 筛选规则：
     a. 20 折平均置换重要性 > 0，且至少 15 折（75%）> 0（换一批市州仍然有用，而不是偶然）；
     b. 通过 a 的特征里，两两 Spearman |r| ≥ 0.9 的归为一组，只留重要性最高的一个
        （例如 rain_prev_1d 与 rain_prev_2d、各交互项与其降雨主项），减少冗余。
  4. 类别极不平衡（约 0.5%），随机森林用 class_weight="balanced_subsample"，
     评价指标用 PR-AUC（average precision），与基线一致。
"""
import json
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
OUTD = ROOT / "outputs" / "model"
SEED = 42
N_CV_REPEATS = 5
MIN_POS_VAL = 8
N_FOLDS = 4
N_REPEATS = 5
MIN_POS_SHARE = 0.75
CORR_CUT = 0.9

RF_PARAMS = dict(n_estimators=500, min_samples_leaf=5, max_features="sqrt",
                 class_weight="balanced_subsample", n_jobs=-1, random_state=SEED)

GROUP_LABEL = {"rain": "降雨", "static": "静态（地形/承灾体）", "interaction": "降雨×坡度交互",
               "susceptibility": "易发性指数", "rain_x_susc": "降雨×易发性交互", "exposure": "暴露", "rain_rel": "相对降雨"}
# 参考调色板第 1–5 槽；颜色跟着组走，不随排名变
GROUP_COLOR = {"rain": "#2a78d6", "static": "#eb6834", "interaction": "#1baf7a",
               "susceptibility": "#eb6834", "rain_x_susc": "#1baf7a", "exposure": "#eda100", "rain_rel": "#e87ba4"}



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("feature_set", nargs="?", default="v2_index", choices=["v1_raw", "v2_index", "v3_rel"])
    parser.add_argument("label", nargs="?", default="flood_damage", choices=["flood_damage", "flood"])
    args = parser.parse_args()
    tag = f"{args.feature_set}_{args.label}"
    df = pd.read_csv(P / "model_table.csv")
    sets = json.loads((P / "feature_sets.json").read_text(encoding="utf-8"))
    groups = {f: g for g, fs in sets[args.feature_set].items() for f in fs}
    print(f"特征集 {tag}")
    feats = list(groups)

    tr = df[df["split"] == "train"].reset_index(drop=True)
    X, y, grp = tr[feats], tr[args.label].to_numpy(), tr["city_code"].to_numpy()
    assert len(tr) == 18480 and tr.adcode.nunique() == 140 and not tr.duplicated(["adcode", "date"]).any()
    assert np.isfinite(X).all().all() and set(y) == {0, 1}
    assert y.sum() == {"flood_damage": 92, "flood": 95}[args.label]
    print(f"训练集 {len(tr)} 个县-日，灾情 {y.sum()}；候选特征 {len(feats)} 个")

    perm = pd.DataFrame(index=feats, dtype=float)
    scores = []
    splits = grouped_splits(y, grp)
    for k, (cs, i_fit, i_val) in enumerate(splits):
        rf = RandomForestClassifier(**RF_PARAMS).fit(X.iloc[i_fit], y[i_fit])
        p = rf.predict_proba(X.iloc[i_val])[:, 1]
        scores.append({"fold": k, "cv_repeat": cs, "n_val": len(i_val), "pos_val": int(y[i_val].sum()),
                       "pr_auc": average_precision_score(y[i_val], p),
                       "roc_auc": roc_auc_score(y[i_val], p),
                       "base_rate": y[i_val].mean()})
        r = permutation_importance(rf, X.iloc[i_val], y[i_val], scoring="average_precision",
                                   n_repeats=N_REPEATS, random_state=SEED, n_jobs=-1)
        perm[f"fold{k}"] = r.importances_mean
        print(f"  第 {k:2d} 折（第 {cs + 1} 次随机分折）：验证 {len(i_val)} 行，灾情 {int(y[i_val].sum())}，"
              f"PR-AUC {scores[-1]['pr_auc']:.3f}（随机猜测 {scores[-1]['base_rate']:.3f}），"
              f"ROC-AUC {scores[-1]['roc_auc']:.3f}")

    rf_all = RandomForestClassifier(**RF_PARAMS).fit(X, y)
    fold_cols = [c for c in perm.columns if c.startswith("fold")]
    imp = pd.DataFrame({
        "feature": feats,
        "group": [groups[f] for f in feats],
        "perm_mean": perm[fold_cols].mean(axis=1).values,
        "perm_std": perm[fold_cols].std(axis=1).values,
        "n_pos_folds": (perm[fold_cols] > 0).sum(axis=1).values,
        "mdi": rf_all.feature_importances_,
    }).join(perm[fold_cols].reset_index(drop=True))
    imp = imp.sort_values("perm_mean", ascending=False).reset_index(drop=True)
    imp["stable"] = (imp["perm_mean"] > 0) & (imp["n_pos_folds"] >= MIN_POS_SHARE * len(fold_cols))

    # 去冗余：按重要性从高到低，与已保留特征 |r| ≥ CORR_CUT 的不再保留
    corr = X.corr(method="spearman").abs()
    kept, dropped_by = [], {}
    for f in imp.loc[imp["stable"], "feature"]:
        hit = [k for k in kept if corr.loc[f, k] >= CORR_CUT]
        if hit:
            dropped_by[f] = hit[0]
        else:
            kept.append(f)
    imp["redundant_with"] = imp["feature"].map(dropped_by)
    imp["selected"] = imp["feature"].isin(kept)

    OUTD.mkdir(parents=True, exist_ok=True)
    imp.to_csv(OUTD / f"rf_importance_{tag}.csv", index=False, encoding="utf-8-sig", float_format="%.6g")
    pd.DataFrame(scores).to_csv(OUTD / f"rf_cv_scores_{tag}.csv", index=False, float_format="%.4f")
    (P / f"selected_features_{tag}.json").write_text(json.dumps({
        "selected": kept,
        "rule": f"训练集内按市州分组 {N_FOLDS} 折 × {N_CV_REPEATS} 种随机分折的置换重要性(PR-AUC)，"
                f"均值 > 0 且 ≥{MIN_POS_SHARE:.0%} 折为正；"
                f"Spearman |r|≥{CORR_CUT} 的只留最重要的一个",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    plot(imp, tag)

    print("\n置换重要性前 15：")
    print(imp.head(15)[["feature", "group", "perm_mean", "perm_std", "n_pos_folds", "mdi",
                        "redundant_with", "selected"]].round(4).to_string(index=False))
    sc = pd.DataFrame(scores)
    print(f"\n{len(sc)} 折 PR-AUC 均值 {sc.pr_auc.mean():.3f}（随机猜测 {sc.base_rate.mean():.3f}），"
          f"ROC-AUC 均值 {sc.roc_auc.mean():.3f}")
    print(f"\n稳定为正 {int(imp['stable'].sum())} 个，去冗余后建议保留 {len(kept)} 个：")
    for f in kept:
        print("  ", f, f"（{GROUP_LABEL[groups[f]]}）")
    print(f"\n输出 outputs/model/rf_importance_{tag}.csv、fig_rf_importance_{tag}.png、"
          f"data/processed/selected_features_{tag}.json")


def grouped_splits(y, grp):
    """把市州随机打乱后均分成 N_FOLDS 组，重复 N_CV_REPEATS 次；返回 (重复编号, 训练索引, 验证索引)"""
    rng = np.random.default_rng(SEED)
    cities = np.unique(grp)
    out, rep = [], 0
    while rep < N_CV_REPEATS:
        parts = np.array_split(rng.permutation(cities), N_FOLDS)
        folds = [np.flatnonzero(np.isin(grp, part)) for part in parts]
        if min(y[f].sum() for f in folds) < MIN_POS_VAL:
            continue
        for f in folds:
            out.append((rep, np.setdiff1d(np.arange(len(y)), f), f))
        rep += 1
    return out


def plot(imp: pd.DataFrame, tag: str, top: int = 25):
    plt.rcParams["font.sans-serif"] = ["PingFang SC", "Heiti SC", "Arial Unicode MS"]
    plt.rcParams["axes.unicode_minus"] = False
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(8.5, 0.32 * len(d) + 1.6), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    colors = [GROUP_COLOR[g] for g in d["group"]]
    labels = [f"★ {f}" if sel else f for f, sel in zip(d["feature"], d["selected"])]
    ax.barh(labels, d["perm_mean"], color=colors, height=0.6,
            xerr=d["perm_std"], error_kw=dict(ecolor="#52514e", lw=1, capsize=0))
    ax.axvline(0, color="#52514e", lw=0.8)
    ax.grid(axis="x", color="#e4e3df", lw=0.6)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0, labelsize=9, colors="#0b0b0b")
    ax.tick_params(axis="x", labelsize=9, colors="#52514e")
    ax.set_xlabel("置换重要性：打乱该特征后验证集 PR-AUC 的下降（20 折均值 ± 标准差）", color="#52514e", fontsize=9)
    ax.set_title(f"随机森林置换重要性（{tag}；训练集，按市州分组，20 折），前 {len(d)} 个特征；★ = 建议保留",
                 loc="left", fontsize=11, color="#0b0b0b")
    present = [g for g in GROUP_LABEL if g in set(imp["group"])]
    handles = [plt.Rectangle((0, 0), 1, 1, color=GROUP_COLOR[g]) for g in present]
    ax.legend(handles, [GROUP_LABEL[g] for g in present], loc="lower right", frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(OUTD / f"fig_rf_importance_{tag}.png", dpi=180, facecolor=fig.get_facecolor())


if __name__ == "__main__":
    main()
