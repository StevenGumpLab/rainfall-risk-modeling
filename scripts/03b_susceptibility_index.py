"""03b 地形指标 → 分灾种易发性指数（县级，0–1）

输入  data/raw/gee/sichuan_county_static_indicators.csv（03 的 GEE 导出）
      data/processed/model_table.csv 仅在第 8 步用来检验指数，只用训练集县（可选；文件不存在则跳过）
输出  data/processed/susceptibility_index.csv
      outputs/model/susceptibility_report.md

流程：OECD/JRC《Handbook on Constructing Composite Indicators》（2008）的十步法，取与本作业相关的步骤：
  1. 理论框架：降雨致灾分两类机制。山洪/滑坡/泥石流靠坡陡、落差大（汇流快、坡体失稳）；
     内涝靠地势低平、离排水通道近、不透水面多（排水慢、易积水）。分别建指数，不混在一起。
  2. 指标选择：参照滑坡易发性综述（Reichenbach et al., 2018, Earth-Science Reviews）中最常用的地形因子
     （坡度、起伏度），以及本项目定下的内涝口径（低坡、低 HAND、建成区）。
       山洪地灾：share_slope_gt25（陡坡占比）、slope_p90_deg（坡度 90 分位）、relief_m（起伏度）
       内涝：    share_slope_lt2（低坡占比）、share_hand_lt5（HAND<5 m 占比）、share_built（建成区占比）
     share_slope_gt15 与 gt25 的 Spearman r = 0.99，属于重复，不放。
  3. 缺失值：183 县无缺失。
  4. 多元分析：组内相关、Cronbach's alpha、PCA，检查组内指标是否测的是同一件事。
  5. 标准化：在 183 县中取百分位秩（0–1），对偏态和极端值稳健，与项目定的“分位数标准化”一致。
  6. 加权与汇总：组内等权算术平均。这是启发式（不拟合灾情标签）的做法，与 NASA LHASA v1 的
     易发性图（Stanley & Kirschbaum, 2017）同类；好处是指数不会把灾情信息漏进后面的模型。
  7. 稳健性：换标准化方法（min-max、z 分数）、换权重（PCA 第一主成分载荷）、逐个去掉一个指标，
     看县排序变化（Spearman r 和排名最大变动）。
  8. 外部检验：只用训练集里的县，看“有无灾情事件”与指数的关系（指数本身不用标签，这一步只是检验）。
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
STATIC = ROOT / "data" / "raw" / "gee" / "sichuan_county_static_indicators.csv"
MODEL_TABLE = ROOT / "data" / "processed" / "model_table.csv"
OUT = ROOT / "data" / "processed" / "susceptibility_index.csv"
REPORT = ROOT / "outputs" / "model" / "susceptibility_report.md"

INDICES = {
    "susc_mtn": {"name": "山洪地灾易发性",
                 "cols": ["share_slope_gt25", "slope_p90_deg", "relief_m"]},
    "susc_flat": {"name": "内涝易发性",
                  "cols": ["share_slope_lt2", "share_hand_lt5", "share_built"]},
}


def md_table(df):
    """DataFrame → Markdown 表格（不依赖 tabulate）"""
    head = "| " + " | ".join([str(df.index.name or "")] + [str(c) for c in df.columns]) + " |"
    sep = "|" + "---|" * (len(df.columns) + 1)
    rows = ["| " + " | ".join([str(i)] + [str(v) for v in r]) + " |" for i, r in zip(df.index, df.to_numpy())]
    return "\n".join([head, sep] + rows)


def pct_rank(s):
    return s.rank(pct=True, method="average")


def minmax(s):
    return (s - s.min()) / (s.max() - s.min())


def zscore(s):
    return (s - s.mean()) / s.std()


def cronbach_alpha(df):
    k = df.shape[1]
    return k / (k - 1) * (1 - df.var(ddof=1).sum() / df.sum(axis=1).var(ddof=1))


def build(s, cols, norm=pct_rank, weights=None):
    z = s[cols].apply(norm)
    w = np.ones(len(cols)) / len(cols) if weights is None else np.asarray(weights) / np.sum(weights)
    return z.to_numpy() @ w


def main():
    s = pd.read_csv(STATIC).rename(columns={"county_code": "adcode", "county_name": "name"})
    assert len(s) == 183 and s[[c for v in INDICES.values() for c in v["cols"]]].notna().all().all()
    out = s[["adcode", "name"]].copy()
    lines = ["# 分灾种易发性指数：构建与检验（03b）", "",
             "流程参照 OECD/JRC《Handbook on Constructing Composite Indicators》（2008）。脚本：`scripts/03b_susceptibility_index.py`。", ""]

    # 第 4 步之前：全部地形指标的整体结构
    all_cols = ["share_slope_gt25", "share_slope_gt15", "slope_p90_deg", "relief_m", "share_slope_lt2",
                "share_slope_lt5", "share_hand_lt5", "share_hand_lt10", "share_built", "hand_mean_m"]
    z_all = s[all_cols].apply(pct_rank)
    pca_all = PCA().fit((z_all - z_all.mean()) / z_all.std())
    ev = pca_all.explained_variance_ratio_
    lines += ["## 整体结构（10 个地形指标，百分位秩后做 PCA）", "",
              f"第 1–3 主成分解释方差：{ev[0]:.1%}、{ev[1]:.1%}、{ev[2]:.1%}。",
              "县级尺度上地形基本只有一个维度：从“低平”到“陡峭”。两个易发性指数会高度负相关，见下文。", ""]

    for key, spec in INDICES.items():
        cols = spec["cols"]
        z = s[cols].apply(pct_rank)
        corr = s[cols].corr(method="spearman")
        alpha = cronbach_alpha(z)
        pca = PCA(n_components=1).fit((z - z.mean()) / z.std())
        load = np.abs(pca.components_[0])
        out[key] = build(s, cols)

        # 第 7 步：稳健性
        variants = {
            "min-max 标准化": build(s, cols, norm=minmax),
            "z 分数标准化": build(s, cols, norm=zscore),
            "PCA 载荷加权": build(s, cols, weights=load),
        }
        for c in cols:
            rest = [x for x in cols if x != c]
            variants[f"去掉 {c}"] = build(s, rest)
        base_rank = pd.Series(out[key]).rank(ascending=False)
        rob = []
        for vname, v in variants.items():
            r = pd.Series(v).rank(ascending=False)
            rob.append((vname, pd.Series(out[key]).corr(pd.Series(v), method="spearman"),
                        int((r - base_rank).abs().max()), int((r - base_rank).abs().median())))

        lines += [f"## {spec['name']}（`{key}`）", "",
                  f"指标：{'、'.join(f'`{c}`' for c in cols)}；百分位秩后等权平均，取值 0–1，越大越易发。", "",
                  "组内 Spearman 相关：", "", md_table(corr.round(2)), "",
                  f"Cronbach's alpha = {alpha:.3f}（> 0.7 通常认为组内一致）；"
                  f"第一主成分解释 {pca.explained_variance_ratio_[0]:.1%}，"
                  f"载荷绝对值 {", ".join(f"{c} {v:.2f}" for c, v in zip(cols, load))}。", "",
                  "稳健性（与基准版本比较县排序）：", "",
                  "| 方案 | Spearman r | 排名最大变动 | 排名变动中位数 |", "|---|---|---|---|"]
        lines += [f"| {a} | {b:.3f} | {c} | {d} |" for a, b, c, d in rob]
        lines += [""]

    r_between = out["susc_mtn"].corr(out["susc_flat"], method="spearman")
    lines += ["## 两个指数之间", "",
              f"Spearman r = {r_between:.3f}。两个指数几乎是同一根轴的两端，作为两个变量放进同一个模型会高度共线；"
              "它们的价值在于分灾种出图和解释，不在于给模型提供两份独立信息。", ""]

    # 第 8 步：外部检验（只看训练集县）
    if MODEL_TABLE.exists():
        mt = pd.read_csv(MODEL_TABLE, usecols=["adcode", "flood", "split"])
        tr = mt[mt["split"] == "train"].groupby("adcode")["flood"].sum().rename("n_events").reset_index()
        tr = tr.merge(out, on="adcode")
        tr["any_event"] = (tr["n_events"] > 0).astype(int)
        lines += ["## 外部检验（训练集 140 县，指数本身没有用到灾情标签）", "",
                  "| 指数 | 有无事件的 AUC | 与事件数的 Spearman r |", "|---|---|---|"]
        for key, spec in INDICES.items():
            lines.append(f"| {spec['name']} | {roc_auc_score(tr['any_event'], tr[key]):.3f} | "
                         f"{tr[key].corr(tr['n_events'], method='spearman'):.3f} |")
        tr["q"] = pd.qcut(tr["susc_mtn"], 4, labels=["Q1 最低", "Q2", "Q3", "Q4 最高"])
        g = tr.groupby("q", observed=True).agg(县数=("adcode", "size"), 有事件县=("any_event", "sum"),
                                               事件数=("n_events", "sum"))
        lines += ["", "按山洪地灾易发性四分位：", "", md_table(g), "",
                  "注意：事件表几乎都来自山区和丘陵县（平原县 24 个中只有 3 个有事件），所以内涝易发性的检验结果不能说明"
                  "内涝指数本身好坏，只能说明这份事件表以山洪地灾为主。", ""]

    for key in INDICES:
        out[f"{key}_class"] = pd.cut(out[key], [0, .2, .4, .6, .8, 1.0001], labels=[1, 2, 3, 4, 5],
                                     include_lowest=True).astype(int)
    out.to_csv(OUT, index=False, encoding="utf-8-sig", float_format="%.4f")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"\n输出 {OUT.relative_to(ROOT)}、{REPORT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
