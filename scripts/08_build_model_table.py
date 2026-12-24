"""08 合并降雨特征、静态指标和事件标签 → 建模表，并划分训练集 / 测试集

输入
  data/processed/rain_county_day.csv        （04）县 × 日 降雨特征
  data/processed/rain_baseline_county.csv   （05）本县历史湿日 P99
  data/processed/events_county_day.csv      （07）有灾情记录的县-日
  data/raw/gee/sichuan_county_static_indicators.csv  （03 的 GEE 导出）静态指标
  data/processed/susceptibility_index.csv   （03b）分灾种易发性指数
  data/processed/boundaries/sichuan_county_list.csv  县 → 市州，用于分组划分
输出
  data/processed/model_table.csv    汛期县-日建模表，含 split 列（train / test）
  data/processed/feature_sets.json  三套候选特征：
      v1_raw   降雨 + 21 个原始静态指标 + 基线式 18 个“降雨 × 坡度”交互项
      v2_index 降雨 + 2 个易发性指数 + 18 个“降雨 × 易发性”交互项 + 2 个暴露指标（03b 之后的主方案）

      v3_rel   在 v2_index 上增加相对本县历史湿日 P99 的雨量和超阈标记，以刻画当地罕见度

做法
  - 时间窗口与基线模型相同：每年 5 月 1 日至 9 月 9 日。
  - 标签 flood：事件表里出现的县-日 = 1，其余 = 0；主标签采用 flood；另附 flood_damage（只算有实际损失的灾情）。
  - 先固定原市州划分，再以 140 个训练县的静态指标构造经验分布，各县统一取
    （严格小于比例 + 小于等于比例）/2；参照范围外为 0 或 1。训练县与 03b
    在相同样本上的 rank(pct=True) 相差常数 0.5/140，不影响排序。组内等权
    沿用 03b 的指标定义。全县排名保留供制图，建模仅用训练参照及其交互。
  - 候选特征：
      rain        基线的 9 个降雨特征 + rain_prev_2d
      static      GEE 静态指标（地形、HAND、土地覆盖、人口、灯光）
      interaction 基线的 18 个交互项：9 个降雨特征 × 2 个地形指标。基线用 lowlt1deg_pct、p50_deg，
                  这里换成我们的 share_slope_lt2、slope_p50_deg（排序相关 0.99，见 worklog 2026-11-24）
  - 2026-11-24 起划分固定，原因：防止标签变更引起划分变化（防泄漏）。
    以原五个测试市州的行政区划代码赋值，重建已有表时逐行核对县、日期与划分。
    后续调参、特征筛选都只在训练集内做，测试集只在最后用一次。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data" / "processed"
RAIN = P / "rain_county_day.csv"
EVENTS = P / "events_county_day.csv"
STATIC = ROOT / "data" / "raw" / "gee" / "sichuan_county_static_indicators.csv"
SUSC = P / "susceptibility_index.csv"
COUNTIES = P / "boundaries" / "sichuan_county_list.csv"
OUT = P / "model_table.csv"
OUT_FEATS = P / "feature_sets.json"

SEASON = (501, 909)
REL_BASE = ["rain_sum_24h", "rain_prev_3d", "rain_prev_7d", "rain_prev_14d"]
REL_FEATS = [f"{r}_rel" for r in REL_BASE] + ["exceed_p99"]
TEST_CITIES = {510600, 510700, 510800, 512000, 513300}

RAIN_BASE = ["rain_sum_24h", "rain_max_1h", "rain_max_3h", "rain_max_6h", "wet_hours",
             "rain_prev_1d", "rain_prev_3d", "rain_prev_7d", "rain_prev_14d"]
RAIN_FEATS = RAIN_BASE + ["rain_prev_2d"]
TERR_FOR_INTER = ["share_slope_lt2", "slope_p50_deg"]
SUSC_FEATS = ["susc_mtn", "susc_flat"]
SUSC_COMPONENTS = {
    "susc_mtn_tr": ["share_slope_gt25", "slope_p90_deg", "relief_m"],
    "susc_flat_tr": ["share_slope_lt2", "share_hand_lt5", "share_built"],
}
EXPOSURE_FEATS = ["log_pop_density", "ntl_mean"]
STATIC_FEATS = [
    "elev_mean_m", "relief_m", "slope_mean_deg", "slope_p50_deg", "slope_p90_deg",
    "share_slope_lt2", "share_slope_lt5", "share_slope_gt15", "share_slope_gt25",
    "hand_mean_m", "share_hand_lt5", "share_hand_lt10",
    "share_built", "share_crop", "share_tree", "share_water",
    "log_area_km2", "log_pop_density", "share_pop_hand_lt5", "share_pop_slope_gt25", "ntl_mean",
]


def load_static() -> pd.DataFrame:
    s = pd.read_csv(STATIC).rename(columns={"county_code": "adcode", "county_name": "name_static"})
    s["log_area_km2"] = np.log(s["area_km2"])
    s["log_pop_density"] = np.log1p(s["pop_total"] / s["area_km2"])
    return s[["adcode"] + STATIC_FEATS]


def add_training_indices(static, train_codes):
    """每县只出现一次；县-日样本数不参与经验分布的权重。"""
    assert len(train_codes) == 140 and len(static) == 183 and static.adcode.is_unique
    train = static.adcode.isin(train_codes)
    assert train.sum() == 140
    for name, cols in SUSC_COMPONENTS.items():
        values = static[cols]
        assert np.isfinite(values).all().all()
        reference = values.loc[train]
        ranks = {}
        for col in cols:
            ordered = np.sort(reference[col])
            left = ordered.searchsorted(values[col], side="left")
            right = ordered.searchsorted(values[col], side="right")
            ranks[col] = (left + right) / (2 * len(ordered))
        static[name] = pd.DataFrame(ranks, index=static.index).mean(axis=1)
        # 平均秩等于严格小于的个数 + (并列个数 + 1)/2。
        expected = ((reference.rank(method="average") - 0.5) / len(reference)).mean(axis=1)
        np.testing.assert_array_equal(static.loc[train, name], expected)
        assert static[name].between(0, 1).all()
    return static


def main():
    rain = pd.read_csv(RAIN, parse_dates=["date"])
    ev = pd.read_csv(EVENTS, parse_dates=["date"])
    cty = pd.read_csv(COUNTIES)[["adcode", "city_code", "city_name"]]

    md = rain["date"].dt.month * 100 + rain["date"].dt.day
    df = rain[(md >= SEASON[0]) & (md <= SEASON[1]) & rain["all_features_complete"]].copy()
    df = df[["adcode", "name", "date"] + RAIN_FEATS]

    df = df.merge(ev[["adcode", "date", "is_damage"]], on=["adcode", "date"], how="left")
    df["flood"] = df["is_damage"].notna().astype(int)
    df["flood_damage"] = df["is_damage"].fillna(0).astype(int)
    df = df.drop(columns="is_damage")

    df = df.merge(cty, on="adcode", how="left", validate="many_to_one")
    df["split"] = np.where(df.city_code.isin(TEST_CITIES), "test", "train")
    test = df.loc[df.split.eq("test")]
    assert set(test.city_code) == TEST_CITIES and len(test) == 5676
    assert len(df) == 24156

    train_codes = df.loc[df.split.eq("train"), "adcode"].unique()
    static = add_training_indices(load_static(), train_codes)
    static = static.merge(pd.read_csv(SUSC)[["adcode"] + SUSC_FEATS], on="adcode", validate="one_to_one")
    for original in SUSC_FEATS:
        rho = static[original].corr(static[f"{original}_tr"], method="spearman")
        print(f"183 县 {original} 与训练参照指数 Spearman r = {rho:.8f}")
    df = df.merge(static, on="adcode", how="left", validate="many_to_one")
    baseline = pd.read_csv(P / "rain_baseline_county.csv", usecols=["adcode", "p99_wet"])
    df = df.merge(baseline, on="adcode", how="left", validate="many_to_one")
    assert df.p99_wet.gt(0).all()
    for r in REL_BASE:
        df[f"{r}_rel"] = df[r] / df.p99_wet
    df["exceed_p99"] = df.rain_sum_24h.ge(df.p99_wet).astype(int)
    assert np.isfinite(df[REL_FEATS]).all().all()
    inter, inter_susc = [], []
    for r in RAIN_BASE:
        for t in TERR_FOR_INTER:
            c = f"{r}_x_{t}"
            df[c] = df[r] * df[t]
            inter.append(c)
        for t in SUSC_FEATS + list(SUSC_COMPONENTS):
            c = f"{r}_x_{t}"
            df[c] = df[r] * df[t]
            if t in SUSC_COMPONENTS:
                inter_susc.append(c)

    # 核对
    n_ev_season = int(((ev["date"].dt.month * 100 + ev["date"].dt.day).between(*SEASON)).sum())
    assert df["flood"].sum() == n_ev_season, "汛期事件没有全部对上降雨表"
    assert df[RAIN_FEATS + STATIC_FEATS + SUSC_FEATS].notna().all().all()
    assert not df.duplicated(["adcode", "date"]).any()
    assert df.groupby("city_code")["split"].nunique().max() == 1

    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    if OUT.exists():
        keys = ["adcode", "date", "split"]
        old = pd.read_csv(OUT, usecols=keys + ["flood"])
        assert set(test.adcode) == set(old.loc[old.split.eq("test"), "adcode"])
        pd.testing.assert_frame_equal(old[keys], df[keys])
        print("旧表对照 adcode/date/split 逐行一致。")
        for label, mask in [("全部", df.index), ("训练", df.index[df.split.eq("train")])]:
            print(f"{label}汛期 flood：{old.loc[mask, 'flood'].sum()} → {df.loc[mask, 'flood'].sum()}")
    # 旧特征沿用原 6 位有效数字以保持 RF 对照口径，新指数保留可往返的精度。
    for col in SUSC_COMPONENTS:
        df[col] = df[col].map(repr)
    df.to_csv(OUT, index=False, encoding="utf-8-sig", float_format="%.6g")
    v2 = {"rain": RAIN_FEATS, "susceptibility": list(SUSC_COMPONENTS), "rain_x_susc": inter_susc,
          "exposure": EXPOSURE_FEATS}
    OUT_FEATS.write_text(json.dumps({
        "v1_raw": {"rain": RAIN_FEATS, "static": STATIC_FEATS, "interaction": inter},
        "v2_index": v2,
        "v3_rel": {**v2, "rain_rel": REL_FEATS},
        "baseline_27": RAIN_BASE + inter},
                                    ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"输出 {OUT.relative_to(ROOT)}：{df.shape}")
    print(f"  v1_raw   候选特征 {len(RAIN_FEATS)} + {len(STATIC_FEATS)} + {len(inter)}")
    print(f"  v2_index 候选特征 {len(RAIN_FEATS)} + {len(SUSC_FEATS)} + {len(inter_susc)} + {len(EXPOSURE_FEATS)}")
    print(f"汛期事件 {n_ev_season} 个县-日（其中险情 {n_ev_season - df['flood_damage'].sum()}），全部对上")
    print(f"测试正例总数：flood {test.flood.sum()}，flood_damage {test.flood_damage.sum()}")


if __name__ == "__main__":
    main()
