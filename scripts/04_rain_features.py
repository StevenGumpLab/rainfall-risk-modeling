"""04 逐小时降雨 → 县 × 日 降雨特征（北京时间自然日）

输入（data/raw/gee/）
  sichuan_county_gsmap_hourly_20251207_20261101updata.csv  逐小时面平均降雨（GSMaP v8，雨量站校正）
  GSMAP_daily_baseline_20160101_20260101.csv               逐日历史基准，只用来给 12 月初补“此前 N 天”
输出
  data/processed/rain_county_day.csv

口径（与课堂笔记本 gulin_rainfall_features_detailed.ipynb 一致）
  - time_utc 是小时区间起点：t 表示 [t, t+1h) 的降水（GEE 的 system:time_start，
    与 JAXA 文件名时刻一致）；北京时间 = UTC + 8h，按北京时间自然日汇总。
  - 当天不足 24 个有效小时 → 当天所有特征记为缺失，不填 0。
  - 最大 1/3/6 小时雨量：只在当天 24 小时内滑动，不跨日。
  - 降雨小时数：当小时雨量 ≥ 0.1 mm。
  - 此前 1/3/7/14 天：先 shift(1) 再滚动求和，不含当天；窗口内有缺失日则为缺失。
  - 另保留 rain_prev_2d（day2 版清洗里有）。
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "gee"
OUT = ROOT / "data" / "processed" / "rain_county_day.csv"

HOURLY = RAW / "sichuan_county_gsmap_hourly_20251207_20261101updata.csv"
DAILY_HIST = RAW / "GSMAP_daily_baseline_20160101_20260101.csv"

WET_THRESHOLD = 0.1
PREV_DAYS = [1, 2, 3, 7, 14]


def load_hourly() -> pd.DataFrame:
    h = pd.read_csv(HOURLY, dtype={"adcode": int})
    h["t_bjt"] = pd.to_datetime(h["time_utc"]) + pd.Timedelta(hours=8)
    h["date"] = h["t_bjt"].dt.normalize()
    assert not h.duplicated(["adcode", "t_bjt"]).any()
    return h.sort_values(["adcode", "t_bjt"])


def max_window(day: pd.Series, w: int) -> float:
    """当天内连续 w 小时的最大累计；需要当天 24 小时都有效"""
    return day.rolling(w, min_periods=w).sum().max()


def daily_from_hourly(h: pd.DataFrame) -> pd.DataFrame:
    g = h.groupby(["adcode", "date"])["precip_mm"]
    d = pd.DataFrame({
        "valid_hours": g.count(),                        # count 不计缺失小时
        "rain_sum_24h": g.sum(min_count=1),
        "rain_max_1h": g.max(),
        "rain_max_3h": g.apply(max_window, w=3),
        "rain_max_6h": g.apply(max_window, w=6),
        "wet_hours": h.assign(wet=h["precip_mm"].ge(WET_THRESHOLD))
                      .groupby(["adcode", "date"])["wet"].sum().astype(float),
    })
    d["day_complete"] = d["valid_hours"].eq(24)
    same_day = ["rain_sum_24h", "rain_max_1h", "rain_max_3h", "rain_max_6h", "wet_hours"]
    d.loc[~d["day_complete"], same_day] = np.nan
    return d.reset_index()


def load_hist_daily() -> pd.DataFrame:
    b = pd.read_csv(DAILY_HIST).rename(columns={"county_code": "adcode", "county_name": "name",
                                                 "date_bjt": "date", "precip_mm": "rain_sum_24h"})
    b["date"] = pd.to_datetime(b["date"])
    b.loc[b["n_steps"] != 24, "rain_sum_24h"] = np.nan
    return b[["adcode", "date", "rain_sum_24h"]]


def main():
    h = load_hourly()
    names = h.drop_duplicates("adcode").set_index("adcode")["name"]
    d = daily_from_hourly(h)
    first_full = d.loc[d["day_complete"], "date"].min()   # 2025-12-08（12-07 只有 16 小时）
    last_full = d.loc[d["day_complete"], "date"].max()
    d = d[(d["date"] >= first_full) & (d["date"] <= last_full)]

    # 用历史日雨量补出 first_full 之前的 14 天，用于“此前 N 天”
    hist = load_hist_daily()
    hist = hist[(hist["date"] < first_full) & (hist["date"] >= first_full - pd.Timedelta(days=max(PREV_DAYS)))]
    series = (pd.concat([hist, d[["adcode", "date", "rain_sum_24h"]]])
                .sort_values(["adcode", "date"]).set_index(["adcode", "date"])["rain_sum_24h"])
    # 确保每县日期连续，避免 shift 跨过断档
    full_idx = pd.MultiIndex.from_product(
        [series.index.levels[0], pd.date_range(series.index.get_level_values(1).min(), last_full)],
        names=["adcode", "date"])
    series = series.reindex(full_idx)
    prev = series.groupby(level="adcode").shift(1)
    for n in PREV_DAYS:
        d = d.merge(prev.groupby(level="adcode").rolling(n, min_periods=n).sum()
                        .droplevel(0).rename(f"rain_prev_{n}d").reset_index(),
                    on=["adcode", "date"], how="left")

    d.insert(1, "name", d["adcode"].map(names))
    feats = ["rain_sum_24h", "rain_max_1h", "rain_max_3h", "rain_max_6h", "wet_hours"] + \
            [f"rain_prev_{n}d" for n in PREV_DAYS]
    d["all_features_complete"] = d[feats].notna().all(axis=1)

    # 核对
    assert not d.duplicated(["adcode", "date"]).any()
    assert d["adcode"].nunique() == 183
    assert (d[feats].fillna(0) >= 0).all().all()
    assert (d["rain_max_1h"] <= d["rain_max_3h"] + 1e-9).all() and (d["rain_max_3h"] <= d["rain_max_6h"] + 1e-9).all()
    assert (d["rain_max_6h"] <= d["rain_sum_24h"] + 1e-9).all()
    one = d[d["adcode"] == 510104].set_index("date")
    day = pd.Timestamp("2026-07-15")
    manual = one.loc[day - pd.Timedelta(days=3):day - pd.Timedelta(days=1), "rain_sum_24h"].sum()
    assert abs(manual - one.loc[day, "rain_prev_3d"]) < 1e-6

    d["date"] = d["date"].dt.strftime("%Y-%m-%d")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(OUT, index=False, encoding="utf-8-sig", float_format="%.4f")
    print(f"输出 {OUT.relative_to(ROOT)}：{d.shape}，{d['date'].min()} 至 {d['date'].max()}")
    print("9+1 项特征全部完整的县-日：", int(d["all_features_complete"].sum()), "/", len(d))


if __name__ == "__main__":
    main()
