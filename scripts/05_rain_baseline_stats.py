"""05 用 GSMAP_daily_baseline_20160101_20260101.csv 生成 rain_baseline_county.csv。

2016–2025 年按北京时间自然日统计。缺记录、缺测值或非 24 步日均无有效日量，
避免把观测缺口计成无雨。只用全年逐日有效的县年计算年总量、最大值和
中国气象局暴雨日数（≥50 mm），再跨有效年汇总。ETCCDI 湿日阈值为 1 mm，
P95/P99 用全期所有有效湿日（线性分位数），避免干日或年际湿日数差异干扰。
历史数据只有日量，无法对 1/3/6 小时雨强做相对化。
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/raw/gee/GSMAP_daily_baseline_20160101_20260101.csv"
OUT = ROOT / "data/processed/rain_baseline_county.csv"


def main():
    d = pd.read_csv(SOURCE, parse_dates=["date_bjt"]).rename(
        columns={"county_code": "adcode", "county_name": "name"})
    assert d.adcode.dtype.kind in "iu" and d.adcode.nunique() == 183
    assert d.name.notna().all() and d.groupby("adcode").name.nunique().eq(1).all()
    assert d.date_bjt.between("2016-01-01", "2025-12-31").all()
    assert not d.duplicated(["adcode", "date_bjt"]).any()
    d["rain"] = d.precip_mm.where(d.n_steps.eq(24))
    valid = d.rain.dropna()
    assert np.isfinite(valid).all() and valid.ge(0).all()
    d["storm"] = d.rain.ge(50)
    annual = d.groupby(["adcode", d.date_bjt.dt.year]).agg(
        total=("rain", "sum"), rx=("rain", "max"), storms=("storm", "sum"), days=("rain", "count"))
    years = annual.index.get_level_values("date_bjt")
    expected = 365 + (years % 4 == 0)  # 2016–2025 范围内的闰年
    complete = annual.loc[annual.days.eq(expected)]
    stats = complete.groupby("adcode").agg(
        prcp_annual_mean=("total", "mean"), rx1day_mean=("rx", "mean"),
        rx1day_max=("rx", "max"), r50_days_mean=("storms", "mean"), n_years=("days", "count"))
    wet = d.loc[d.rain.ge(1)].groupby("adcode").rain
    result = d.groupby("adcode").name.first().to_frame().join(stats)
    result["p95_wet"] = wet.quantile(.95)
    result["p99_wet"] = wet.quantile(.99)
    result["n_wet_days"] = wet.count()
    assert len(result) == 183 and result.index.is_unique and result.notna().all().all()
    assert result.n_years.between(1, 10).all() and result.n_wet_days.gt(0).all()
    assert result.p99_wet.ge(result.p95_wet).all() and result.rx1day_max.ge(result.rx1day_mean).all()
    result.to_csv(OUT, encoding="utf-8-sig")
    ordered = result.sort_values("prcp_annual_mean")[["name", "prcp_annual_mean"]]
    print(pd.concat([ordered.head(3), ordered.tail(3)]).to_string())
    print(f"{len(result)} 县，有效年数 {result.n_years.min()}–{result.n_years.max()}")


if __name__ == "__main__":
    main()
