"""逐小时复盘指定训练事件，输出 outputs/model/threshold_hourly_examples.csv。

输入为 train_analysis.csv 和 04 使用的 GSMaP 小时表。固定古蔺县 2026-08-02
作为原始灾情单据的说明案例，不按阈值或模型表现筛选记录。确认属于训练样本
后仅保留该县当日小时值；按北京时间自然日内三个完整小时求和，以窗口末端
计时，和冻结的训练表核对日峰。此表只登记实测雨量，不计算越线或提前量。
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    code, date = 510525, "2026-08-02"
    train = pd.read_csv(ROOT / "data/processed/train_analysis.csv")
    case = train.loc[train.adcode.eq(code) & train.date.eq(date)]
    assert len(case) == 1 and case.iloc[0]["name"] == "古蔺县"
    source = ROOT / "data/raw/gee/sichuan_county_gsmap_hourly_20251207_20261101updata.csv"
    hourly = pd.read_csv(source, usecols=["adcode", "time_utc", "precip_mm"])
    county = hourly.loc[hourly.adcode.eq(code)].copy()
    county["start"] = pd.to_datetime(county.time_utc, utc=True).dt.tz_convert("Asia/Shanghai")
    day = county.loc[county.start.dt.strftime("%Y-%m-%d").eq(date)].set_index("start").sort_index()
    expected = pd.date_range(date, periods=24, freq="h", tz="Asia/Shanghai")
    assert day.index.equals(expected) and day.precip_mm.ge(0).all()
    windows = day.precip_mm.rolling(3, min_periods=3).sum().iloc[2:]
    assert len(windows) == 22 and windows.notna().all()
    assert np.isclose(windows.max(), case.iloc[0].rain_max_3h, atol=0.0001, rtol=0)
    result = pd.DataFrame(dict(adcode=code, name="古蔺县", date=date,
                               window_start_bjt=windows.index - pd.Timedelta(hours=2),
                               window_end_bjt=windows.index + pd.Timedelta(hours=1),
                               rain_3h_mm=windows.values))
    result.to_csv(ROOT / "outputs/model/threshold_hourly_examples.csv", index=False,
                  float_format="%.6f")


if __name__ == "__main__":
    main()
