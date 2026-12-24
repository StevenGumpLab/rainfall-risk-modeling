"""读取 model_table 的训练县日，输出 rain_window_describe 报告及四窗经验累积分布图。
复用 12 的分行读取及样本断言，避免读取测试标签。按县日等权统计原始毫米分位数，
图用 log1p 显示零值及右偏长尾；仅 24 小时总量与历史湿日的日总量 P99 同口径。
按变更 1 从 04 的训练县全年雨量复核日期偏移，避免汛期边缘截断；按变更 2 描述 C1。
"""
from pathlib import Path
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

shared = runpy.run_path(str(Path(__file__).with_name("12_reporting_bias_diag.py")))
MODEL = shared["MODEL"]
WINDOWS = ["rain_sum_24h", "rain_max_3h", "rain_prev_7d", "rain_prev_14d"]


def alignment(data):
    rain = pd.read_csv(shared["PROCESSED"] / "rain_county_day.csv",
                       usecols=["adcode", "date", "rain_sum_24h"], parse_dates=["date"])
    rain = rain.loc[rain.adcode.isin(data.adcode.unique())].set_index(["adcode", "date"], verify_integrity=True)
    events = data.loc[data.flood.eq(1), ["adcode", "date"]].copy()
    dates = pd.to_datetime(events.date).to_numpy(dtype="datetime64[ns]")
    samples = {}
    for offset in range(-3, 4):
        keys = pd.MultiIndex.from_arrays([events.adcode, dates + np.timedelta64(offset, "D")])
        samples[offset] = rain.rain_sum_24h.reindex(keys).to_numpy()
    windows = pd.DataFrame(samples)
    np.testing.assert_allclose(windows[0], data.loc[data.flood.eq(1), "rain_sum_24h"], rtol=1e-5)
    peaks = windows.eq(windows.max(axis=1), axis=0)
    unique = peaks.sum(axis=1).eq(1)
    counts = peaks.loc[unique].sum()
    tied = (~unique).sum()
    assert counts.sum() + tied == len(events)
    lines = ["", "## 日期对齐检查", "",
             "以调整后的训练县出险日为 0，负值表示提前，正值表示滞后。各偏移使用同县全年雨量，缺失逐偏移剔除。最后一列只计唯一峰值。",
             "", "|偏移（天）|有效县日|中位数（mm）|均值（mm）|唯一峰值数|", "|---:|---:|---:|---:|---:|"]
    for offset, values in windows.items():
        lines.append(f"|{offset:+d}|{values.count()}|{values.median():.4f}|{values.mean():.4f}|{counts[offset]}|")
    lines.append(f"\n并列峰值 {tied} 个。")
    for label, values in [("中位数", windows.median()), ("均值", windows.mean()), ("唯一峰值数", counts)]:
        offsets = "、".join(f"{v:+d}" for v in values.index[values.eq(values.max())])
        lines.append(f"{label}最大值位于偏移 {offsets} 天。")
    return lines


def c1_description(data):
    by_county = data.groupby("adcode")
    assert by_county.susc_mtn_tr.nunique().eq(1).all() and by_county.size().eq(132).all()
    p90 = by_county.rain_sum_24h.transform("quantile", q=.90)
    q75 = by_county.susc_mtn_tr.first().quantile(.75)
    trigger = data.rain_sum_24h.ge(p90) & data.susc_mtn_tr.ge(q75)
    return ["", "## C1 触发情况", "",
            f"采用线性插值计算各县 132 天日雨量 P90，以及 140 县各取一次的山区易发性上四分位数（{q75:.6f}）。"
            f"两项都达到阈值的有 {trigger.sum()}/{len(data)} 个训练县日，其中 {data.loc[trigger, 'flood'].sum()} 个出险。"]


def main():
    data = shared["train_rows"]([*WINDOWS, "p99_wet", "susc_mtn_tr"])
    assert data.adcode.nunique() == 140 and data[WINDOWS].ge(0).all().all()
    assert data.p99_wet.gt(0).all() and data.groupby("adcode").p99_wet.nunique().eq(1).all()
    event = data.flood.eq(1)
    exceed = (data.loc[event,"rain_sum_24h"] > data.loc[event,"p99_wet"]).sum()
    lines = ["# 训练县降雨窗口分布", "", "宽口径 flood，140 县，分位数按县日等权、线性插值，单位 mm。",
             "", "|窗口|flood|县日数|P10|P25|P50|P75|P90|","|---|---:|---:|---:|---:|---:|---:|---:|"]
    fig, axes = plt.subplots(2,2,figsize=(9,6.5),sharey=True,layout="constrained")
    for var, ax in zip(WINDOWS, axes.flat):
        for label, color, style in [(0,"#35618a","-"),(1,"#ad421c","--")]:
            vals = data.loc[data.flood.eq(label),var]
            quantiles = vals.quantile([.10,.25,.50,.75,.90])
            lines.append(f"|{var}|{label}|{len(vals)}|"+"|".join(f"{q:.3f}" for q in quantiles)+"|")
            x, counts = np.unique(vals, return_counts=True)
            ax.step(np.log1p(np.r_[0,x]), np.r_[0,np.cumsum(counts)/len(vals)], where="post",
                    color=color,ls=style,label=f"flood={label} (n={len(vals):,})")
        ticks = [v for v in [0,1,5,10,25,50,100,250,500,1000] if v <= data[var].max()]
        ax.set_xticks(np.log1p(ticks),labels=ticks)
        ax.set_title(var)
        ax.set_xlabel("Rainfall (mm, log1p scale)")
        ax.grid(axis="y",alpha=.25)
    for ax in axes[:,0]:
        ax.set_ylabel("Cumulative fraction")
    axes.flat[0].legend(fontsize=8)
    fig.savefig(MODEL/"fig_rain_window_describe.png",dpi=180)
    plt.close(fig)
    lines += ["", f"{event.sum()} 个出险县日中，24 小时总雨量严格超过本县历史湿日 P99 的有 {exceed} 个（{exceed/event.sum():.2%}）。"
              "其余窗口的时长与日 P99 不同，仅报告毫米分布。四个窗口均保留至阶段 2。",
              "", "![四个降雨窗口的经验累积分布](fig_rain_window_describe.png)"]
    lines += alignment(data) + c1_description(data)
    (MODEL/"rain_window_describe.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
