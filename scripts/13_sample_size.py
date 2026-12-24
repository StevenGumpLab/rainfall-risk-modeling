"""用训练县日及 flood 总数反解 Riley 二分类预测模型的参数上限。
输出 outputs/model/sample_size.md。全数据对照仅从 07 县日事件表汇总汛期正例数。
参数上限向下取整，最低所需样本量向上取整。县日聚类限制独立观测公式的解释。
"""
from math import ceil, expm1, floor, log, log1p
from pathlib import Path
import runpy

import pandas as pd

shared = runpy.run_path(str(Path(__file__).with_name("12_reporting_bias_diag.py")))


def params_per_observation(cs, shrinkage):
    assert 0 < cs < shrinkage < 1
    return (shrinkage - 1) * log1p(-cs/shrinkage)


def precision_n(prevalence):
    return ceil((1.96/0.05)**2 * prevalence*(1-prevalence))


def bounds(n, e):
    phi = e/n
    ll0 = e*log(phi)+(n-e)*log1p(-phi)
    max_cs = -expm1(2*ll0/n)
    lines = [f"n = {n:,}，E = {e}，φ = {phi:.7f}，lnL₀ = {ll0:.5f}，max R²_CS = {max_cs:.7f}。",
             "", "|预期 R²_N|R²_CS|S_VH|准则 i 的 P|准则 ii 的 P|准则 iii 所需 n|整数 P 上限|起约束准则|",
             "|---:|---:|---:|---:|---:|---:|---:|---|"]
    result = []
    for rn in [.10,.15,.25,.35]:
        cs = rn*max_cs
        s_vh = cs/(cs+.05*max_cs)
        p1 = n*params_per_observation(cs,.9)
        p2 = n*params_per_observation(cs,s_vh)
        limit = floor(min(p1,p2))
        active = "i" if p1 < p2 else "ii"
        assert n >= precision_n(phi)
        lines.append(f"|{rn:.2f}|{cs:.7f}|{s_vh:.6f}|{p1:.3f}|{p2:.3f}|{precision_n(phi)}|{limit}|{active}|")
        result.append(f"{limit}（{active}）")
    lines += ["","按 R²_N 从低到高，预测参数上限和起约束准则依次为 "+"、".join(result)+"。准则 iii 的样本量要求已达到。"]
    return lines


def main():
    train = shared["train_rows"]([])
    assert train.adcode.nunique() == 140
    # BMJ Example 1 uses the explicitly rounded Cox–Snell R² in its Stata command.
    n_example = ceil(30/params_per_observation(.05,.90))
    assert n_example == 5249 and floor(n_example*params_per_observation(.05,.90)) == 30
    assert precision_n(.5) == 385
    dates = pd.read_csv(shared["PROCESSED"] / "events_county_day.csv", usecols=["date"]).date
    season_events = dates.between("2026-05-01", "2026-09-09").sum()
    lines = ["# 二分类预测模型的样本量与候选参数上限", "",
             "φ = E/n，ℓ₀ = E ln φ + (n−E) ln(1−φ)，max R²_CS = 1−exp(2ℓ₀/n)，R²_CS = R²_N × max R²_CS。",
             "准则 i 使用 S = 0.90；准则 ii 使用 S = R²_CS/(R²_CS + 0.05 × max R²_CS)。"
             "两者均反解 P = n(S−1) ln(1−R²_CS/S)。准则 iii 按绝对误差 ±0.05 计算最低 n = ⌈(1.96/0.05)²φ(1−φ)⌉。",
             "", "## 训练县", "", *bounds(len(train), int(train.flood.sum())),
             "", "## 全数据汇总对照", "", "使用任务书给定的总县日数，E 取 07 事件表汛期县日汇总数。", "", *bounds(24156,season_events),
             "", "P 统计所有候选预测参数，截距另计。公式假设观测独立，县×日数据有聚类，实际上限更低。",
             "", "## 原文算例自测", "",
             f"Riley 等（BMJ 2020;368:m441），Example 1（第 4–5 页）在命令中取 P=30、R²_CS=0.05、"
             f"事件率 0.05，约束来自 S=0.9。原文最低 n=5,249，脚本向上取整得 {n_example:,}，代回整数 P=30。"
             "Step 1 的二分类例取 φ=0.5、绝对误差 0.05，原文与脚本均得 n=385。两项断言通过。",
             "", "[BMJ 原文](https://doi.org/10.1136/bmj.m441) · [曼彻斯特大学存档全文](https://pure.manchester.ac.uk/ws/portalfiles/portal/161373531/bmj.m441.full.pdf)"]
    (shared["MODEL"]/"sample_size.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
