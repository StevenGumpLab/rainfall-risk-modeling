"""11 四川县级山洪地灾、内涝相对风险指数（IPCC 三分量，OECD/JRC 合成流程）。

输入 04 日降雨、05 历史基准、03b 易发性、03 静态与 03d 暴露县表。07 事件
最后才读取，仅作宽/严外部检验。输出 risk_index_county.csv 与 risk_report.md。
汛期 2026-05-01 至 09-09。H、E 的各指标取 183 县平均并列百分位后等权；
S 直接采用 03b 等权指数。主方案取 H×S×E 的百分位为 R，原始乘积分 Jenks
和分位数五级，避免对近乎均匀的秩做自然断点。单项对照各自重算断点。
蒙特卡洛 1000 次，种子 42；H/S/E 组内及三分量间权重均取 Dirichlet(1,…,1)，
包括按 03b 原始三个指标重算 S。加权几何平均与算术平均各 50%，排名 1 为最高，
汇总 P5/P50/P95。易发性地图沿用 03b 既定五级。事件结果不参与任何设计决定。
"""
import runpy
from pathlib import Path

import mapclassify
import numpy as np
import pandas as pd
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[1]
P, RAW = ROOT / "data/processed", ROOT / "data/raw/gee"
PREV = runpy.run_path(str(Path(__file__).with_name("03b_susceptibility_index.py")))
NAMES = {"mtn": "山洪地灾", "flat": "内涝"}
rank = PREV["pct_rank"]
table = PREV["md_table"]


def county(path):
    d = pd.read_csv(path).rename(columns={"county_code": "adcode", "county_name": "name"})
    assert len(d) == 183 and d.adcode.is_unique and d.adcode.dtype.kind in "iu"
    return d.set_index("adcode").sort_index()


def inputs():
    susc = county(P / "susceptibility_index.csv")
    base = county(P / "rain_baseline_county.csv")
    pop = county(RAW / "sichuan_county_worldpop2025_buffer.csv")
    static = county(RAW / "sichuan_county_static_indicators.csv")
    for d in (base, pop, static):
        assert susc.name.equals(d.name)
    rain = pd.read_csv(P / "rain_county_day.csv", parse_dates=["date"])
    rain = rain.loc[rain.date.between("2026-05-01", "2026-09-09")].copy()
    columns = ["rain_max_3h", "rain_max_6h", "rain_sum_24h"]
    assert not rain.duplicated(["adcode", "date"]).any() and rain.groupby("adcode").size().eq(132).all()
    assert rain[columns].notna().all().all() and rain.valid_hours.eq(24).all()
    rain["p99"] = rain.adcode.map(base.p99_wet)
    assert rain.p99.notna().all()
    rain["exceed_days"] = rain.rain_sum_24h.ge(rain.p99)
    grouped = rain.groupby("adcode")
    peaks = grouped[columns].max().join(grouped.exceed_days.sum())
    assert peaks.index.equals(susc.index)
    d = susc.join([peaks, base[["rx1day_mean", "r50_days_mean"]], pop.filter(regex="^pop2025_(steepbuf|hand_lt5)"),
                   static[["ntl_sum", "pop_slope_gt25", "pop_hand_lt5"] +
                          sum((spec["cols"] for spec in PREV["INDICES"].values()), [])]])
    assert d.notna().all().all()
    return d


def classes(score, quantiles=False):
    method = mapclassify.Quantiles if quantiles else mapclassify.FisherJenks
    fit = method(score.to_numpy(), k=5)
    assert len(fit.bins) == 5 and np.all(fit.counts > 0)
    return fit.yb + 1, fit.bins


def simulate(groups, rng, geometric):
    # 同一次抽样对全省各县使用相同权重，以便比较县排序。
    parts = []
    for group in groups:
        weights = rng.dirichlet(np.ones(group.shape[1]), size=len(geometric))
        parts.append(group.to_numpy() @ weights.T)
    values = np.stack(parts, axis=-1)
    weights = rng.dirichlet(np.ones(3), size=len(geometric))
    scores = (values * weights).sum(axis=2)
    scores[:, geometric] = np.exp((np.log(values[:, geometric]) * weights[geometric]).sum(axis=2))
    ranks = rankdata(-scores, axis=0, method="average")
    return np.percentile(ranks, [5, 50, 95], axis=1)


def compute(d):
    out = d[["name", "susc_mtn_class", "susc_flat_class"]].copy()
    sens, breaks, mc = [], [], []
    rng = np.random.default_rng(42)
    geometric = rng.permutation(np.arange(1000)) < 500
    for key, name in NAMES.items():
        mountain = key == "mtn"
        hcols = ["rain_max_3h", "rain_max_6h"] if mountain else ["rain_sum_24h", "exceed_days"]
        pcol = "pop2025_steepbuf500" if mountain else "pop2025_hand_lt5"
        hgroup = d[hcols].apply(rank)
        egroup = d[[pcol, "ntl_sum"]].apply(rank)
        scol = "susc_" + key
        sgroup = d[PREV["INDICES"][scol]["cols"]].apply(rank)
        H, S, E = hgroup.mean(axis=1), d[scol], egroup.mean(axis=1)
        np.testing.assert_allclose(sgroup.mean(axis=1), S, atol=.000051, rtol=0)
        raw = H * S * E
        grades, bins = classes(raw)
        quant, qbins = classes(raw, True)
        for col, values in zip(("H", "S", "E", "raw", "R", "jenks", "quantile"),
                               (H, S, E, raw, rank(raw), grades, quant)):
            out[f"{col}_{key}"] = values
        for typ, cuts, assigned in [("Jenks", bins, grades), ("分位数", qbins, quant)]:
            counts = np.bincount(assigned, minlength=6)[1:]
            breaks.append([name, typ, *[f"{v:.6f}（{n}）" for v, n in zip(cuts, counts)]])
            print(name, typ, counts.tolist())
        hist = ["rx1day_mean"] if mountain else ["rx1day_mean", "r50_days_mean"]
        variants = {"气候态致灾": d[hist].apply(rank).mean(axis=1) * S * E,
                    "三分量等权算术平均": (H + S + E) / 3}
        modes = {"2020 版人口": "pop_slope_gt25" if mountain else "pop_hand_lt5"}
        if mountain:
            modes.update({"300 m 缓冲": "pop2025_steepbuf300", "1000 m 缓冲": "pop2025_steepbuf1000"})
        for mode, popcol in modes.items():
            variants[mode] = H * S * (rank(d[popcol]) + egroup.ntl_sum) / 2
        for mode, values in variants.items():
            rho = raw.corr(values, method="spearman")
            sens.append([name, mode, f"{rho:.5f}", int((classes(values)[0] != grades).sum())])
            if mode == "三分量等权算术平均":
                print(name, "乘法与相加 Spearman r", f"{rho:.5f}")
        sens.append([name, "分位数替换 Jenks（连续分数相同）", "1.00000", int((grades != quant).sum())])
        lo, med, hi = simulate([hgroup, sgroup, egroup], rng, geometric)
        assert np.all((1 <= lo) & (lo <= med) & (med <= hi) & (hi <= 183))
        for col, v in zip(["rank_p05", "rank_p50", "rank_p95"], [lo, med, hi]):
            out[f"{col}_{key}"] = v
        mc.append([name, 1000, np.median(hi-lo), np.min(hi-lo), round(np.max(hi-lo), 2)])
    assert len(out) == 183 and out.notna().all().all()
    assert out[["R_mtn", "R_flat"]].apply(lambda s: s.between(0, 1).all()).all()
    return out, sens, breaks, mc


def external(out):
    events = pd.read_csv(P / "events_county_day.csv")
    assert len(events) == 138 and not events.duplicated(["adcode", "date"]).any()
    assert events.adcode.isin(out.index).all() and events.is_damage.isin([0, 1]).all()
    rows = []
    for label, ev in [("宽口径", events), ("严格口径", events.loc[events.is_damage.eq(1)])]:
        counts = ev.groupby("adcode").size().reindex(out.index, fill_value=0)
        for key, name in NAMES.items():
            high = out[f"jenks_{key}"].eq(5)
            hit = counts[high].sum()
            rows.append([name, label, len(ev), f"{counts.corr(out[f'R_{key}'], method='spearman'):.5f}",
                         int(high.sum()), hit, f"{hit/len(ev):.1%}"])
    return rows


def main():
    out, sens, breaks, mc = compute(inputs())
    out.to_csv(P / "risk_index_county.csv", encoding="utf-8-sig")
    rows = external(out)
    def tab(data, names):
        return table(pd.DataFrame(data, columns=names).set_index(names[0]))
    stats = out.filter(regex="^(H|S|E|raw|R)_").describe().T[["min", "mean", "50%", "max"]].round(5)
    sections = [
        "# 四川 183 县分灾种风险指数", "## 方法",
        "2026 年 5 月 1 日至 9 月 9 日共 132 天。山洪地灾 H 取县内汛期最大 3、6 小时雨量，内涝 H 取最大日雨量和日雨量达到本县 2016–2025 年湿日 P99 的天数，各指标在 183 县内取平均并列百分位秩后等权平均。",
        "S 直接使用 03b 两个易发性指数，易发性图沿用其五级。E 的两项为 WorldPop R2025A 2025 年暴露人口与 2025 年 VIIRS 夜间灯光总量，分别取县百分位后等权。山洪地灾人口用陡坡 500 m 缓冲区，内涝用 HAND <5 m 区域。log1p 单调，灯光的百分位秩与取对数后相同。统一比例放大人口不影响县排序，但县际估计偏差仍可能改变排序。",
        "采用 IPCC 风险框架的简化乘积 H×S×E。R 为乘积的县百分位，每种灾害单独计算；用于县际相对比较。主分级对原始乘积取五级 Fisher–Jenks 自然断点，另给分位数五级。每种单项替代方案用自身分数重算 Jenks。",
        "依 OECD/JRC《Handbook on Constructing Composite Indicators》(2008) 扰动权重。种子 42，共 1000 次；H、S、E 各组内部和三分量间均抽 Dirichlet(1,…,1)。S 用 03 的三个原始指标分别排名后重算，山洪地灾取陡坡占比、坡度 P90 和起伏度，内涝取低坡、低 HAND、建成区占比。加权几何平均和加权算术平均各 500 次。排名第 1 为最高，县表列排名中位数及 P5–P95；区间描述方案变动下的排序范围。",
        "## 分量与指数统计", table(stats), "## 分级上界与县数", "括号内为各级县数。",
        tab(breaks, ["灾种","分级","低","较低","中","较高","高"]), "## 单项敏感性",
        "Spearman 比较连续分数的县排序，换级数比较替代方案与主方案的县级别。历史致灾用 2016–2025 年的平均年最大日雨量替代历史小时极值；内涝另用年均暴雨日数。2020 年山洪地灾对照采用坡面人口，年份、产品与暴露范围均有变化。",
        tab(sens, ["灾种","替代方案","Spearman r","换级县数"]), "## 蒙特卡洛排名区间宽度（名）",
        tab(mc, ["灾种","次数","县中位宽度","最小宽度","最大宽度"]), "## 事后外部检验",
        "指数和分级先确定，再读取 07 的全部事件县日（含汛期外记录），以 183 县为单位统计。未记录事件的县计 0。两灾种均对同一事件表检验；事件偏山区，几乎无明确内涝样本，内涝相关与覆盖率不能单独验证内涝事件风险。",
        tab(rows, ["灾种","标签","事件县日","Spearman r","最高级县数","覆盖县日","覆盖率"])]
    (ROOT / "outputs/model/risk_report.md").write_text("\n\n".join(sections)+"\n", encoding="utf-8")
    print(sections[-1])


if __name__ == "__main__":
    main()
