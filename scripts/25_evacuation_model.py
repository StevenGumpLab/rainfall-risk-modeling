"""用 07 的县码与北京时间日期规则对齐原始转移记录、汛期县日雨量和 WorldPop。
部分记录缺失只加总已知人数，全缺失县日不参与拟合。25 保存县日审计表、
两份全数据负二项后验（附标准化参数）、留一预测和诊断，26 据此进行情景推算。
各留出市州独立检验，变换的均值与标准差只取拟合部分，以避免验证信息泄漏。
"""
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
import pymc as pm

S = Path(__file__).resolve().parent
ROOT = S.parent
OUT = ROOT / "outputs/model"
KEY = ["adcode", "date"]
EXPOSURES = {"steep": "pop2025_steepbuf500", "total": "pop2025_total"}
bayes = runpy.run_path(str(S / "18_bayes_cv.py"))
METHOD = """# 四川省汛期转移与安置人数情景推算

## 方法

按 07 的县码清洗与北京时间 18 时起归次日规则，取 2026 年 5 月 1 日至 9 月 9 日且在建模表内的有效县记录。县日内只加总有记录的转移人数，记录缺值条数；全缺失县日排除。两种暴露分别用 log1p(陡坡 500 m 缓冲区人口)、log(全县人口)，雨量用 log1p(当天最大 3 小时雨量)。人口直接采用 WorldPop 原值。

负二项均值采用对数链接。截距先验 N(log(400), 2²)，两个标准化系数先验 N(0, 1)，离散参数 α 取 HalfNormal(5)。按市州留一，在各训练折内标准化，预测留出县日人数。四链各预热 1000 次、抽取 1000 次，种子 42；沿用变更 4 的诊断与重试规则。基线取该训练折人数的中位数与 P5/P95。在相同留出县日上合并计算 log10(1+人数) 的平均绝对误差与 90% 预测区间覆盖率。倍增效应报告条件均值的倍数；雨量及主模型人口倍增在样本中位数处计算，因为 log1p 变换的效应取决于基准值。

情景使用 C2 的逐市州留出边际概率，达到指定 C/L 即触发。假设预防性转移规模与已报道事件中的转移规模相当，触发后全部转移。每个全数据后验抽样内，各触发县日共用该组模型参数，独立抽取负二项人数后加总。安置率使用双方人数有记录的 45 条有效汛期记录，有放回按记录抽样 1000 次，每次取安置总和/转移总和；保留安置超过转移的 6 条，并列出明细。另列各记录比例的中位数作敏感性描述。固定种子 42，随机配对比例与转移总量抽样。各区间为 P5–P95。

两种暴露模型均列包含和剔除零陡坡暴露县日的结果。13 个零暴露县多为盆地或城区；陡坡缓冲区人口为零并不代表无需转移，内涝转移不在陡坡口径内。训练样本没有零暴露县，主模型对其预测属于样本支持范围以外的外推；全县人口口径使用正人口值。汛期有效记录合计 59,740 人作为参照。情景合计为县日人次，同一人可能多日计入。本分析仅作方法演示。
"""


def data():
    rules = runpy.run_path(str(S / "07_event_labels.py"))
    days = pd.read_csv(ROOT / "data/processed/model_table.csv",
                       usecols=KEY + ["city_code", "city_name", "name", "rain_max_3h", "flood"])
    pop = pd.read_csv(ROOT / "data/raw/gee/sichuan_county_worldpop2025_buffer.csv",
                      usecols=["adcode", *EXPOSURES.values()])
    days = days.merge(pop, on="adcode", validate="many_to_one")
    assert len(days) == 183 * 132 and not days.duplicated(KEY).any()
    assert days.date.between("2026-05-01", "2026-09-09").all() and days.notna().all().all()
    assert days.pop2025_steepbuf500.ge(0).all() and days.pop2025_total.gt(0).all()
    e = pd.read_csv(rules["SRC"])
    e["adcode"] = e.county_code.replace(rules["CODE_FIX"])
    e = e[e.adcode.isin(days.adcode) & e.adcode.mod(100).ne(0)].copy()
    e["adcode"] = e.adcode.astype(int)
    start = pd.to_datetime(e.start_time, utc=True).dt.tz_convert("Asia/Shanghai")
    e["date"] = (start.dt.tz_localize(None).dt.normalize()
                 + pd.to_timedelta(start.dt.hour.ge(rules["SHIFT_HOUR"]).astype(int), unit="D")).dt.strftime("%Y-%m-%d")
    e = e.merge(days[KEY], on=KEY, validate="many_to_one")
    g = e.groupby(KEY).emergency_evacuated
    audit = pd.concat([g.sum(min_count=1).rename("y"), g.size().rename("records"),
                       g.count().rename("known")], axis=1).reset_index().merge(days, on=KEY, validate="one_to_one")
    audit["missing"] = audit.records - audit.known
    assert audit.flood.eq(1).all() and len(audit) == days.flood.sum()
    assert e.emergency_evacuated.count() == 92 and e.emergency_relocated.count() == 61
    assert audit.y.sum() == e.emergency_evacuated.sum() == 59740
    assert audit.y.isna().equals(audit.known.eq(0))
    return days, e, audit


def design(d, kind):
    pop = d[EXPOSURES[kind]].to_numpy()
    return np.column_stack([np.log1p(pop) if kind == "steep" else np.log(pop), np.log1p(d.rain_max_3h)])


def predict(post, x, rng):
    z = (x - post["mean"]) / post["sd"]
    mu = np.exp(post["a"][:, None] + post["b"] @ z.T)
    alpha = post["alpha"][:, None]
    return rng.negative_binomial(alpha, alpha / (alpha + mu))


def main():
    (OUT / "evacuation.md").write_text(METHOD)
    _, _, audit = data()
    audit.to_csv(OUT / "evacuation_county_days.csv", index=False)
    d = audit.dropna(subset=["y"]).copy()
    assert (d.y == d.y.astype(int)).all() and d.pop2025_steepbuf500.gt(0).all()
    predictions, diagnostics = [], []
    for kind in EXPOSURES:
        for city in [0, *sorted(d.city_code.unique())]:
            train = d[d.city_code.ne(city)]
            x = design(train, kind)
            mean, sd = x.mean(axis=0), x.std(axis=0)
            assert (sd > 0).all()
            with pm.Model() as model:
                a = pm.Normal("a", np.log(400), 2)
                b = pm.Normal("b", 0, 1, shape=2)
                alpha = pm.HalfNormal("alpha", 5)
                pm.NegativeBinomial("y", mu=pm.math.exp(a + ((x-mean)/sd) @ b),
                                    alpha=alpha, observed=train.y.to_numpy(dtype=int))
            fit, _ = bayes["sample"](model, 42, 1000, diagnostics, scheme="loco" if city else "full",
                                     model=kind, held_city=city)
            post = bayes["posterior_arrays"](fit)
            post.update(mean=mean, sd=sd)
            if city == 0:
                np.savez_compressed(OUT / f"evacuation_posterior_{kind}.npz", **post)
                continue
            val = d[d.city_code.eq(city)].copy()
            q = np.quantile(predict(post, design(val, kind), np.random.default_rng(42 + int(city))),
                            [.05, .5, .95], axis=0)
            val = val[KEY + ["city_code", "y"]].assign(model=kind)
            val["lo"], val["pred"], val["hi"] = q
            val["base_lo"], val["base"], val["base_hi"] = np.quantile(train.y, [.05,.5,.95])
            predictions.append(val)
    oof = pd.concat(predictions, ignore_index=True)
    assert len(oof) == 2*len(d) and not oof.duplicated(["model", *KEY]).any()
    oof.to_csv(OUT / "evacuation_loco.csv", index=False)
    pd.DataFrame(diagnostics).to_csv(OUT / "evacuation_diagnostics.csv", index=False)


if __name__ == "__main__":
    main()
