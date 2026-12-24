"""将 25 的最终负二项后验与 C2 逐市州留出概率对齐，避免使用样本内触发预测。
输入另含 25 使用的县日暴露、雨量及汛期有效事件，以及其留一预测和诊断。
每个参数抽样在县日间共享以传播参数不确定性；各阈值和零暴露子集共用县日模拟。
输出 evacuation.md、evacuation_scenarios.csv 和 fig_evacuation_scenarios.png。
"""
from pathlib import Path
import runpy

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

model = runpy.run_path(str(Path(__file__).with_name("25_evacuation_model.py")))
OUT, KEY = model["OUT"], model["KEY"]
LABEL = {"steep": "陡坡缓冲区人口", "total": "全县人口"}
PTS = [.01, .02, .05]


def table(df):
    header = [str(k) for k in df.columns]
    def row(values):
        return "|" + "|".join(str(x) for x in values) + "|"
    return "\n".join([row(header), row(["---"]*len(header)), *(row(v) for v in df.itertuples(index=False, name=None))])


def scenario(d, kind, post, rates):
    trigger = d[d.C2_marg.ge(min(PTS))]
    n = len(rates)
    assert n == len(post["a"]) == 4000
    totals = np.zeros((3, 2, n), dtype=np.int64)
    rng = np.random.default_rng(42)
    for start in range(0, len(trigger), 64):
        batch = trigger.iloc[start:start+64]
        counts = model["predict"](post, model["design"](batch, kind), rng)
        for i, pt in enumerate(PTS):
            mask = batch.C2_marg.ge(pt).to_numpy()
            totals[i, 0] += counts[:, mask].sum(axis=1)
            totals[i, 1] += counts[:, mask & batch.pop2025_steepbuf500.gt(0)].sum(axis=1)
    assert (totals[0] >= totals[1]).all() and (totals[1] >= totals[2]).all()
    assert (totals[:, 0] >= totals[:, 1]).all()
    rows = []
    for i, pt in enumerate(PTS):
        hit = trigger[trigger.C2_marg.ge(pt)]
        zero = hit.pop2025_steepbuf500.eq(0)
        for j, scope in enumerate(["全部", "剔除零暴露"]):
            selected = hit if j == 0 else hit[~zero]
            row = dict(暴露=LABEL[kind], C_L=pt, 范围=scope, 全情景零暴露触发县日=int(zero.sum()),
                       触发县日=len(selected), 出险县日=int(selected.flood.sum()))
            for name, values in [("转移", totals[i,j]), ("安置", totals[i,j]*rates)]:
                for suffix, q in zip(["P5","中位数","P95"], np.quantile(values, [.05,.5,.95])):
                    row[name+suffix] = int(np.rint(q))
            rows.append(row)
    return rows


def figure(results):
    plt.rcParams["font.sans-serif"] = ["PingFang SC","Heiti SC","Arial Unicode MS"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex=True, sharey=True, layout="constrained")
    for axes_row, (label, group) in zip(axes, results.groupby("暴露", sort=False)):
        for ax, quantity in zip(axes_row, ["转移", "安置"]):
            for offset, (scope, subset) in zip([-.10,.10], group.groupby("范围", sort=False)):
                med = subset[quantity+"中位数"].to_numpy()/1e4
                lo = subset[quantity+"P5"].to_numpy()/1e4
                hi = subset[quantity+"P95"].to_numpy()/1e4
                ax.errorbar(np.arange(3)+offset, med, yerr=[med-lo, hi-med], fmt="o", capsize=4, label=scope)
            ax.set(title=label+" · "+quantity, xticks=range(3), xticklabels=["0.01","0.02","0.05"])
            ax.grid(axis="y", alpha=.22)
    axes[0,0].legend()
    fig.supxlabel("成本损失比 C/L")
    fig.supylabel("全省汛期合计（万人次，中位数与 90% 区间）")
    fig.savefig(OUT/"fig_evacuation_scenarios.png", dpi=180)
    plt.close(fig)


def main():
    days, events, audit = model["data"]()
    fitrows = audit[audit.known.gt(0)]
    pred = pd.read_csv(OUT/"loco_predictions.csv", usecols=KEY+["C2_marg","flood"])
    d = days.merge(pred, on=KEY, validate="one_to_one", suffixes=("","_loco"))
    assert len(d) == len(days) == len(pred) and d.flood.equals(d.flood_loco) and d.C2_marg.between(0,1).all()
    assert d.loc[d.pop2025_steepbuf500.eq(0),"adcode"].nunique() == 13
    pairs = events.dropna(subset=["emergency_evacuated","emergency_relocated"]).copy()
    ev, rel = pairs.emergency_evacuated.to_numpy(), pairs.emergency_relocated.to_numpy()
    assert len(pairs)==45 and (ev>0).all() and (rel>=0).all() and (rel>ev).sum()==6
    rng = np.random.default_rng(42)
    ids = rng.integers(0,len(ev),size=(1000,len(ev)))
    boot = rel[ids].sum(axis=1)/ev[ids].sum(axis=1)
    rates = boot[rng.permutation(np.tile(np.arange(1000),4))]
    rows, effects = [], []
    for kind in LABEL:
        with np.load(OUT/f"evacuation_posterior_{kind}.npz") as saved:
            post = dict(saved)
        rows.extend(scenario(d, kind, post, rates))
        pop = fitrows[model["EXPOSURES"][kind]].median()
        rain = fitrows.rain_max_3h.median()
        deltas = [np.log1p(2*pop)-np.log1p(pop) if kind=="steep" else np.log(2),
                  np.log1p(2*rain)-np.log1p(rain)]
        for i, (term, ref) in enumerate([("人口",pop),("3 小时雨量",rain)]):
            b = post["b"][:,i]
            factor = np.exp(b*deltas[i]/post["sd"][i])
            effects.append([LABEL[kind],term,round(ref,3),*np.quantile(b,[.05,.5,.95]).round(4),
                            *np.quantile(factor,[.05,.5,.95]).round(4)])
    scenarios = pd.DataFrame(rows)
    assert len(scenarios)==12 and not scenarios.duplicated(["暴露","C_L","范围"]).any()
    scenarios.to_csv(OUT/"evacuation_scenarios.csv",index=False)
    figure(scenarios)
    oof = pd.read_csv(OUT/"evacuation_loco.csv")
    scores = []
    for kind in [*LABEL,"baseline"]:
        v = oof[oof.model.eq("steep" if kind=="baseline" else kind)]
        assert len(v)==len(fitrows) and not v.duplicated(KEY).any()
        lo, mid, hi = ("base_lo","base","base_hi") if kind=="baseline" else ("lo","pred","hi")
        mae = np.abs(np.log10(1+v.y)-np.log10(1+v[mid])).mean()
        covered = v.y.between(v[lo],v[hi]).sum()
        scores.append([LABEL.get(kind,"训练中位数基线"),len(v),round(mae,5),covered,round(covered/len(v),5)])
    diag = pd.read_csv(OUT/"evacuation_diagnostics.csv")
    last = diag.groupby(["model","held_city"]).tail(1)
    assert len(last)==2*(fitrows.city_code.nunique()+1)
    assert last[last.held_city.eq(0)].converged_strict.all()
    summary = last.groupby("model").agg(拟合数=("held_city","size"),严格收敛=("converged_strict","sum"),
                    最大Rhat=("rhat","max"),最小bulkESS=("bulk","min"),最小tailESS=("tail","min"),
                    发散数=("divergences","sum")).round(4).reset_index()
    anomalies = pairs[rel>ev][["event_id","adcode","county","date","emergency_evacuated","emergency_relocated"]].copy()
    anomalies["adcode"] = anomalies.adcode.astype(int)
    lines = [model["METHOD"],"## 数据与收敛",
        f"汛期有效记录 {len(events)} 条，合并为 {len(audit)} 个出险县日。转移有值 92 条、缺值 {len(events)-92} 条；安置有值 61 条。转移全部缺失 {audit.known.eq(0).sum()} 个县日，部分缺失 {(audit.known.gt(0)&audit.missing.gt(0)).sum()} 个县日。进入模型 {len(fitrows)} 个县日，覆盖 {fitrows.city_code.nunique()} 个市州。逐县日缺值数见 evacuation_county_days.csv。",
        table(summary), "各拟合与重试明细见 evacuation_diagnostics.csv，逐行预测见 evacuation_loco.csv。",
        "## 市州留一检验",table(pd.DataFrame(scores,columns=["方案","留出县日","log10(1+人数) MAE","区间覆盖县日","覆盖率"])),
        "## 全样本后验系数与倍增效应",table(pd.DataFrame(effects,columns=["暴露","变量","基准值","标准化b_P5","b中位数","b_P95","均值倍数_P5","倍数中位数","倍数_P95"])),
        "在人口和雨量各自的样本中位数处，倍数大于 1 表示模型预计转移人数的条件均值随该变量翻倍而升高。陡坡缓冲区人口翻倍的区间全在 1 以上，两个雨量效应的区间均包含 1。", 
        "## 汛期情景",table(scenarios),"![三档成本损失比情景](fig_evacuation_scenarios.png)",
        f"实际有值记录转移合计 {int(fitrows.y.sum()):,} 人次。情景覆盖全部触发县日，其中包括没有出险记录的日期，记录总数仅作量级对照。",
        "## 安置比例",f"45 条配对记录安置合计 {int(rel.sum()):,}、转移合计 {int(ev.sum()):,}，总和比 {rel.sum()/ev.sum():.4f}，bootstrap 90% 区间 [{np.quantile(boot,.05):.4f}, {np.quantile(boot,.95):.4f}]。逐条安置/转移比的中位数为 {np.median(rel/ev):.4f}。以下记录按原值纳入。",
        table(anomalies),"## 建议加入脚本清单","25_evacuation_model.py：县日转移人数负二项模型与市州留一检验。","26_evacuation_scenarios.py：C/L 三档汛期转移与安置人数情景推算。"]
    (OUT/"evacuation.md").write_text("\n\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
