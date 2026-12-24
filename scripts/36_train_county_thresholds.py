"""按冻结训练模型生成分县研究阈值，写 outputs/model/train_county_thresholds.csv。

只读取 19 测试前冻结的 C2 后验、训练县日表、县名录和快照校验清单。
沿用 23、27 的 2% 记录概率和中等前期雨量。140 县各取本县汛期前七天
累计雨量的中位数，保留已估计的市州与县截距。43 个未见县只列名录，
给出训练县前期中位数之中位数下的新地区边际参考（20 点求积）；分县值留空。
P5/P95 为后验等尾界限。负的外推下界保留原值并标注含义。两个口径不混排。
"""
from pathlib import Path
import hashlib
import runpy

import numpy as np
import pandas as pd
import xarray as xr

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
DATA = ROOT / "data/processed"
OUT = ROOT / "outputs/model"
FROZEN = OUT / "frozen_before_test"


def verify_inputs():
    hashes = dict(line.split("  ")[::-1] for line in (FROZEN / "SHA256SUMS.txt").read_text().splitlines()
                  if "  " in line)
    for path, key in [(FROZEN / "posterior_C2.nc", "posterior_C2.nc"),
                      (DATA / "train_analysis.csv", "data/processed/train_analysis.csv")]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[key], key


def main():
    verify_inputs()
    train = pd.read_csv(DATA / "train_analysis.csv")
    roster = pd.read_csv(DATA / "boundaries/sichuan_county_list.csv").set_index("adcode", verify_integrity=True)
    assert len(roster) == 183 and not train.duplicated(["adcode", "date"]).any()
    cols = ["rain_prev_7d", "rain_max_3h", "flood"]
    assert train[cols].notna().all().all() and train.flood.isin([0, 1]).all()
    county = train.groupby("adcode")
    assert county.size().eq(132).all() and county.ngroups == 140 and train.flood.sum() == 94
    base = county.agg(city_code=("city_code", "first"), ant_mm=("rain_prev_7d", "median"),
                      records=("flood", "sum"), peak=("rain_max_3h", "max"))
    assert base.city_code.equals(roster.loc[base.index, "city_code"])
    assert set(roster.loc[~roster.index.isin(base.index), "city_code"]) == {510600,510700,510800,512000,513300}
    reference_ant = base.ant_mm.median()
    method = runpy.run_path(str(SCRIPTS / "27_robustness.py"))
    with xr.open_datatree(FROZEN / "posterior_C2.nc", engine="h5netcdf") as fit:
        assert set(fit.posterior.county.values) == set(base.index)
        assert set(fit.posterior.city.values) == set(base.city_code)
        assert list(fit.posterior.term.values) == [method["TR"], method["ANT"]]
        n_draws = fit.posterior.sizes["chain"] * fit.posterior.sizes["draw"]
        common, individual = method["boundaries"](fit, base, reference_ant, [.02])
    ref = common.iloc[0]
    assert individual.positive_share.eq(1).all() and ref.valid_draws == n_draws == 4000
    result = roster.join(base.drop(columns="city_code")).join(individual[["p05","median","p95"]])
    trained = result.index.isin(base.index)
    q = result.loc[trained, ["p05","median","p95"]]
    assert np.isfinite(q).all().all() and (np.diff(q,axis=1) >= 0).all()
    result["target_p"] = .02
    result["scope"] = np.where(trained,"训练县条件估计","未见县共用边际参考")
    result.loc[~trained, "ant_mm"] = reference_ant
    for col in ["p05","median","p95"]:
        result.loc[~trained, "shared_"+col] = ref[col]
    result["note"] = ""
    for code, r in result.loc[trained].iterrows():
        flags = []
        if r.records == 0:
            flags.append("训练期未见记录")
        if r.p05 <= 0:
            flags.append("部分抽样在无雨时已达标")
        if r.p05 <= 0 or r.p95/r.p05 > 3:
            flags.append("区间宽")
        if r["median"] > 2*r.peak:
            flags.append("明显超观测范围")
        if r.city_code == 513200:
            flags.append("高原降雨测量不确定")
        result.at[code, "note"] = "；".join(flags)
    result.loc[~trained, "note"] = "无本县校准；共用数字不参与县间排序"
    result.loc[result.city_code.eq(513300),"note"] += "；高原降雨测量不确定"
    assert result.loc[~trained, ["records","peak","p05","median","p95"]].isna().all().all()
    assert result.loc[~trained,"shared_median"].nunique() == 1 and result.ant_mm.notna().all()
    result.sort_index().to_csv(OUT / "train_county_thresholds.csv", float_format="%.8f")


if __name__ == "__main__":
    main()
