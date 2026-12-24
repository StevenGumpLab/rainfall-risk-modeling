"""训练县报道偏差诊断。先只读 model_table 的 split，再跳过非训练行读取标签。
人口、夜光来自 GEE 原始县表，驻地取 DataV center，大圆距离取地球平均半径。
输出县级 reporting_diag CSV 和分组、回归报告。按县汇总使每县权重相同，
标准化使系数对应一个标准差，无惩罚似然及观测信息矩阵给出描述性关联。
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import mannwhitneyu, norm

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data/processed"
MODEL = ROOT / "outputs/model"


def train_rows(columns):
    path = PROCESSED / "model_table.csv"
    split = pd.read_csv(path, usecols=["split"])["split"]
    assert split.isin(["train", "test"]).all()
    skip = (split.index[split.ne("train")] + 1).tolist()
    df = pd.read_csv(path, skiprows=skip, usecols={"split", "adcode", "date", "flood", *columns})
    assert df.split.eq("train").all() and df.adcode.nunique() == 140
    assert len(df) == 18480 and df.flood.isin([0, 1]).all() and 0 < df.flood.sum() < len(df)
    assert not df.duplicated(["adcode", "date"]).any() and df.groupby("adcode").size().eq(132).all()
    assert df.notna().all().all()
    return df


def centers(code):
    path = ROOT / f"data/raw/boundaries/datav/{code}_full.json"
    props = [f["properties"] for f in json.loads(path.read_text())["features"]]
    return {int(p["adcode"]): p["center"] for p in props if p.get("center")}


def distance(a, b):
    lon, lat = np.radians(a)
    lon2, lat2 = np.radians(b)
    h = np.sin((lat2-lat)/2)**2 + np.cos(lat)*np.cos(lat2)*np.sin((lon2-lon)/2)**2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(h, 0, 1)))


def logistic(z, y):
    x = np.column_stack([np.ones(len(z)), z])
    def likelihood(b):
        eta = x @ b
        return (np.logaddexp(0, eta)-y*eta).sum(), x.T @ (expit(eta)-y)
    def information(b):
        p = expit(x @ b)
        return x.T @ ((p*(1-p))[:, None]*x)
    fit = minimize(likelihood, np.zeros(x.shape[1]), jac=True, hess=information,
                   method="trust-exact", options={"gtol": 1e-7})
    assert np.max(np.abs(fit.jac)) < 1e-6, fit.message
    se = np.sqrt(np.diag(np.linalg.inv(information(fit.x))))
    assert np.isfinite(se).all()
    return zip(["截距", *z.columns], fit.x, se, 2*norm.sf(np.abs(fit.x/se)))


def main():
    fixed = ["name", "city_code", "susc_mtn_tr", "susc_flat_tr"]
    df = train_rows([*fixed, "rain_max_3h"])
    groups = df.groupby("adcode")
    assert groups[fixed].nunique().eq(1).all().all()
    county = groups[fixed].first()
    county["n_event_days"] = groups.flood.sum()
    county["has_event"] = county.n_event_days.gt(0).astype(int)
    county["rain_max_3h_max"] = groups.rain_max_3h.max()
    gee = ROOT / "data/raw/gee"
    for filename, field, out in [
        ("sichuan_county_worldpop2025_buffer.csv", "pop2025_total", "pop2025"),
        ("sichuan_county_static_indicators.csv", "ntl_sum", "ntl_sum"),
    ]:
        # 兼容 GEE 当前导出的 adcode 和历史表的 county_code。
        raw = pd.read_csv(gee / filename).rename(columns={"county_code": "adcode"})
        assert raw.columns.is_unique and len(raw) == 183
        raw = raw.set_index("adcode", verify_integrity=True)
        county[out] = raw.loc[county.index, field]
    assert county.pop2025.gt(0).all() and county.ntl_sum.ge(0).all()
    county["log_pop2025"] = np.log(county.pop2025)
    city = centers(510000)
    seats = {k: v for code in county.city_code.unique() for k, v in centers(code).items()}
    for col, codes in [("dist_city_seat_km", county.city_code),
                       ("dist_chengdu_km", [510100]*len(county))]:
        county[col] = [distance(seats[k], city[c]) for k,c in zip(county.index, codes)]
        assert county[col].ge(0).all()
    assert len(county) == 140 and county.index.is_unique and county.notna().all().all()
    fields = ["pop2025", "log_pop2025", "ntl_sum", "dist_city_seat_km", "dist_chengdu_km",
              "susc_mtn_tr", "susc_flat_tr", "rain_max_3h_max"]
    yes = county.has_event.eq(1)
    lines = ["# 四川训练县的事件报道", "",
             f"140 县、18,480 县日，宽口径 flood 共 {df.flood.sum()} 个阳性县日。有事件 {yes.sum()} 县，无事件 {(~yes).sum()} 县。",
             "人口单位为人，驻地距离取 DataV center 的大圆距离（km），季内最大 3 小时雨量单位为 mm。",
             "", "|变量|有事件 中位数 [Q1, Q3]|无事件 中位数 [Q1, Q3]|U（有事件组）|双侧 p|",
             "|---|---:|---:|---:|---:|"]
    for col in fields:
        a, b = county.loc[yes,col], county.loc[~yes,col]
        u, p = mannwhitneyu(a,b,alternative="two-sided")
        def describe(s):
            q1,m,q3 = s.quantile([.25,.5,.75])
            return f"{m:.4f} [{q1:.4f}, {q3:.4f}]"
        lines.append(f"|{col}|{describe(a)}|{describe(b)}|{u:.1f}|{p:.5g}|")
    base = ["log_pop2025","log1p_ntl_sum","dist_city_seat_km"]
    full = [*base,"susc_mtn_tr","rain_max_3h_max"]
    z = county.assign(log1p_ntl_sum=np.log1p(county.ntl_sum))[full]
    z = (z-z.mean())/z.std(ddof=0)
    lines += ["", "每个系数表示训练县中预测变量增加一个标准差时的对数优势变化。标准误取观测信息矩阵，p 为双侧 Wald 描述值。",
              "", "|模型|变量|系数|标准误|p|","|---|---|---:|---:|---:|"]
    for label, cols in [*(("单变量",[c]) for c in full), ("报道变量",base), ("加入风险变量",full)]:
        for name, beta, se, p in logistic(z[cols], county.has_event.to_numpy()):
            lines.append(f"|{label}|{name}|{beta:.4f}|{se:.4f}|{p:.5g}|")
    lines += ["", "县内至少一次报道同时取决于灾害发生和记录过程。地形、雨量仅覆盖部分真实风险因素，"
              "这些关联无法分离漏报与真实风险，检验值仅作描述。"]
    county.to_csv(PROCESSED / "county_reporting_diag.csv")
    (MODEL / "reporting_bias_diag.md").write_text("\n".join(lines)+"\n")


if __name__ == "__main__":
    main()
