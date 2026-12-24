"""从 08 的训练行和 03d 人口表生成 train_analysis.csv，从 09 的 grouped_splits
生成 cv_folds.csv。只在县日表构造无拟合参数的 log1p 雨量，标准化在下游训练折内完成。
固定市州折供之后各模型配对比较。概率指标区分普通校准斜率与固定斜率为 1 的校准截距。
"""
from pathlib import Path
import runpy

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.special import expit, logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
P = ROOT / "data/processed"
OUT = ROOT / "outputs/model"
RAIN = ["rain_sum_24h", "rain_max_3h", "rain_prev_7d", "rain_prev_14d"]
HELD_OUT = {510600, 510700, 510800, 512000, 513300}


def check_training(data):
    assert len(data) == 18480 and data.adcode.nunique() == 140 and data.city_code.nunique() == 16
    assert not data.city_code.isin(HELD_OUT).any() and not data.duplicated(["adcode", "date"]).any()
    assert data.groupby("adcode").size().eq(132).all() and data.notna().all().all()
    assert data.flood.isin([0, 1]).all() and data.flood.sum() == 94
    assert data.flood_damage.isin([0, 1]).all() and data.flood_damage.le(data.flood).all()


def fixed_folds(data):
    folds = pd.read_csv(P / "cv_folds.csv")
    assert set(folds.rep) == set(range(5)) and len(folds) == 80
    assert not folds.duplicated(["rep", "city_code"]).any()
    for rep, group in folds.groupby("rep"):
        assert set(group.city_code) == set(data.city_code) and set(group.fold) == set(range(4))
        for fold, cities in group.groupby("fold"):
            assert len(cities) == 4
            valid = data.city_code.isin(cities.city_code).to_numpy()
            assert data.loc[valid, "flood"].sum() >= 8
            yield rep, fold, np.flatnonzero(~valid), np.flatnonzero(valid)


def offset_intercept(y, offset):
    return brentq(lambda a: expit(offset + a).mean() - np.mean(y),
                  -50 - np.max(offset), 50 - np.min(offset))


def probability_metrics(y, p):
    y, p = np.asarray(y), np.asarray(p)
    assert set(y) == {0, 1} and y.shape == p.shape and np.all((0 <= p) & (p <= 1))
    eta = logit(np.clip(p, 1e-15, 1-1e-15))
    slope = LogisticRegression(C=np.inf, tol=1e-10, max_iter=1000).fit(eta[:, None], y)
    result = dict(log_loss=log_loss(y,p), brier=brier_score_loss(y,p),
                  roc_auc=roc_auc_score(y,p), ap=average_precision_score(y,p), prevalence=y.mean(),
                  cal_slope=slope.coef_[0,0], cal_intercept=offset_intercept(y,eta), oe=y.sum()/p.sum())
    for rate in (1,5):
        cutoff = np.quantile(p[y == 0], 1-rate/100)
        result[f"pod_fpr{rate}"] = np.mean(p[y == 1] >= cutoff)
    return result


def binary_metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    assert set(y) == {0,1} and np.isin(pred,[0,1]).all() and y.shape == pred.shape
    pod, pofd = pred[y == 1].mean(), pred[y == 0].mean()
    return dict(pod=pod, pofd=pofd, tss=pod-pofd)


def metric_selftest():
    p = np.repeat([.2,.5,.8],10)
    y = np.concatenate([np.arange(10) < positives for positives in (2,5,8)]).astype(int)
    m = probability_metrics(y,p)
    expected = dict(log_loss=-np.mean(y*np.log(p)+(1-y)*np.log1p(-p)), brier=.19,
                    ap=(8*.8+5*.65+2*.5)/15,
                    prevalence=.5, cal_slope=1, cal_intercept=0, oe=1, pod_fpr1=8/15, pod_fpr5=8/15)
    # Pairwise AUC gives half credit when both probabilities are identical.
    diffs = p[y == 1][:, None]-p[y == 0]
    expected["roc_auc"] = np.mean((diffs>0)+.5*(diffs==0))
    for name, value in expected.items():
        np.testing.assert_allclose(m[name], value, atol=1e-6)
    b = binary_metrics(y,p>=.5)
    np.testing.assert_allclose(list(b.values()),[13/15,7/15,6/15])
    return f"构造样本 n=30，校准斜率 {m['cal_slope']:.6f}，截距 {m['cal_intercept']:.6f}，O/E {m['oe']:.6f}，Brier {m['brier']:.6f}。全部概率及二元指标断言通过。"


def main():
    cols = ["name","city_code","flood_damage",*RAIN,"susc_mtn_tr","susc_flat_tr"]
    train_rows = runpy.run_path(str(SCRIPTS/"12_reporting_bias_diag.py"))["train_rows"]
    data = train_rows(cols).drop(columns="split")
    check_training(data)
    pop = pd.read_csv(ROOT/"data/raw/gee/sichuan_county_worldpop2025_buffer.csv",
                      usecols=["adcode","pop2025_total"]).set_index("adcode",verify_integrity=True)
    population = data.adcode.map(pop.pop2025_total)
    assert population.gt(0).all() and data[RAIN].ge(0).all().all()
    data["log_pop2025"] = np.log(population)
    for var in RAIN:
        data["lr_"+var] = np.log1p(data[var])
    check_training(data)
    print(metric_selftest())
    rows = []
    split = runpy.run_path(str(SCRIPTS/"09_rf_feature_importance.py"))["grouped_splits"]
    for i,(rep, tr, va) in enumerate(split(data.flood.to_numpy(),data.city_code.to_numpy())):
        cities = data.city_code.iloc[va].unique()
        assert not data.city_code.iloc[tr].isin(cities).any() and len(cities) == 4
        rows.extend((rep,i%4,c) for c in sorted(cities))
    folds = pd.DataFrame(rows,columns=["rep","fold","city_code"])
    fold_path = P/"cv_folds.csv"
    if fold_path.exists():
        pd.testing.assert_frame_equal(folds,pd.read_csv(fold_path))
    else:
        folds.to_csv(fold_path,index=False)
    counts = [int(data.flood.iloc[va].sum()) for _,_,_,va in fixed_folds(data)]
    assert len(counts) == 20
    data.to_csv(P/"train_analysis.csv",index=False)
    print("各验证折正例",counts)


if __name__ == "__main__":
    main()
