"""报告修订补充核验与衍生指标计算（仅读取既有处理表、预测文件与最终后验，不重拟合贝叶斯模型，不改动既有测试划分或模型选择）。

输入：
  outputs/model/test_predictions.csv           一次性测试逐行预测（5 市州、43 县、5,676 县-日）
  outputs/model/test_metrics.csv               一次性测试指标（用于核验）
  outputs/model/cv_oof_{M,C2,C3}.csv           20 折市州分组交叉验证逐行折外预测
  outputs/model/loco_predictions.csv           逐个留出市州样本外预测（24,156 县-日）
  outputs/model/posterior_final_C2.nc          全部 183 县重拟合的 C2 最终后验
  outputs/model/evacuation_posterior_{steep,total}.npz  转移人数负二项模型全样本后验
  data/processed/train_analysis.csv            140 训练县汛期建模表
  data/processed/model_table.csv               183 县汛期建模表
  data/processed/thresholds_county.csv         183 县临界雨量表
  data/processed/boundaries/sichuan_counties.geojson  183 县矢量边界
  data/raw/gee/sichuan_county_static_indicators.csv   183 县静态指标（仅用于 183 县 C3 对照）
  data/raw/gee/sichuan_county_worldpop2025_buffer.csv 183 县人口指标

输出：
  outputs/model/report_revision_supplements.json
  outputs/model/report_revision_supplements.md

口径与处理理由：
  1. 测试集甘孜（18 县）与其余 4 市州（25 县）分拆评价：沿用脚本 30 的训练平均出险率 p0 = 94/18480，
     补算平均概率法基准损失与各模型对数损失技能评分，并与 test_metrics.csv 逐项核对。
  2. 表 8 县级排序补齐：沿用脚本 18（20 折交叉验证各折内按县求和计算 Spearman r 再等权平均）和脚本 20
     （43 县求和计算 Spearman r 及 1,000 次县聚类 bootstrap 95% 区间）口径，先复算 M 与 C2 核验一致，
     再补齐 C2（交叉验证）与 C3（交叉验证、测试集）三处空白。
  3. 校准敏感性对照（计划变更 13）：
     (a) 统一回归模型（C3，Firth + FLIC）在全部 183 县上按 22 相同标准化重拟合，计算协变量取 183 县中位数
         和按 183 县静态特征经验边际平均时的 p* = 2%（前期 21.8 mm）临界雨量；
     (b) 分县降雨模型（C2）在全部 183 县最终后验上做两类截距再校准（Recalibration-in-the-large）：
         一是逐抽样平移截距使全省边际预测均率对齐观测出险率 136/24156（O/E = 1）；
         二是用逐市州留出预测（LOCO）和 20 折分组验证预测的折外校准截距（固定斜率为 1）在 logit 尺度平移
         边际概率后反解 p* = 2% 临界雨量。
  4. 测试集校准图（图 7）五组等频分箱精确样本量、阳性事件数与 95% Wilson 二项置信区间。
  5. 辅助模型细节：报道偏差诊断的共线性（log_pop2025 与 log1p_ntl_sum）、转移人数负二项模型离散参数 α
     与截距后验摘要。
  6. 零事件市州（成都、遂宁、攀枝花）汛期降雨暴露与 C2 市州随机截距 u_c 后验对比。
  7. 183 县域面积（Albers 等面积投影）与约 10 km GSMaP 格网数分布（MAUP 分析）。
"""

import json
import runpy
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import xarray as xr
from scipy.optimize import brentq
from scipy.special import expit, logit
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/processed"
OUT = ROOT / "outputs/model"
S = ROOT / "scripts"


def log_loss(y, p):
    p = np.clip(np.asarray(p, dtype=float), 1e-15, 1 - 1e-15)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log1p(-p)))


def brier(y, p):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    return float(np.mean((y - p) ** 2))


def wilson_ci(k, n, z=1.959963984540054):
    """Wilson score 95% binomial confidence interval."""
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, float(center - half)), min(1.0, float(center + half))


def offset_intercept(y, offset):
    y = np.asarray(y, dtype=float)
    offset = np.asarray(offset, dtype=float)
    target = float(y.sum())
    return float(brentq(lambda a: float(expit(a + offset).sum()) - target, -20.0, 20.0))


def test_subset_metrics():
    df = pd.read_csv(OUT / "test_predictions.csv")
    tm = pd.read_csv(OUT / "test_metrics.csv")
    assert len(df) == 5676 and df.flood.sum() == 42
    p0 = 94.0 / 18480.0
    subsets = {
        "全部": df,
        "甘孜": df[df.city_code == 513300],
        "其余四市州": df[df.city_code != 513300],
    }
    assert len(subsets["甘孜"]) == 2376 and subsets["甘孜"].flood.sum() == 10
    assert len(subsets["其余四市州"]) == 3300 and subsets["其余四市州"].flood.sum() == 32

    res = {}
    for sname, sub in subsets.items():
        y = sub.flood.to_numpy()
        p_b0 = np.full(len(sub), p0)
        b0_ll = log_loss(y, p_b0)
        b0_br = brier(y, p_b0)
        b0_oe = float(y.sum() / p_b0.sum())
        entry = {
            "counties": int(sub.adcode.nunique()),
            "county_days": int(len(sub)),
            "events": int(y.sum()),
            "prevalence": float(y.mean()),
            "B0": {"log_loss": b0_ll, "brier": b0_br, "oe": b0_oe},
        }
        for mname, col, tm_model, tm_mode in [
            ("M", "M_marg", "M", "marg"),
            ("C2", "C2_marg", "C2", "marg"),
            ("C3", "C3", "C3", ""),
        ]:
            p = sub[col].to_numpy()
            ll = log_loss(y, p)
            br = brier(y, p)
            oe = float(y.sum() / p.sum())
            # Cross-check with test_metrics.csv
            tm_sub = tm[(tm["subset"] == sname) & (tm["model"] == tm_model) & (tm["mode"].fillna("") == tm_mode)]
            tm_map = dict(zip(tm_sub["metric"], tm_sub["estimate"]))
            assert abs(ll - tm_map["log_loss"]) < 1e-6, (sname, mname, ll, tm_map["log_loss"])
            assert abs(oe - tm_map["oe"]) < 1e-6, (sname, mname, oe, tm_map["oe"])
            entry[mname] = {
                "log_loss": ll,
                "skill_log_loss": float(1.0 - ll / b0_ll),
                "brier": br,
                "roc_auc": float(tm_map["roc_auc"]),
                "ap": float(tm_map["ap"]),
                "cal_slope": float(tm_map["cal_slope"]),
                "oe": oe,
                "pod_fpr5": float(tm_map["pod_fpr5"]),
            }
            # Include 95% CIs from test_metrics.csv
            ci_map = dict(zip(tm_sub["metric"], zip(tm_sub["lower95"], tm_sub["upper95"])))
            entry[mname]["roc_auc_ci"] = [float(ci_map["roc_auc"][0]), float(ci_map["roc_auc"][1])]
            entry[mname]["oe_ci"] = [float(ci_map["oe"][0]), float(ci_map["oe"][1])]
        res[sname] = entry
    return res


def table8_county_rank():
    # 1) Grouped 20-fold CV
    oof_m = pd.read_csv(OUT / "cv_oof_M.csv")
    oof_c2 = pd.read_csv(OUT / "cv_oof_C2.csv")
    oof_c3 = pd.read_csv(OUT / "cv_oof_C3.csv")
    risk = pd.read_csv(P / "risk_index_county.csv", usecols=["adcode", "R_mtn"]).set_index("adcode")
    assert len(oof_m) == len(oof_c2) == len(oof_c3) == 92400

    cv_rhos = {"M": [], "C2": [], "C3": [], "R_mtn": []}
    for (rep, fold), g_m in oof_m.groupby(["rep", "fold"]):
        g_c2 = oof_c2[(oof_c2.rep == rep) & (oof_c2.fold == fold)]
        g_c3 = oof_c3[(oof_c3.rep == rep) & (oof_c3.fold == fold)]
        cm = g_m.groupby("adcode")[["p_marg", "flood"]].sum()
        cc2 = g_c2.groupby("adcode")[["p_marg", "flood"]].sum()
        cc3 = g_c3.groupby("adcode")[["p", "flood"]].sum()
        assert cm.index.equals(cc2.index) and cm.index.equals(cc3.index)
        assert (cm.flood == cc2.flood).all() and (cm.flood == cc3.flood).all()
        cv_rhos["M"].append(float(spearmanr(cm.p_marg, cm.flood).statistic))
        cv_rhos["C2"].append(float(spearmanr(cc2.p_marg, cc2.flood).statistic))
        cv_rhos["C3"].append(float(spearmanr(cc3.p, cc3.flood).statistic))
        cv_rhos["R_mtn"].append(float(spearmanr(risk.loc[cm.index, "R_mtn"], cm.flood).statistic))

    cv_means = {k: float(np.mean(v)) for k, v in cv_rhos.items()}
    assert abs(cv_means["M"] - 0.03) < 0.01 and abs(cv_means["R_mtn"] - 0.03) < 0.01

    # 2) Test set (43 counties, plus Ganzi & non-Ganzi) with same bootstrap seed=42 as script 20
    tp = pd.read_csv(OUT / "test_predictions.csv")
    ct = tp.groupby("adcode")[["M_marg", "C2_marg", "C3", "flood"]].sum()
    ct["R_mtn"] = risk.loc[ct.index, "R_mtn"]
    test_rhos = {
        "M": float(spearmanr(ct.M_marg, ct.flood).statistic),
        "C2": float(spearmanr(ct.C2_marg, ct.flood).statistic),
        "C3": float(spearmanr(ct.C3, ct.flood).statistic),
        "R_mtn": float(spearmanr(ct.R_mtn, ct.flood).statistic),
    }
    assert abs(test_rhos["M"] - 0.433736) < 1e-5
    assert abs(test_rhos["C2"] - 0.298048) < 1e-5
    assert abs(test_rhos["R_mtn"] - 0.401744) < 1e-5

    # County bootstrap 95% CI for C3 on test set
    rng = np.random.default_rng(42)
    counties = np.sort(ct.index.to_numpy())
    boot_c3 = []
    for _ in range(1000):
        samp = rng.choice(counties, size=len(counties), replace=True)
        sub = ct.loc[samp]
        if sub.flood.sum() == 0 or sub.C3.nunique() < 2:
            continue
        r = spearmanr(sub.C3, sub.flood).statistic
        if np.isfinite(r):
            boot_c3.append(float(r))
    test_c3_ci = [float(np.quantile(boot_c3, 0.025)), float(np.quantile(boot_c3, 0.975))]

    # 3) LOCO check (183 counties)
    loco = pd.read_csv(OUT / "loco_predictions.csv")
    cl = loco.groupby("adcode")[["M_marg", "C2_marg", "C3", "flood"]].sum()
    cl["R_mtn"] = risk.loc[cl.index, "R_mtn"]
    loco_rhos = {
        "M": float(spearmanr(cl.M_marg, cl.flood).statistic),
        "C2": float(spearmanr(cl.C2_marg, cl.flood).statistic),
        "C3": float(spearmanr(cl.C3, cl.flood).statistic),
        "R_mtn": float(spearmanr(cl.R_mtn, cl.flood).statistic),
    }
    return {
        "cv_20fold_mean": cv_means,
        "test_43counties": test_rhos,
        "test_C3_ci95": test_c3_ci,
        "loco_183counties": loco_rhos,
    }


def calibration_sensitivity_thresholds():
    """Compute C3 (full 183-county Firth+FLIC) and C2 recalibrated-in-the-large thresholds at p*=2%, ant=21.79025 mm."""
    final_mod = runpy.run_path(str(S / "22_final_fit.py"))
    ctrl_mod = runpy.run_path(str(S / "17_controls_cv.py"))
    d = final_mod["dataset"]()
    assert len(d) == 24156 and d.flood.sum() == 136

    county_th = pd.read_csv(P / "thresholds_county.csv")
    ant_mm = float(county_th[county_th.antecedent == "median"].groupby("adcode").antecedent_mm.first().median())
    assert abs(ant_mm - 21.79025) < 1e-4

    # (A) Full-province C3 (Firth + FLIC) using exact 22_final_fit.py standardization (same as M)
    cols = ["lr_rain_max_3h", "lr_rain_prev_7d", "susc_mtn_tr", "susc_flat_tr", "log_pop2025"]
    x_raw = d[cols].to_numpy(dtype=float)
    mu = x_raw.mean(axis=0)
    sd = x_raw.std(axis=0)
    z = (x_raw - mu) / sd
    z_inter = z[:, 0] * z[:, 2]
    X = np.column_stack([z[:, 0], z[:, 1], z[:, 2], z[:, 3], z_inter, z[:, 4]])
    y = d.flood.to_numpy(dtype=float)

    _, beta_flic = ctrl_mod["firth_flic"](X, y)
    p_in = expit(beta_flic[0] + X @ beta_flic[1:])
    assert abs(p_in.mean() - y.mean()) < 1e-6

    # C3 threshold at p*=0.02, ant=ant_mm:
    # (i) Static covariates at 183-county median
    static_183 = d.drop_duplicates("adcode")[["adcode", "susc_mtn_tr", "susc_flat_tr", "log_pop2025"]]
    assert len(static_183) == 183
    z_ant = (np.log1p(ant_mm) - mu[1]) / sd[1]
    med_susc_mtn = (static_183.susc_mtn_tr.median() - mu[2]) / sd[2]
    med_susc_flat = (static_183.susc_flat_tr.median() - mu[3]) / sd[3]
    med_log_pop = (static_183.log_pop2025.median() - mu[4]) / sd[4]

    def c3_prob_median(r_mm):
        z_r = (np.log1p(r_mm) - mu[0]) / sd[0]
        eta = (
            beta_flic[0]
            + beta_flic[1] * z_r
            + beta_flic[2] * z_ant
            + beta_flic[3] * med_susc_mtn
            + beta_flic[4] * med_susc_flat
            + beta_flic[5] * (z_r * med_susc_mtn)
            + beta_flic[6] * med_log_pop
        )
        return float(expit(eta))

    # (ii) Empirical marginal average over all 183 counties' actual static covariates
    z_mtn_all = (static_183.susc_mtn_tr.to_numpy() - mu[2]) / sd[2]
    z_flat_all = (static_183.susc_flat_tr.to_numpy() - mu[3]) / sd[3]
    z_pop_all = (static_183.log_pop2025.to_numpy() - mu[4]) / sd[4]

    def c3_prob_marginal183(r_mm):
        z_r = (np.log1p(r_mm) - mu[0]) / sd[0]
        eta = (
            beta_flic[0]
            + beta_flic[1] * z_r
            + beta_flic[2] * z_ant
            + beta_flic[3] * z_mtn_all
            + beta_flic[4] * z_flat_all
            + beta_flic[5] * (z_r * z_mtn_all)
            + beta_flic[6] * z_pop_all
        )
        return float(expit(eta).mean())

    c3_th_median = {p: float(brentq(lambda r: c3_prob_median(r) - p, 0.0, 200.0)) for p in [0.01, 0.02, 0.05]}
    c3_th_marg = {p: float(brentq(lambda r: c3_prob_marginal183(r) - p, 0.0, 200.0)) for p in [0.01, 0.02, 0.05]}

    # Bootstrap 90% CI for C3 (county cluster bootstrap, 500 reps, seed=42)
    # Use county-level resampling to quantify uncertainty for C3 threshold
    rng = np.random.default_rng(42)
    county_ids = np.sort(d.adcode.unique())
    by_county_idx = {c: np.where(d.adcode.to_numpy() == c)[0] for c in county_ids}
    c3_boot_med, c3_boot_marg = [], []
    for _ in range(300):
        samp_c = rng.choice(county_ids, size=len(county_ids), replace=True)
        idx = np.concatenate([by_county_idx[c] for c in samp_c])
        if y[idx].sum() < 5:
            continue
        try:
            _, b_s = ctrl_mod["firth_flic"](X[idx], y[idx])
        except Exception:
            continue
        def pm_s(r):
            zr = (np.log1p(r) - mu[0]) / sd[0]
            return float(expit(b_s[0] + b_s[1]*zr + b_s[2]*z_ant + b_s[3]*med_susc_mtn + b_s[4]*med_susc_flat + b_s[5]*zr*med_susc_mtn + b_s[6]*med_log_pop))
        def pg_s(r):
            zr = (np.log1p(r) - mu[0]) / sd[0]
            return float(expit(b_s[0] + b_s[1]*zr + b_s[2]*z_ant + b_s[3]*z_mtn_all + b_s[4]*z_flat_all + b_s[5]*zr*z_mtn_all + b_s[6]*z_pop_all).mean())
        if pm_s(0.0) <= 0.02 <= pm_s(200.0):
            c3_boot_med.append(float(brentq(lambda r: pm_s(r) - 0.02, 0.0, 200.0)))
        if pg_s(0.0) <= 0.02 <= pg_s(200.0):
            c3_boot_marg.append(float(brentq(lambda r: pg_s(r) - 0.02, 0.0, 200.0)))

    # (B) C2 recalibration-in-the-large
    with xr.open_datatree(OUT / "posterior_final_C2.nc", engine="h5netcdf") as f:
        draws = final_mod["bayes"]["posterior_arrays"](f)
        names = f.attrs["scaler_columns"].split(",")
        sc = dict(zip(names, zip(f.attrs["scaler_mean"], f.attrs["scaler_scale"])))
    rain_mu, rain_sd = sc["lr_rain_max_3h"]
    ant_mu, ant_sd = sc["lr_rain_prev_7d"]
    nodes, weights = np.polynomial.hermite.hermgauss(20)
    weights /= np.sqrt(np.pi)
    noise = np.sqrt(2.0) * np.hypot(draws["sigma_city"], draws["sigma_county"])[:, None] * nodes
    slope = draws["beta"][:, 0] / rain_sd
    intercept_base = draws["alpha"] + draws["beta"][:, 1] * (np.log1p(ant_mm) - ant_mu) / ant_sd - slope * rain_mu

    # First verify baseline C2 2% threshold == 5.035857 [3.046298, 7.070615]
    def solve_c2_marginal(delta_logit_p=0.0, delta_eta=0.0, target=0.02):
        # If shifting logit(p_marg) by delta_logit_p: solve expit(logit(p_marg(r)) + delta_logit_p) = target
        # Equivalently: p_marg(r) = expit(logit(target) - delta_logit_p)
        eff_target = float(expit(logit(target) - delta_logit_p))
        lo = np.zeros_like(intercept_base)
        hi = np.full_like(intercept_base, np.log1p(200.0))
        for _ in range(43):
            mid = (lo + hi) / 2.0
            eta = intercept_base + delta_eta + slope * mid
            pm = expit(eta[:, None] + noise) @ weights
            below = pm < eff_target
            lo = np.where(below, mid, lo)
            hi = np.where(below, hi, mid)
        r = np.expm1((lo + hi) / 2.0)
        q = np.quantile(r, [0.05, 0.5, 0.95])
        return {"p05": float(q[0]), "median": float(q[1]), "p95": float(q[2])}

    base_check = solve_c2_marginal(0.0, 0.0, 0.02)
    assert abs(base_check["median"] - 5.035857) < 1e-4, base_check

    # (B1) Out-of-fold recalibration-in-the-large using LOCO (24,156 county-days, O/E = 0.722)
    loco = pd.read_csv(OUT / "loco_predictions.csv")
    delta_loco = offset_intercept(loco.flood.to_numpy(), logit(np.clip(loco.C2_marg.to_numpy(), 1e-12, 1 - 1e-12)))
    c2_recal_loco = solve_c2_marginal(delta_logit_p=delta_loco, target=0.02)

    # (B2) Out-of-fold recalibration-in-the-large using 20-fold CV (92,400 rows, O/E = 0.65)
    oof_c2 = pd.read_csv(OUT / "cv_oof_C2.csv")
    delta_cv = offset_intercept(oof_c2.flood.to_numpy(), logit(np.clip(oof_c2.p_marg.to_numpy(), 1e-12, 1 - 1e-12)))
    c2_recal_cv = solve_c2_marginal(delta_logit_p=delta_cv, target=0.02)

    # (B3) In-sample marginal prevalence alignment on all 24,156 county-days (using posterior mean marginal prob)
    # Compute C2 marginal probability for each of 24,156 county-days using posterior mean over draws
    x_c2 = np.column_stack([
        (d.lr_rain_max_3h.to_numpy() - rain_mu) / rain_sd,
        (d.lr_rain_prev_7d.to_numpy() - ant_mu) / ant_sd,
    ])
    p_marg_full = np.empty(len(d), dtype=float)
    for start in range(0, len(d), 512):
        sl = slice(start, start + 512)
        eta = draws["alpha"][:, None] + draws["beta"] @ x_c2[sl].T  # (4000, batch)
        # Integrate over noise per draw then average over draws
        acc = np.zeros(eta.shape[1], dtype=float)
        for node, w in zip(nodes, weights):
            acc += w * expit(eta + (node * np.sqrt(2.0) * np.hypot(draws["sigma_city"], draws["sigma_county"]))[:, None]).mean(axis=0)
        p_marg_full[sl] = acc
    oe_full_marg = float(y.sum() / p_marg_full.sum())
    delta_full = offset_intercept(y, logit(np.clip(p_marg_full, 1e-12, 1 - 1e-12)))
    c2_recal_full = solve_c2_marginal(delta_logit_p=delta_full, target=0.02)

    return {
        "ant_mm": ant_mm,
        "C2_base_check": base_check,
        "C3_full183_beta_flic": [float(v) for v in beta_flic],
        "C3_median_cov_threshold_mm": {str(k): v for k, v in c3_th_median.items()},
        "C3_marginal183_threshold_mm": {str(k): v for k, v in c3_th_marg.items()},
        "C3_p02_boot90_median_cov": [float(np.quantile(c3_boot_med, 0.05)), float(np.quantile(c3_boot_med, 0.95))],
        "C3_p02_boot90_marginal183": [float(np.quantile(c3_boot_marg, 0.05)), float(np.quantile(c3_boot_marg, 0.95))],
        "C2_recal_loco": {"delta_logit": delta_loco, "loco_oe": float(loco.flood.sum() / loco.C2_marg.sum()), **c2_recal_loco},
        "C2_recal_cv": {"delta_logit": delta_cv, "cv_oe": float(oof_c2.flood.sum() / oof_c2.p_marg.sum()), **c2_recal_cv},
        "C2_recal_full183_marg": {"delta_logit": delta_full, "full_marg_oe": oe_full_marg, **c2_recal_full},
    }


def calibration_bins_detail():
    d = pd.read_csv(OUT / "test_predictions.csv")
    out = {}
    for m, col in [("M", "M_marg"), ("C2", "C2_marg"), ("C3", "C3")]:
        bins = []
        for idx, (_, g) in enumerate(d.groupby(pd.qcut(d[col], 5), observed=True), 1):
            n = int(len(g))
            k = int(g.flood.sum())
            lo, hi = wilson_ci(k, n)
            bins.append({
                "bin": idx,
                "n": n,
                "events": k,
                "pred_mean": float(g[col].mean()),
                "obs_rate": float(k / n),
                "ci95_low": lo,
                "ci95_high": hi,
            })
        out[m] = bins
    return out


def auxiliary_models_detail():
    # Reporting bias collinearity on 140 training counties
    rb_mod = runpy.run_path(str(S / "12_reporting_bias_diag.py"))
    tr = pd.read_csv(P / "train_analysis.csv")
    cty = tr.drop_duplicates("adcode")[["adcode", "log_pop2025"]].copy()
    st = pd.read_csv(ROOT / "data/raw/gee/sichuan_county_static_indicators.csv")
    code_col = "adcode" if "adcode" in st.columns else "county_code"
    st = st.rename(columns={code_col: "adcode"})
    cty = cty.merge(st[["adcode", "ntl_sum"]], on="adcode", validate="one_to_one")
    cty["log1p_ntl_sum"] = np.log1p(cty["ntl_sum"])
    assert len(cty) == 140
    r_pearson = float(np.corrcoef(cty.log_pop2025, cty.log1p_ntl_sum)[0, 1])
    r_spearman = float(spearmanr(cty.log_pop2025, cty.log1p_ntl_sum).statistic)

    # Evacuation negative binomial posterior parameters
    evac = {}
    for kind in ["steep", "total"]:
        with np.load(OUT / f"evacuation_posterior_{kind}.npz") as z:
            def summ(arr):
                q = np.quantile(arr, [0.05, 0.5, 0.95])
                return {"mean": float(arr.mean()), "p05": float(q[0]), "median": float(q[1]), "p95": float(q[2])}
            evac[kind] = {
                "a": summ(z["a"]),
                "b_pop": summ(z["b"][:, 0]),
                "b_rain": summ(z["b"][:, 1]),
                "alpha": summ(z["alpha"]),
                "scaler_mean": [float(v) for v in z["mean"]],
                "scaler_sd": [float(v) for v in z["sd"]],
            }
    return {
        "reporting_bias_collinearity_140": {
            "pearson_r_logpop_log1pntl": r_pearson,
            "spearman_r_logpop_log1pntl": r_spearman,
        },
        "evacuation_posterior": evac,
    }


def zero_event_cities_detail():
    d = pd.read_csv(P / "model_table.csv")
    with xr.open_datatree(OUT / "posterior_final_C2.nc", engine="h5netcdf") as f:
        post = f.posterior.dataset.stack(s=("chain", "draw"))
        cities = list(f.posterior.city.values)
        u_city = post["u_city"].transpose("s", ...).values
    out = {}
    for cname, ccode in [("成都市", 510100), ("遂宁市", 510900), ("攀枝花市", 510400)]:
        sub = d[d.city_code == ccode]
        assert sub.flood.sum() == 0
        idx = cities.index(ccode)
        uc = u_city[:, idx]
        q = np.quantile(uc, [0.05, 0.5, 0.95])
        out[cname] = {
            "counties": int(sub.adcode.nunique()),
            "county_days": int(len(sub)),
            "rain_max_3h_mean": float(sub.rain_max_3h.mean()),
            "rain_max_3h_p95": float(sub.rain_max_3h.quantile(0.95)),
            "days_rain3h_ge5": int((sub.rain_max_3h >= 5.0).sum()),
            "days_rain3h_ge10": int((sub.rain_max_3h >= 10.0).sum()),
            "days_rain3h_ge5_per_county": float((sub.rain_max_3h >= 5.0).sum() / sub.adcode.nunique()),
            "u_city_median": float(q[1]),
            "u_city_ci90": [float(q[0]), float(q[2])],
        }
    return out


def county_area_maup():
    gdf = gpd.read_file(P / "boundaries/sichuan_counties.geojson")
    assert len(gdf) == 183
    # Albers equal area projection for Sichuan (same standard parallels as map scripts)
    albers = "+proj=aea +lat_1=27 +lat_2=33 +lat_0=30 +lon_0=103 +datum=WGS84 +units=m +no_defs"
    gdf["area_km2"] = gdf.to_crs(albers).geometry.area / 1e6
    gdf = gdf.sort_values("area_km2")
    smallest = gdf.head(5)[["name", "city_name", "area_km2"]].to_dict("records")
    largest = gdf.tail(5)[["name", "city_name", "area_km2"]].to_dict("records")
    q = gdf.area_km2.quantile([0.0, 0.25, 0.5, 0.75, 1.0])
    return {
        "n_counties": int(len(gdf)),
        "min_km2": float(q[0.0]),
        "q25_km2": float(q[0.25]),
        "median_km2": float(q[0.5]),
        "q75_km2": float(q[0.75]),
        "max_km2": float(q[1.0]),
        "max_min_ratio": float(q[1.0] / q[0.0]),
        "chengdu_median_km2": float(gdf[gdf.city_name == "成都市"].area_km2.median()),
        "ganzi_median_km2": float(gdf[gdf.city_name == "甘孜藏族自治州"].area_km2.median()),
        "smallest_5": smallest,
        "largest_5": largest,
    }


def main():
    results = {
        "test_subsets": test_subset_metrics(),
        "table8_county_rank": table8_county_rank(),
        "calibration_sensitivity": calibration_sensitivity_thresholds(),
        "calibration_bins": calibration_bins_detail(),
        "auxiliary_models": auxiliary_models_detail(),
        "zero_event_cities": zero_event_cities_detail(),
        "county_area_maup": county_area_maup(),
    }
    (OUT / "report_revision_supplements.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    lines = ["# 报告修订补充核验结果", ""]
    lines.append("## 1. 测试集分拆（甘孜 vs 其余四市州）")
    for k, v in results["test_subsets"].items():
        lines.append(f"- **{k}**（{v['counties']} 县，{v['county_days']} 县-日，{v['events']} 阳性，正例率 {v['prevalence']:.2%}）："
                     f"基准对数损失 {v['B0']['log_loss']:.4f}（O/E {v['B0']['oe']:.2f}）；"
                     f"C2 AUC {v['C2']['roc_auc']:.3f} [{v['C2']['roc_auc_ci'][0]:.2f}, {v['C2']['roc_auc_ci'][1]:.2f}]、"
                     f"对数损失 {v['C2']['log_loss']:.4f}（技能 {v['C2']['skill_log_loss']:.1%}）、O/E {v['C2']['oe']:.2f}；"
                     f"M AUC {v['M']['roc_auc']:.3f}、对数损失 {v['M']['log_loss']:.4f}（技能 {v['M']['skill_log_loss']:.1%}）、O/E {v['M']['oe']:.2f}；"
                     f"C3 AUC {v['C3']['roc_auc']:.3f}、对数损失 {v['C3']['log_loss']:.4f}（技能 {v['C3']['skill_log_loss']:.1%}）、O/E {v['C3']['oe']:.2f}。")

    t8 = results["table8_county_rank"]
    lines += ["", "## 2. 表 8 县级排序补齐（Spearman r）",
              f"- 20 折分组交叉验证：M={t8['cv_20fold_mean']['M']:.4f}，C2={t8['cv_20fold_mean']['C2']:.4f}，C3={t8['cv_20fold_mean']['C3']:.4f}，风险指数={t8['cv_20fold_mean']['R_mtn']:.4f}",
              f"- 一次性测试（43 县）：M={t8['test_43counties']['M']:.4f}，C2={t8['test_43counties']['C2']:.4f}，C3={t8['test_43counties']['C3']:.4f}（95% CI {t8['test_C3_ci95'][0]:.2f}–{t8['test_C3_ci95'][1]:.2f}），风险指数={t8['test_43counties']['R_mtn']:.4f}",
              f"- 逐州留出（183 县）：M={t8['loco_183counties']['M']:.4f}，C2={t8['loco_183counties']['C2']:.4f}，C3={t8['loco_183counties']['C3']:.4f}，风险指数={t8['loco_183counties']['R_mtn']:.4f}"]

    cs = results["calibration_sensitivity"]
    lines += ["", "## 3. 校准敏感性对照（p* = 2%，前期 21.8 mm）",
              f"- C2 原始边际核验：{cs['C2_base_check']['median']:.2f} [{cs['C2_base_check']['p05']:.2f}, {cs['C2_base_check']['p95']:.2f}] mm",
              f"- C3 全省 183 县（协变量取全省县中位数）：{cs['C3_median_cov_threshold_mm']['0.02']:.2f} [{cs['C3_p02_boot90_median_cov'][0]:.2f}, {cs['C3_p02_boot90_median_cov'][1]:.2f}] mm",
              f"- C3 全省 183 县（183 县静态特征经验边际）：{cs['C3_marginal183_threshold_mm']['0.02']:.2f} [{cs['C3_p02_boot90_marginal183'][0]:.2f}, {cs['C3_p02_boot90_marginal183'][1]:.2f}] mm",
              f"- C2 逐州留出截距再校准（LOCO O/E={cs['C2_recal_loco']['loco_oe']:.3f}, δ={cs['C2_recal_loco']['delta_logit']:.3f}）：{cs['C2_recal_loco']['median']:.2f} [{cs['C2_recal_loco']['p05']:.2f}, {cs['C2_recal_loco']['p95']:.2f}] mm",
              f"- C2 分组交叉验证截距再校准（CV O/E={cs['C2_recal_cv']['cv_oe']:.3f}, δ={cs['C2_recal_cv']['delta_logit']:.3f}）：{cs['C2_recal_cv']['median']:.2f} [{cs['C2_recal_cv']['p05']:.2f}, {cs['C2_recal_cv']['p95']:.2f}] mm",
              f"- C2 全省边际均率对齐（全样本边际 O/E={cs['C2_recal_full183_marg']['full_marg_oe']:.3f}, δ={cs['C2_recal_full183_marg']['delta_logit']:.3f}）：{cs['C2_recal_full183_marg']['median']:.2f} [{cs['C2_recal_full183_marg']['p05']:.2f}, {cs['C2_recal_full183_marg']['p95']:.2f}] mm"]

    lines += ["", "## 4. 测试集校准分箱（每组约 1,135 县-日）"]
    for m, bins in results["calibration_bins"].items():
        ev_str = "、".join(f"第{b['bin']}组 {b['events']}/{b['n']}（{b['obs_rate']:.2%}, 95%CI {b['ci95_low']:.2%}–{b['ci95_high']:.2%}）" for b in bins)
        lines.append(f"- {m}：{ev_str}")

    aux = results["auxiliary_models"]
    lines += ["", "## 5. 辅助模型细节",
              f"- 140 训练县 log_pop2025 与 log1p_ntl_sum：Pearson r = {aux['reporting_bias_collinearity_140']['pearson_r_logpop_log1pntl']:.3f}，Spearman r = {aux['reporting_bias_collinearity_140']['spearman_r_logpop_log1pntl']:.3f}",
              f"- 转移模型（陡坡人口口径）：a = {aux['evacuation_posterior']['steep']['a']['median']:.3f} [{aux['evacuation_posterior']['steep']['a']['p05']:.3f}, {aux['evacuation_posterior']['steep']['a']['p95']:.3f}]，"
              f"α = {aux['evacuation_posterior']['steep']['alpha']['median']:.3f} [{aux['evacuation_posterior']['steep']['alpha']['p05']:.3f}, {aux['evacuation_posterior']['steep']['alpha']['p95']:.3f}]",
              f"- 转移模型（全县人口口径）：a = {aux['evacuation_posterior']['total']['a']['median']:.3f} [{aux['evacuation_posterior']['total']['a']['p05']:.3f}, {aux['evacuation_posterior']['total']['a']['p95']:.3f}]，"
              f"α = {aux['evacuation_posterior']['total']['alpha']['median']:.3f} [{aux['evacuation_posterior']['total']['alpha']['p05']:.3f}, {aux['evacuation_posterior']['total']['alpha']['p95']:.3f}]"]

    lines += ["", "## 6. 零事件市州贝叶斯收缩对比"]
    for cname, v in results["zero_event_cities"].items():
        lines.append(f"- {cname}（{v['counties']} 县，{v['county_days']} 县-日）：3h 雨量 ≥5 mm 合计 {v['days_rain3h_ge5']} 县-日（县均 {v['days_rain3h_ge5_per_county']:.1f} 天），≥10 mm 合计 {v['days_rain3h_ge10']} 县-日；"
                     f"C2 市州截距 u_c 中位数 {v['u_city_median']:.2f} [{v['u_city_ci90'][0]:.2f}, {v['u_city_ci90'][1]:.2f}]")

    maup = results["county_area_maup"]
    lines += ["", "## 7. 县域面积分布（MAUP）",
              f"- 183 县面积范围：{maup['min_km2']:.1f}–{maup['max_km2']:,.1f} km²（最大/最小 = {maup['max_min_ratio']:.0f} 倍），中位数 {maup['median_km2']:,.1f} km²（Q1–Q3：{maup['q25_km2']:,.1f}–{maup['q75_km2']:,.1f} km²）。",
              f"- 成都市县域面积中位数 {maup['chengdu_median_km2']:,.1f} km²，甘孜州中位数 {maup['ganzi_median_km2']:,.1f} km²。",
              "- 最小 5 县：" + "、".join(f"{r['name']}({r['area_km2']:.1f} km²)" for r in maup["smallest_5"]),
              "- 最大 5 县：" + "、".join(f"{r['name']}({r['area_km2']:,.0f} km²)" for r in maup["largest_5"])]

    md = "\n".join(lines) + "\n"
    (OUT / "report_revision_supplements.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
