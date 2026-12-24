"""31 北京时间零点提前筛查回顾性模拟（分析计划变更 12，测试后计划外轻量分析）

输入
  data/processed/train_analysis.csv
      仅取原 140 个训练县、16 个训练市州、2026 年汛期日期（2026-05-01 至 2026-09-09，132 天）
      及按变更 1 处理的 flood 标签（94 个阳性县-日）；不读取原 5 个测试市州的标签。
  data/processed/boundaries/sichuan_county_list.csv
      仅用于将训练市州代码 city_code 映射为中文名称 city_name（读入后立即过滤至训练县）。
  data/raw/gee/sichuan_county_gsmap_hourly_20251207_20261101updata.csv
      脚本 04 最终采用的雨量站校正逐小时 GSMaP v8 面平均降雨原表；读入后立即过滤至 140 个训练县。

输出（outputs/model/midnight_screening/）
  summary.csv             总体筛查与同日同额均匀随机基准对照及覆盖/排除计数
  by_city.csv             16 个原训练市州分项计数与地区差异描述
  daily_counts.csv        逐日（132 天）可用数、关注名额、边界并列与期望命中明细
  county_day_scores.csv   逐县-日（18,480 行）得分、时间截断核验与关注权重明细
  report.md               简短中文结果、可核对计数与方法局限说明

口径与处理规则理由
  1. 发布时点 T 与时间截断：目标日 D 北京时间 00:00 为发布时点 T（对应前一日 16:00 UTC），
     结局为目标日 D（北京时间自然日）的 flood 标签。沿用脚本 04 口径，time_utc 为小时区间起点 t，
     表示 [t, t+1h)，北京时间 t_bjt = t_utc + 8h。固定单一无拟合得分为截止 T-6h 之前刚结束的
     连续 3 个完整小时累计雨量 [T-9h, T-6h)，即前一日北京时间 15:00、16:00、17:00 三个区间之和
     （最后一小时终点为前一日 18:00 BJT = T-6h）。6h 滞后是预留信息滞后的情景假设，而非经验证的
     产品发布时延；现有元数据无法核实历史实际到达时间或当时实时版本，故定性为“观测时间截断回顾性
     模拟”，不宣称实时可用。此外，变更 1 的统计时段移日（18 时后归次日）不等同于真实成灾时刻，
     不能声称所有真实灾害都发生在发布之后或具体提前几小时。
  2. 缺失值不补零：3 个小时中任一小时缺失或为 NaN，则该县-日得分记为缺失并从当日可用集合中排除，
     如实统计覆盖、排除县-日数与被排除阳性数，避免把缺测误作无雨。
  3. 每日最高 10% 与边界并列分摊：每日在 N_d 个可用训练县中分配关注名额 K_d = 0.10 * N_d。
     得分严格高于边界值 c 的县权重为 1；位于边界值 c 的并列县按等权分数权重
     (K_d - m_above) / m_tie 分摊剩余名额（不按标签或县代码人为择县），使当日关注总权重严格等于 K_d。
     因此命中数与漏掉数为期望计数，检出率分母为可用阳性数（同时列明计划总阳性 94 与被排除阳性）。
  4. 随机基准对照：每日采用完全相同的关注名额 K_d，在不看雨量的情况下均匀分配给当日 N_d 个可用县
     （每县权重 K_d / N_d = 0.10），计算期望命中、漏掉、检出率与关注组出险率，并计算相对提升。
  5. 固定无拟合规则：不重新训练、不做模型搜索、不用原概率模型对数损失比较原始雨量得分、
     不读取或分析原测试集。
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = ROOT / "data" / "processed" / "train_analysis.csv"
COUNTY_LIST_PATH = ROOT / "data" / "processed" / "boundaries" / "sichuan_county_list.csv"
HOURLY_PATH = ROOT / "data" / "raw" / "gee" / "sichuan_county_gsmap_hourly_20251207_20261101updata.csv"
OUT_DIR = ROOT / "outputs" / "model" / "midnight_screening"

TOP_FRAC = 0.10
LAG_HOURS = 6
WINDOW_HOURS = 3


def compute_lagged_3h_scores(
    hourly_df: pd.DataFrame,
    target_panel: pd.DataFrame,
    lag_hours: int = LAG_HOURS,
    window_hours: int = WINDOW_HOURS,
) -> pd.DataFrame:
    """按 [T - lag - window, T - lag) 计算每个目标县-日（T = date 00:00 BJT）的连续小时累计雨量。"""
    h = hourly_df[["adcode", "time_utc", "precip_mm"]].copy()
    h["t_utc"] = pd.to_datetime(h["time_utc"], utc=False)
    assert h["t_utc"].notna().all(), "存在无法解析的 time_utc"
    h["t_bjt_start"] = h["t_utc"] + pd.Timedelta(hours=8)
    h["t_bjt_end"] = h["t_bjt_start"] + pd.Timedelta(hours=1)
    assert not h.duplicated(["adcode", "t_bjt_start"]).any(), "小时数据存在重复 (adcode, t_bjt_start)"

    # 只保留非缺失小时，缺失绝不补零
    h_valid = h[h["precip_mm"].notna()].copy()
    assert (h_valid["precip_mm"] >= 0).all(), "小时降雨存在负值"

    # 目标日 T = D 00:00 BJT；窗口为 [T - 9h, T - 6h)，即前一日 15:00, 16:00, 17:00 为起点的小时区间
    start_hour_min = 24 - (lag_hours + window_hours)  # 15
    start_hour_max = 24 - lag_hours - 1               # 17
    allowed_hours = list(range(start_hour_min, start_hour_max + 1))

    in_win = h_valid[h_valid["t_bjt_start"].dt.hour.isin(allowed_hours)].copy()
    in_win["date"] = (in_win["t_bjt_start"].dt.normalize() + pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    in_win["T_bjt"] = pd.to_datetime(in_win["date"])
    in_win["win_start_bjt"] = in_win["T_bjt"] - pd.Timedelta(hours=lag_hours + window_hours)
    in_win["win_end_bjt"] = in_win["T_bjt"] - pd.Timedelta(hours=lag_hours)

    # 逐条输入小时区间再次断言不晚于 T - 6h 且不早于 T - 9h
    assert (in_win["t_bjt_start"] >= in_win["win_start_bjt"]).all()
    assert (in_win["t_bjt_end"] <= in_win["win_end_bjt"]).all()

    agg = (
        in_win.groupby(["adcode", "date"], as_index=False)
        .agg(
            n_valid_hours=("precip_mm", "count"),
            earliest_start_bjt=("t_bjt_start", "min"),
            latest_end_bjt=("t_bjt_end", "max"),
            raw_sum_mm=("precip_mm", "sum"),
        )
    )

    panel = target_panel.copy()
    panel["T_bjt"] = pd.to_datetime(panel["date"])
    merged = panel.merge(agg, on=["adcode", "date"], how="left")
    merged["n_valid_hours"] = merged["n_valid_hours"].fillna(0).astype(int)
    merged["available"] = merged["n_valid_hours"].eq(window_hours)
    merged["score_3h_mm"] = np.where(merged["available"], merged["raw_sum_mm"], np.nan)
    merged = merged.drop(columns=["raw_sum_mm"])

    # 逐行断言：凡使用了任何小时数据的行，最新使用区间终点不晚于 T - 6h；可用行严格等于 3 小时
    used = merged[merged["n_valid_hours"] > 0]
    assert (used["earliest_start_bjt"] >= used["T_bjt"] - pd.Timedelta(hours=lag_hours + window_hours)).all()
    assert (used["latest_end_bjt"] <= used["T_bjt"] - pd.Timedelta(hours=lag_hours)).all()
    avail = merged[merged["available"]]
    assert (avail["n_valid_hours"] == window_hours).all()
    assert (avail["latest_end_bjt"] == avail["T_bjt"] - pd.Timedelta(hours=lag_hours)).all()
    assert avail["score_3h_mm"].notna().all()
    assert (avail["score_3h_mm"] >= 0).all()
    assert merged.loc[~merged["available"], "score_3h_mm"].isna().all()
    return merged


def assign_daily_weights(panel_with_scores: pd.DataFrame, top_frac: float = TOP_FRAC) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按每日可用训练县的最高 10% 分配关注权重（边界并列按分数权重均摊），并计算同日同额均匀随机基准权重。"""
    df = panel_with_scores.copy()
    df["weight_screening"] = np.nan
    df["weight_random"] = np.nan

    daily_rows = []
    for date_str, g in df.groupby("date", sort=True):
        avail_idx = g.index[g["available"]].to_numpy()
        excl_idx = g.index[~g["available"]].to_numpy()
        n_avail = len(avail_idx)
        n_excl = len(excl_idx)
        pos_avail = int(g.loc[avail_idx, "flood"].sum())
        pos_excl = int(g.loc[excl_idx, "flood"].sum())

        assert n_avail > 0, f"{date_str} 无可用训练县"
        quota = top_frac * n_avail

        scores = g.loc[avail_idx, "score_3h_mm"].to_numpy(dtype=float)
        # 检查是否存在极微小的浮点近似相等（< 1e-12 但不相等）
        uniq_sorted = np.sort(np.unique(scores))[::-1]
        if len(uniq_sorted) > 1:
            diffs = np.abs(np.diff(uniq_sorted))
            assert (diffs > 1e-12).all(), f"{date_str} 存在 <1e-12 的近似并列差值，需核查浮点精度"

        # 确定边界分数 cutoff_score
        sorted_desc = np.sort(scores)[::-1]
        k_ceil = int(np.ceil(quota))
        # 当 quota 恰为整数时，第 k_ceil 个（1-based）即 index k_ceil-1；当非整数时，覆盖累计名额的位置也是 k_ceil-1
        cutoff = float(sorted_desc[k_ceil - 1])

        above_mask = scores > cutoff
        tie_mask = scores == cutoff
        m_above = int(above_mask.sum())
        m_tie = int(tie_mask.sum())
        rem_quota = quota - m_above
        assert 0.0 < rem_quota <= m_tie + 1e-12, (
            f"{date_str} 剩余名额异常: quota={quota}, m_above={m_above}, m_tie={m_tie}"
        )
        tie_weight = float(rem_quota / m_tie)
        assert 0.0 < tie_weight <= 1.0 + 1e-12

        w_screen = np.zeros(n_avail, dtype=float)
        w_screen[above_mask] = 1.0
        w_screen[tie_mask] = tie_weight

        w_rand = np.full(n_avail, quota / n_avail, dtype=float)

        assert np.isclose(w_screen.sum(), quota, atol=1e-10)
        assert np.isclose(w_rand.sum(), quota, atol=1e-10)
        assert (w_screen >= 0.0).all() and (w_screen <= 1.0 + 1e-12).all()

        df.loc[avail_idx, "weight_screening"] = w_screen
        df.loc[avail_idx, "weight_random"] = w_rand

        y_avail = g.loc[avail_idx, "flood"].to_numpy(dtype=float)
        hits_screen = float((w_screen * y_avail).sum())
        hits_rand = float((w_rand * y_avail).sum())

        daily_rows.append(
            {
                "date": date_str,
                "n_scheduled": len(g),
                "n_avail": n_avail,
                "n_excluded": n_excl,
                "quota": quota,
                "pos_total": int(g["flood"].sum()),
                "pos_avail": pos_avail,
                "pos_excluded": pos_excl,
                "cutoff_score_mm": cutoff,
                "n_above_cut": m_above,
                "n_tied_at_cut": m_tie,
                "tie_weight": tie_weight,
                "hits_screening": hits_screen,
                "hits_random": hits_rand,
            }
        )

    daily_df = pd.DataFrame(daily_rows)
    return df, daily_df


def run_synthetic_verification() -> None:
    """构造含午夜（00:00 BJT）与 UTC 跨日的小例，验证时间截断、缺失不补零与边界并列分摊。"""
    # 1. 午夜与 UTC 跨日时间截断小例
    # 目标日 D = 2026-07-01，发布时点 T = 2026-07-01 00:00 BJT = 2026-06-30 16:00 UTC
    # 合法窗口 [T-9h, T-6h) = 2026-06-30 15:00..18:00 BJT = 2026-06-30 07:00..10:00 UTC
    syn_hourly = pd.DataFrame(
        [
            # 县 1：完整 3 小时（1.5 + 2.5 + 3.0 = 7.0），外加窗口外高降雨干扰项（含 T-6h 起点、BJT 午夜、UTC 跨日）
            {"adcode": 900001, "time_utc": "2026-06-30 06:00", "precip_mm": 50.0},  # 14:00-15:00 BJT (太早)
            {"adcode": 900001, "time_utc": "2026-06-30 07:00", "precip_mm": 1.5},   # 15:00-16:00 BJT (计入)
            {"adcode": 900001, "time_utc": "2026-06-30 08:00", "precip_mm": 2.5},   # 16:00-17:00 BJT (计入)
            {"adcode": 900001, "time_utc": "2026-06-30 09:00", "precip_mm": 3.0},   # 17:00-18:00 BJT (计入, 终点=T-6h)
            {"adcode": 900001, "time_utc": "2026-06-30 10:00", "precip_mm": 99.0},  # 18:00-19:00 BJT (越界: 终点 T-5h)
            {"adcode": 900001, "time_utc": "2026-06-30 15:00", "precip_mm": 88.0},  # 23:00-00:00 BJT (越界: BJT 午夜前)
            {"adcode": 900001, "time_utc": "2026-06-30 16:00", "precip_mm": 77.0},  # 00:00-01:00 BJT (越界: 跨入 07-01 BJT, 仍为 06-30 UTC)
            {"adcode": 900001, "time_utc": "2026-07-01 00:00", "precip_mm": 66.0},  # 08:00-09:00 BJT (越界: UTC 跨日)
            # 县 2：中间 16:00 BJT (08:00 UTC) 缺失 (NaN)，必须被排除而非补零
            {"adcode": 900002, "time_utc": "2026-06-30 07:00", "precip_mm": 10.0},
            {"adcode": 900002, "time_utc": "2026-06-30 08:00", "precip_mm": np.nan},
            {"adcode": 900002, "time_utc": "2026-06-30 09:00", "precip_mm": 20.0},
            {"adcode": 900002, "time_utc": "2026-06-30 16:00", "precip_mm": 30.0},
        ]
    )
    syn_panel = pd.DataFrame(
        [
            {"adcode": 900001, "date": "2026-07-01", "flood": 1},
            {"adcode": 900002, "date": "2026-07-01", "flood": 0},
        ]
    )
    res = compute_lagged_3h_scores(syn_hourly, syn_panel)
    r1 = res.loc[res["adcode"] == 900001].iloc[0]
    r2 = res.loc[res["adcode"] == 900002].iloc[0]
    assert bool(r1["available"]) is True
    assert np.isclose(r1["score_3h_mm"], 7.0)
    assert r1["latest_end_bjt"] == pd.Timestamp("2026-06-30 18:00:00")
    assert r1["latest_end_bjt"] == r1["T_bjt"] - pd.Timedelta(hours=6)
    assert bool(r2["available"]) is False
    assert pd.isna(r2["score_3h_mm"])

    # 2. 边界并列与随机基准小例（10 县可用，名额 1.0；第 1 名 10mm 不可达？换 20 县名额 2.0：1 个 10mm，4 个 5mm 并列）
    syn_tie = pd.DataFrame(
        {
            "adcode": list(range(1, 21)),
            "date": ["2026-07-01"] * 20,
            "T_bjt": [pd.Timestamp("2026-07-01")] * 20,
            "n_valid_hours": [3] * 20,
            "available": [True] * 20,
            "score_3h_mm": [10.0] + [5.0] * 4 + [0.0] * 15,
            "flood": [1, 1, 0, 0, 0] + [1] + [0] * 14,
        }
    )
    w_df, d_df = assign_daily_weights(syn_tie, top_frac=0.10)
    assert np.isclose(d_df["quota"].iloc[0], 2.0)
    assert np.isclose(d_df["tie_weight"].iloc[0], 0.25)
    # 命中：10mm(1) * 1.0 + 5mm(1) * 0.25 = 1.25；随机：3 个阳性 * 0.1 = 0.30
    assert np.isclose(d_df["hits_screening"].iloc[0], 1.25)
    assert np.isclose(d_df["hits_random"].iloc[0], 0.30)
    assert np.isclose(w_df["weight_screening"].sum(), 2.0)
    assert np.isclose(w_df["weight_random"].sum(), 2.0)


def summarize_group(df: pd.DataFrame) -> dict:
    """对给定县-日切片计算可核对计数与相对随机基准指标。"""
    n_sched = len(df)
    avail = df[df["available"]]
    excl = df[~df["available"]]

    n_avail = len(avail)
    n_excl = len(excl)
    pos_total = int(df["flood"].sum())
    pos_avail = int(avail["flood"].sum())
    pos_excl = int(excl["flood"].sum())

    att_screen = float(avail["weight_screening"].sum())
    att_rand = float(avail["weight_random"].sum())
    hits_screen = float((avail["weight_screening"] * avail["flood"]).sum())
    hits_rand = float((avail["weight_random"] * avail["flood"]).sum())
    miss_screen = float(pos_avail - hits_screen)
    miss_rand = float(pos_avail - hits_rand)

    recall_screen = hits_screen / pos_avail if pos_avail > 0 else np.nan
    recall_rand = hits_rand / pos_avail if pos_avail > 0 else np.nan
    prec_screen = hits_screen / att_screen if att_screen > 0 else np.nan
    prec_rand = hits_rand / att_rand if att_rand > 0 else np.nan

    lift_ratio = hits_screen / hits_rand if hits_rand > 0 else np.nan
    lift_pct = (hits_screen / hits_rand - 1.0) * 100.0 if hits_rand > 0 else np.nan
    prec_lift_ratio = prec_screen / prec_rand if (pd.notna(prec_rand) and prec_rand > 0) else np.nan

    return {
        "n_counties": int(df["adcode"].nunique()),
        "n_scheduled": n_sched,
        "n_avail": n_avail,
        "coverage_rate": n_avail / n_sched if n_sched > 0 else np.nan,
        "n_excluded": n_excl,
        "pos_total": pos_total,
        "pos_avail": pos_avail,
        "pos_excluded": pos_excl,
        "attention_county_days_screening": att_screen,
        "attention_county_days_random": att_rand,
        "attention_share_of_avail": att_screen / n_avail if n_avail > 0 else np.nan,
        "hits_screening": hits_screen,
        "misses_screening": miss_screen,
        "recall_screening": recall_screen,
        "precision_screening": prec_screen,
        "hits_random": hits_rand,
        "misses_random": miss_rand,
        "recall_random": recall_rand,
        "precision_random": prec_rand,
        "lift_hits_ratio": lift_ratio,
        "lift_hits_pct": lift_pct,
        "lift_precision_ratio": prec_lift_ratio,
    }


def main():
    run_synthetic_verification()

    # 1. 仅读取训练分析表，获取原 140 训练县、汛期 132 天及变更 1 的 flood 标签
    train = pd.read_csv(
        TRAIN_PATH,
        usecols=["adcode", "name", "city_code", "date", "flood"],
        dtype={"adcode": int, "city_code": int, "flood": int},
    )
    assert len(train) == 18480
    assert train["adcode"].nunique() == 140
    assert train["city_code"].nunique() == 16
    assert train["date"].nunique() == 132
    assert train["date"].min() == "2026-05-01" and train["date"].max() == "2026-09-09"
    assert train["flood"].isin([0, 1]).all() and int(train["flood"].sum()) == 94
    assert not train.duplicated(["adcode", "date"]).any()

    train_adcodes = set(train["adcode"].unique())
    train_cities = set(train["city_code"].unique())

    # 读取市州中文名并立即过滤到 16 个训练市州
    clist = pd.read_csv(COUNTY_LIST_PATH, dtype={"adcode": int, "city_code": int})
    clist = clist[clist["adcode"].isin(train_adcodes)].copy()
    assert len(clist) == 140 and set(clist["city_code"]) == train_cities
    city_name_map = clist.drop_duplicates("city_code").set_index("city_code")["city_name"].to_dict()
    train["city_name"] = train["city_code"].map(city_name_map)
    assert train["city_name"].notna().all()

    # 2. 读取 04 最终采用的已登记小时雨量原表，并在读取后立即过滤至 140 个训练县
    hourly = pd.read_csv(HOURLY_PATH, usecols=["adcode", "time_utc", "precip_mm"], dtype={"adcode": int})
    hourly = hourly[hourly["adcode"].isin(train_adcodes)].copy()
    assert hourly["adcode"].nunique() == 140

    # 3. 计算 [T-9h, T-6h) 连续 3 小时累计雨量（内含逐行时间截断断言）
    scored = compute_lagged_3h_scores(hourly, train)

    # 4. 每日最高 10% 筛查（含边界并列分摊）与同日同额均匀随机基准
    scored, daily = assign_daily_weights(scored)

    # 5. 总体汇总与 16 市州分项
    overall = summarize_group(scored)
    # 独立校验日级汇总与总体汇总一致
    assert np.isclose(overall["attention_county_days_screening"], daily["quota"].sum())
    assert np.isclose(overall["attention_county_days_random"], daily["quota"].sum())
    assert np.isclose(overall["hits_screening"], daily["hits_screening"].sum())
    assert np.isclose(overall["hits_random"], daily["hits_random"].sum())
    assert overall["n_avail"] == int(daily["n_avail"].sum())
    assert overall["n_excluded"] == int(daily["n_excluded"].sum())
    assert overall["pos_avail"] == int(daily["pos_avail"].sum())
    assert overall["pos_excluded"] == int(daily["pos_excluded"].sum())

    summary_df = pd.DataFrame(
        [
            {
                "rule": "零点前滞后6h_3h累计雨量Top10%",
                "n_scheduled": overall["n_scheduled"],
                "n_avail": overall["n_avail"],
                "coverage_rate": overall["coverage_rate"],
                "n_excluded": overall["n_excluded"],
                "pos_total": overall["pos_total"],
                "pos_avail": overall["pos_avail"],
                "pos_excluded": overall["pos_excluded"],
                "attention_county_days": overall["attention_county_days_screening"],
                "expected_hits": overall["hits_screening"],
                "expected_misses": overall["misses_screening"],
                "recall": overall["recall_screening"],
                "attention_positive_rate": overall["precision_screening"],
                "lift_vs_random_ratio": overall["lift_hits_ratio"],
                "lift_vs_random_pct": overall["lift_hits_pct"],
            },
            {
                "rule": "同日同额均匀随机基准(不看雨量)",
                "n_scheduled": overall["n_scheduled"],
                "n_avail": overall["n_avail"],
                "coverage_rate": overall["coverage_rate"],
                "n_excluded": overall["n_excluded"],
                "pos_total": overall["pos_total"],
                "pos_avail": overall["pos_avail"],
                "pos_excluded": overall["pos_excluded"],
                "attention_county_days": overall["attention_county_days_random"],
                "expected_hits": overall["hits_random"],
                "expected_misses": overall["misses_random"],
                "recall": overall["recall_random"],
                "attention_positive_rate": overall["precision_random"],
                "lift_vs_random_ratio": 1.0,
                "lift_vs_random_pct": 0.0,
            },
        ]
    )

    city_rows = []
    for (city_code, city_name), g in scored.groupby(["city_code", "city_name"], sort=True):
        rec = {"city_code": int(city_code), "city_name": city_name}
        rec.update(summarize_group(g))
        city_rows.append(rec)
    by_city = pd.DataFrame(city_rows).sort_values(["pos_avail", "attention_county_days_screening"], ascending=[False, False])

    # 校验市州分项加和严格等于全省训练总体
    assert int(by_city["n_counties"].sum()) == overall["n_counties"]
    assert int(by_city["n_scheduled"].sum()) == overall["n_scheduled"]
    assert int(by_city["n_avail"].sum()) == overall["n_avail"]
    assert int(by_city["n_excluded"].sum()) == overall["n_excluded"]
    assert int(by_city["pos_avail"].sum()) == overall["pos_avail"]
    assert int(by_city["pos_excluded"].sum()) == overall["pos_excluded"]
    assert np.isclose(by_city["attention_county_days_screening"].sum(), overall["attention_county_days_screening"])
    assert np.isclose(by_city["hits_screening"].sum(), overall["hits_screening"])
    assert np.isclose(by_city["hits_random"].sum(), overall["hits_random"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(OUT_DIR / "summary.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    by_city.to_csv(OUT_DIR / "by_city.csv", index=False, encoding="utf-8-sig", float_format="%.6f")
    daily.to_csv(OUT_DIR / "daily_counts.csv", index=False, encoding="utf-8-sig", float_format="%.6f")

    scored_out = scored[
        [
            "adcode",
            "name",
            "city_code",
            "city_name",
            "date",
            "T_bjt",
            "earliest_start_bjt",
            "latest_end_bjt",
            "n_valid_hours",
            "available",
            "score_3h_mm",
            "flood",
            "weight_screening",
            "weight_random",
        ]
    ].sort_values(["date", "adcode"])
    scored_out.to_csv(OUT_DIR / "county_day_scores.csv", index=False, encoding="utf-8-sig", float_format="%.6f")

    # 统计边界并列天数及关注组日均最高/边界得分分布供说明
    n_tie_days = int((daily["n_tied_at_cut"] > 1).sum())
    n_zero_cut_days = int((daily["cutoff_score_mm"] == 0).sum())
    n_pos_days = int((daily["pos_avail"] > 0).sum())
    n_cities_covered = int((by_city["attention_county_days_screening"] > 0).sum())

    md_lines = [
        "# T17 北京时间零点提前筛查回顾性模拟（仅训练地区、单一无拟合规则）",
        "",
        "> 定位：测试之后的计划外轻量分析（`analysis_plan.md` 变更 12），仅检验“只知道截至目标日前一日截断窗口的已观测降雨时，每日有限核查名额能否比均匀随机覆盖更多出险记录”。本分析**不估计转移门槛**、不修改既有模型或报告、不读取原 5 个测试市州标签。",
        "",
        "## 1. 口径与时间截断核实",
        "",
        "- **研究范围**：仅取 `data/processed/train_analysis.csv` 的原 140 个训练县（16 个市州）、2026 年汛期 132 天（2026-05-01 至 2026-09-09），共 18,480 个计划县-日，按变更 1 处理的 `flood` 阳性共 94 个。",
        "- **小时降雨输入**：仅读取脚本 04 最终采用的已登记原表 `data/raw/gee/sichuan_county_gsmap_hourly_20251207_20261101updata.csv`（GSMaP v8 `hourlyPrecipRateGC`），读入后立即过滤至 140 个训练县。",
        "- **发布时点与固定得分**：目标日 $D$ 北京时间 00:00 为发布时点 $T$（对应前一日 16:00 UTC）。沿用脚本 04 约定，`time_utc` 为小时区间起点 $t$（表示 $[t, t+1\\text{h})$），$t_{\\text{BJT}} = t_{\\text{UTC}} + 8\\text{h}$。固定唯一得分为 $[T-9\\text{h}, T-6\\text{h})$ 连续 3 个完整小时累计雨量（前一日北京时间 15:00、16:00、17:00 三个区间之和，最后一小时在 $T-6\\text{h}$ 即前一日 18:00 结束）。",
        "- **时间假定与口径警示**：",
        "  1. 6 h 滞后是预留信息滞后的**情景假设**，不是经验证的产品发布时延；`manifest.csv` 与导出脚本中无历史实际到达时间或当时实时版本元数据，故本分析定性为**“观测时间截断回顾性模拟”**，不能宣称实时可用。",
        "  2. 变更 1 将 `start_time >= 18:00 BJT` 的记录统计归入次日，**统计时段移日 ≠ 真实成灾时刻**，不能声称所有真实灾害都发生在发布之后或具体提前几小时。",
        "  3. 固定无拟合规则无需重新训练，也不得用原概率模型的对数损失去比较原始雨量得分。",
        "- **代码自检**：已构造含北京时间午夜（00:00 BJT）与 UTC 跨日及缺失小时的合成小例通过测试，并对全部输出行逐行断言最新使用区间终点不晚于 $T-6\\text{h}$。",
        "",
        "## 2. 覆盖率与排除计数",
        "",
        f"- 计划训练县-日：{overall['n_scheduled']:,}（140 县 × 132 天），计划总阳性：{overall['pos_total']}",
        f"- 可用训练县-日（3 小时均非缺失）：**{overall['n_avail']:,}**（覆盖率 **{overall['coverage_rate']*100:.2f}%**）",
        f"- 排除县-日（缺失不补零）：**{overall['n_excluded']}**",
        f"- 可用阳性：**{overall['pos_avail']}**，被排除阳性：**{overall['pos_excluded']}**",
        "",
        "## 3. 总体筛查表现与均匀随机基准对照",
        "",
        "每日将得分最高的 **10%** 可用训练县列为关注（每日名额 $K_d = 0.10 \\times N_d$）。若边界处存在得分并列，按等权分数权重 $(K_d - m_{\\text{strict}}) / m_{\\text{tie}}$ 分摊剩余名额（不按标签或县代码择县），因此命中数与漏掉数为期望计数；检出率分母为可用阳性数"
        + (f"（{overall['pos_avail']}，等于计划总阳性 94）" if overall["pos_excluded"] == 0 else f"（{overall['pos_avail']}，另有 {overall['pos_excluded']} 个阳性被排除）")
        + "。",
        f"132 天中共有 {n_tie_days} 天在 10% 边界处发生并列（其中 {n_zero_cut_days} 天边界得分为 0.0 mm，系当日超过 90% 的县该 3 小时无雨），全期实际出现阳性的天数为 {n_pos_days} 天。",
        "",
        "| 策略 | 可用县-日 | 可用阳性 | 关注县-日 | 期望命中 | 期望漏掉 | 检出率 | 关注组出险率 | 相对随机基准提升 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        (
            f"| 零点前 $[T-9\\text{{h}}, T-6\\text{{h}})$ 累计雨量 Top 10% | "
            f"{overall['n_avail']:,} | {overall['pos_avail']} | {overall['attention_county_days_screening']:.2f} | "
            f"{overall['hits_screening']:.4f} | {overall['misses_screening']:.4f} | "
            f"{overall['recall_screening']*100:.2f}% | {overall['precision_screening']*100:.4f}% | "
            f"**{overall['lift_hits_ratio']:.3f}×**（+{overall['lift_hits_pct']:.2f}%） |"
        ),
        (
            f"| 同日同额均匀随机基准（不看雨量） | "
            f"{overall['n_avail']:,} | {overall['pos_avail']} | {overall['attention_county_days_random']:.2f} | "
            f"{overall['hits_random']:.4f} | {overall['misses_random']:.4f} | "
            f"{overall['recall_random']*100:.2f}% | {overall['precision_random']*100:.4f}% | "
            f"1.000×（基准） |"
        ),
        "",
        "## 4. 按 16 个原训练市州分项（地区差异描述）",
        "",
        f"全汛期 16 个原训练市州均有县被列入关注（覆盖 {n_cities_covered}/16 个市州；各市州受关注占比反映其前一日傍晚时段的降雨频次与强度分布）。",
        "",
        "| 市州 | 训练县数 | 可用县-日 | 可用阳性 | 被排除阳性 | 关注县-日 | 关注占本市州比例 | 筛查期望命中 | 筛查期望漏掉 | 筛查检出率 | 随机期望命中 | 相对随机提升 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for _, r in by_city.iterrows():
        rec_str = f"{r['recall_screening']*100:.2f}%" if pd.notna(r["recall_screening"]) else "—"
        lift_str = f"{r['lift_hits_ratio']:.2f}×" if pd.notna(r["lift_hits_ratio"]) else "—"
        md_lines.append(
            f"| {r['city_name']} | {int(r['n_counties'])} | {int(r['n_avail']):,} | {int(r['pos_avail'])} | "
            f"{int(r['pos_excluded'])} | {r['attention_county_days_screening']:.2f} | "
            f"{r['attention_share_of_avail']*100:.2f}% | {r['hits_screening']:.3f} | {r['misses_screening']:.3f} | "
            f"{rec_str} | {r['hits_random']:.3f} | {lift_str} |"
        )

    md_lines.extend(
        [
            "",
            "## 5. 可核对产出清单",
            "",
            "- `outputs/model/midnight_screening/summary.csv`：总体对照与覆盖/排除计数",
            "- `outputs/model/midnight_screening/by_city.csv`：16 个原训练市州分项结果",
            "- `outputs/model/midnight_screening/daily_counts.csv`：132 天逐日名额、边界并列与命中明细",
            "- `outputs/model/midnight_screening/county_day_scores.csv`：18,480 行逐县-日得分、截断时间与权重明细",
        ]
    )

    (OUT_DIR / "report.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(
        f"T17 完成：可用 {overall['n_avail']}/{overall['n_scheduled']}（排除 {overall['n_excluded']}），"
        f"可用阳性 {overall['pos_avail']}/{overall['pos_total']}（被排除阳性 {overall['pos_excluded']}）；"
        f"关注名额 {overall['attention_county_days_screening']:.2f}，"
        f"筛查命中 {overall['hits_screening']:.4f}（检出率 {overall['recall_screening']*100:.2f}%，关注组出险率 {overall['precision_screening']*100:.4f}%）"
        f" vs 随机基准 {overall['hits_random']:.4f}（{overall['recall_random']*100:.2f}%，{overall['precision_random']*100:.4f}%），"
        f"相对提升 {overall['lift_hits_ratio']:.4f}×（+{overall['lift_hits_pct']:.2f}%）。"
    )


if __name__ == "__main__":
    main()
