"""07 灾情事件表 → 县 × 日 标签

输入  data/raw/events/course_baseline/events.csv（课程下发，大模型从《2026年四川暴雨洪涝灾情 - 01.xlsx》抽取）
      data/processed/boundaries/sichuan_county_list.csv（183 县清单，用来核对区划代码）
输出  data/processed/events_county_day.csv：每个有灾情记录的“县-日”一行

清洗规则（worklog 2026-11-24）
  1. 去掉没有 county_code 的行、市级汇总行（代码以 00 结尾）。
     撤县设市后的新代码改回 DataV 用的代码（CODE_FIX），之后仍不在 183 县清单里的丢弃。
  2. 2026-11-24，分析计划变更 1：北京时间 start_time ≥18:00 归次日，
     因为晚间统计时段起点早于夜雨所在自然日。按 event_ids 顺序保留各记录原日期、小时及移日标记。
  3. 按 county_code + 日期去重；event_id 后六位不一定等于 county_code，不能用它去重。
  4. 标记“险情”：只有转移/避险人数，没有受灾人口、伤亡、房屋损坏、农作物或经济损失。
     县-日内只要有一条记录有实际损失，就算“灾情”（is_damage = 1）。
  5. 原表没有灾种字段，这里不分灾种。
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data" / "raw" / "events" / "course_baseline" / "events.csv"
COUNTIES = ROOT / "data" / "processed" / "boundaries" / "sichuan_county_list.csv"
OUT = ROOT / "data" / "processed" / "events_county_day.csv"

# 事件表用民政部新代码，DataV 边界仍用旧代码
SHIFT_HOUR = 18
CODE_FIX = {513402: 513425}   # 会理市（2021 年撤县设市）

DAMAGE_COLS = [
    "affected", "dead", "missing", "injured", "severely_injured",
    "collapsed_rooms", "collapsed_households", "severe_rooms", "severe_households",
    "general_rooms", "general_households", "crop_affected_ha", "crop_damaged_ha",
    "crop_destroyed_ha", "road_damage_km", "loss_amount",
]


def main():
    e = pd.read_csv(SRC)
    n0 = len(e)
    valid = set(pd.read_csv(COUNTIES)["adcode"].astype(int))

    e = e.dropna(subset=["county_code"]).copy()
    n_nocode = n0 - len(e)
    e["county_code"] = e["county_code"].astype(int)
    n_fixed = int(e["county_code"].isin(CODE_FIX).sum())
    e["county_code"] = e["county_code"].replace(CODE_FIX)
    n_city = int((e["county_code"] % 100 == 0).sum())
    e = e[e["county_code"] % 100 != 0]
    bad = e[~e["county_code"].isin(valid)]
    e = e[e["county_code"].isin(valid)]

    start = pd.to_datetime(e["start_time"], utc=True).dt.tz_convert("Asia/Shanghai")
    raw = start.dt.tz_localize(None).dt.normalize()
    e["start_hour_bjt"] = start.dt.hour
    e["date_shifted"] = start.dt.hour.ge(SHIFT_HOUR).astype(int)
    adjusted = raw + pd.to_timedelta(e["date_shifted"], unit="D")
    delta = (adjusted - raw).dt.days
    assert delta.isin([0, 1]).all() and delta.eq(e["date_shifted"]).all()
    assert e.loc[e.date_shifted.eq(1), "start_hour_bjt"].ge(SHIFT_HOUR).all()
    e["date_raw"] = raw.dt.strftime("%Y-%m-%d")
    e["date"] = adjusted.dt.strftime("%Y-%m-%d")
    def join_records(series):
        return ";".join(series.astype(str))

    dmg = [c for c in DAMAGE_COLS if c in e.columns]
    e["has_damage"] = e[dmg].fillna(0).gt(0).any(axis=1)

    out = (e.groupby(["county_code", "date"])
             .agg(county=("county", "first"), city=("city", "first"),
                  n_records=("event_id", "size"),
                  is_damage=("has_damage", "max"),
                  date_raw=("date_raw", join_records),
                  start_hour_bjt=("start_hour_bjt", join_records),
                  date_shifted=("date_shifted", join_records),
                  event_ids=("event_id", join_records))
             .reset_index().rename(columns={"county_code": "adcode"}))
    out["is_damage"] = out["is_damage"].astype(int)

    assert not out.duplicated(["adcode", "date"]).any()
    assert out.n_records.sum() == len(e)
    out.to_csv(OUT, index=False, encoding="utf-8-sig")

    print(f"原始 {n0} 行：无代码 {n_nocode}，市级汇总 {n_city}，改回 DataV 代码 {n_fixed}，"
          f"代码不在 183 县清单 {len(bad)}")
    print(f"移日 {e.date_shifted.sum()} 条；原日期去重 {len(e.drop_duplicates(['county_code', 'date_raw']))} 县日；调整后去重 {len(out)} 县日")
    print(f"县级记录 {len(e)} 条 → 县-日 {len(out)} 个，涉及 {out['adcode'].nunique()} 个县，"
          f"{out['date'].min()} 至 {out['date'].max()}")
    print(f"其中灾情 {out['is_damage'].sum()} 个，只有险情 {(out['is_damage'] == 0).sum()} 个；"
          f"同县同日多条记录 {(out['n_records'] > 1).sum()} 个")
    print(f"输出 {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
