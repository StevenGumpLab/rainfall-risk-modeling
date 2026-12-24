#!/usr/bin/env python3
"""
00b_build_county_boundaries.py
读取 00_download_boundaries.py 下载的原始 JSON，核验并输出四川区县边界。

输入: data/raw/manifest.csv 中每个 DataV 边界 URL 最新一次下载的文件。
清单也登记了降雨及事件资料，只解析 DataV 目录，并兼容带 BOM 的表头。
处理:
  - 市州清单取自省级 510000_full.json (level == "city")
  - 每个市州文件只保留 level == "district" 的要素
  - 字段: adcode, name, city_code, city_name
核验:
  - 区县总数是否为 183（不是则打印各市州数量并退出，不生成输出）
  - adcode 是否重复
  - 几何是否有效，无效的用 buffer(0) 修复
输出 (data/processed/boundaries/):
  - sichuan_counties.geojson   (EPSG:4326)
  - sichuan_county_list.csv    (utf-8-sig, 无几何)
  - sichuan_counties_shp.zip   (Shapefile, UTF-8 + .cpg，字段名 ≤ 10 字符)

用法:  python scripts/00b_build_county_boundaries.py
"""
import csv
import json
import sys
import zipfile
from pathlib import Path

import geopandas as gpd
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "raw" / "manifest.csv"
OUT_DIR = ROOT / "data" / "processed" / "boundaries"
PROVINCE_CODE = 510000
EXPECTED_COUNTIES = 183
FIELDS = ["adcode", "name", "city_code", "city_name"]


def latest_files():
    """{adcode: Path}，同一 URL 多次下载时取最新一次。"""
    latest = {}
    with MANIFEST.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if not row["file"].startswith("data/raw/boundaries/datav/"):
                continue
            code = int(row["url"].rsplit("/", 1)[-1].split("_")[0])
            if code not in latest or row["downloaded_at_utc"] >= latest[code][0]:
                latest[code] = (row["downloaded_at_utc"], ROOT / row["file"])
    return {k: v[1] for k, v in latest.items()}


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    files = latest_files()
    prov = load(files[PROVINCE_CODE])
    cities = [
        (f["properties"]["adcode"], f["properties"]["name"])
        for f in prov["features"]
        if f["properties"].get("level") == "city"
    ]
    print(f"市州数量: {len(cities)}")

    parts = []
    for code, cname in cities:
        gj = load(files[code])
        feats = [f for f in gj["features"] if f["properties"].get("level") == "district"]
        g = gpd.GeoDataFrame.from_features(feats, crs="EPSG:4326")
        g["city_code"] = code
        g["city_name"] = cname
        parts.append(g[["adcode", "name", "city_code", "city_name", "geometry"]])
    gdf = gpd.GeoDataFrame(pd.concat(parts, ignore_index=True), crs="EPSG:4326")
    gdf["adcode"] = gdf["adcode"].astype("int32")
    gdf["city_code"] = gdf["city_code"].astype("int32")

    # ---- 核验 ----
    counts = gdf.groupby(["city_code", "city_name"]).size().rename("n").reset_index()
    print("\n各市州区县数量:")
    for _, r in counts.iterrows():
        print(f"  {r.city_code} {r.city_name:<12} {r.n:>3}")
    total = len(gdf)
    print(f"\n区县总数: {total}")

    dup = gdf[gdf["adcode"].duplicated(keep=False)]
    print(f"adcode 重复: {len(dup)} 条")
    if len(dup):
        print(dup[["adcode", "name", "city_name"]].to_string(index=False))

    invalid = ~gdf.geometry.is_valid
    n_invalid = int(invalid.sum())
    print(f"无效几何: {n_invalid} 个")
    if n_invalid:
        print("  " + ", ".join(gdf.loc[invalid, "name"]))
        gdf.loc[invalid, "geometry"] = gdf.loc[invalid, "geometry"].buffer(0)
        still = int((~gdf.geometry.is_valid).sum())
        print(f"  buffer(0) 修复后仍无效: {still} 个")
    empty = int(gdf.geometry.is_empty.sum())
    print(f"空几何: {empty} 个")

    if total != EXPECTED_COUNTIES:
        print(f"\n区县总数 {total} ≠ {EXPECTED_COUNTIES}，停止，不生成输出文件。")
        return 1
    if len(dup) or empty:
        print("\n存在重复 adcode 或空几何，停止，不生成输出文件。")
        return 1

    # ---- 输出 ----
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    gdf = gdf.sort_values("adcode").reset_index(drop=True)

    geojson = OUT_DIR / "sichuan_counties.geojson"
    gdf.to_file(geojson, driver="GeoJSON", engine="pyogrio")

    csv_path = OUT_DIR / "sichuan_county_list.csv"
    gdf[FIELDS].to_csv(csv_path, index=False, encoding="utf-8-sig")

    shp_dir = OUT_DIR / "sichuan_counties_shp"
    shp_dir.mkdir(exist_ok=True)
    shp = shp_dir / "sichuan_counties.shp"
    assert all(len(c) <= 10 for c in FIELDS)
    gdf.to_file(shp, driver="ESRI Shapefile", engine="pyogrio", encoding="UTF-8")
    cpg = shp.with_suffix(".cpg")
    if not cpg.exists() or cpg.read_text().strip().upper() not in ("UTF-8", "UTF8"):
        cpg.write_text("UTF-8")

    zip_path = OUT_DIR / "sichuan_counties_shp.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for ext in (".shp", ".shx", ".dbf", ".prj", ".cpg"):
            p = shp.with_suffix(ext)
            z.write(p, arcname=p.name)

    # 回读检查中文名
    back = gpd.read_file(f"zip://{zip_path}", engine="pyogrio")
    print(f"\nzip 回读: {len(back)} 个要素, 字段 {list(back.columns)}, 示例 {back['name'].head(3).tolist()}")
    print("\n输出文件:")
    for p in (geojson, csv_path, zip_path):
        print(f"  {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
