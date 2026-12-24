#!/usr/bin/env python3
"""
00_download_boundaries.py
从阿里云 DataV.GeoAtlas 下载四川省及 21 个市州的区县边界原始 JSON。

- 省级: https://geo.datav.aliyun.com/areas_v3/bound/510000_full.json
  取 level == "city" 的要素得到市州 adcode
- 市级: https://geo.datav.aliyun.com/areas_v3/bound/{市州adcode}_full.json
- 原始 JSON 原样（逐字节）保存到 data/raw/boundaries/datav/
- 每下载一个文件，向 data/raw/manifest.csv 追加一行:
  file, source, url, downloaded_at_utc, sha256, note
- 请求间隔 0.5 秒
- 不覆盖已有原始文件: 同名文件已存在时，新文件加 UTC 时间戳后缀另存

用法:  python scripts/00_download_boundaries.py
"""
import csv
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw" / "boundaries" / "datav"
MANIFEST = ROOT / "data" / "raw" / "manifest.csv"
BASE_URL = "https://geo.datav.aliyun.com/areas_v3/bound/{code}_full.json"
SOURCE = "阿里云 DataV.GeoAtlas (areas_v3)"
PROVINCE_CODE = 510000
SLEEP_SEC = 0.5
HEADERS = {"User-Agent": "Mozilla/5.0 (course-project boundary downloader)"}
MANIFEST_FIELDS = ["file", "source", "url", "downloaded_at_utc", "sha256", "note"]


def utc_now():
    return datetime.now(timezone.utc)


def append_manifest(row):
    new = not MANIFEST.exists()
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        if new:
            w.writeheader()
        w.writerow(row)


def download(code, note):
    """下载一个 {code}_full.json，原样保存并登记 manifest，返回解析后的 JSON。"""
    url = BASE_URL.format(code=code)
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    content = resp.content
    ts = utc_now()
    data = json.loads(content.decode("utf-8"))  # 先确认是合法 JSON 再落盘

    target = RAW_DIR / f"{code}_full.json"
    if target.exists():  # 不覆盖已有原始文件
        target = RAW_DIR / f"{code}_full_{ts.strftime('%Y%m%dT%H%M%SZ')}.json"
    target.write_bytes(content)

    append_manifest({
        "file": target.relative_to(ROOT).as_posix(),
        "source": SOURCE,
        "url": url,
        "downloaded_at_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sha256": hashlib.sha256(content).hexdigest(),
        "note": note,
    })
    print(f"  saved {target.name}  ({len(content):,} bytes)")
    return data


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print(f"[1] 省级: {PROVINCE_CODE}")
    prov = download(PROVINCE_CODE, "四川省 full（市州级要素）")
    cities = [
        (f["properties"]["adcode"], f["properties"]["name"])
        for f in prov["features"]
        if f["properties"].get("level") == "city"
    ]
    print(f"    市州数量: {len(cities)}")
    if len(cities) != 21:
        print(f"    警告: 市州数量不是 21（实际 {len(cities)}）")

    print("[2] 市州级")
    for i, (code, name) in enumerate(cities, 1):
        time.sleep(SLEEP_SEC)
        print(f"  ({i:02d}/{len(cities)}) {code} {name}")
        download(code, f"{name} full（区县级要素）")

    print("下载完成。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
