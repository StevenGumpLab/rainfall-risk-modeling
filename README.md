# 县域降雨致灾风险建模与临界雨量估计

风险减量课程作业 · 2026 年汛期

本研究将四川 183 个县的逐小时降雨与灾情、险情记录按日对齐，用贝叶斯分层逻辑回归估计当天出现记录的概率，再反解给定概率对应的雨量。当天雨量可能包含事件发生后的降雨，结果仅用于回顾性分析。

**仓库仅提供源码和运行说明。** 重现原实验需要课程提供的 `events.csv`、同版本的县界和遥感输入。没有课程事件表时，可以完成边界和降雨等特征的构建，无法重现原标签、模型和阈值。不要将缺失的事件表替换为空表。

## 1. 环境

在解压后的项目根目录操作。以下为 macOS / Linux 命令，使用 Python 3.12 和 UTF-8。脚本依赖断言检查数据与分折，请勿启用 `-O`。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
```

## 2. 输入数据

**县界**　运行以下脚本下载四川省及 21 个市州的 DataV JSON，生成区县清单、GeoJSON 和 Earth Engine 用的 Shapefile 压缩包。若使用原始存档，请将 DataV 文件及相应的 `data/raw/manifest.csv` 放回原路径，跳过 00。新版区划可能与研究期不同，需核对县码及 183 县总数。

```bash
python scripts/00_download_boundaries.py
python scripts/00b_build_county_boundaries.py
```

**降雨、地形和人口**　将 `data/processed/boundaries/sichuan_counties_shp.zip` 上传为 Google Earth Engine 表资源。在 [GEE Code Editor](https://code.earthengine.google.com/) 中分别运行下列 JS，设置相同的 `ASSET_ID`，01 保持 `USE_ASSET = true`。导出 CSV 后存入 `data/raw/gee/`。若已有相应版本的导出表可直接使用。

| 脚本 | 数据 | Python 读取的文件名 |
| --- | --- | --- |
| 01 | GSMaP v8 站点校正小时雨量，UTC 2025-12-07 至 2026-10-31 | `sichuan_county_gsmap_hourly_20251207_20261101updata.csv` |
| 02 | 2016–2025 年北京时间逐日雨量 | `GSMAP_daily_baseline_20160101_20260101.csv` |
| 03 | 高程、坡度、HAND、土地覆盖、人口与夜间灯光 | `sichuan_county_static_indicators.csv` |
| 03d | WorldPop 2025 人口与陡坡邻近人口 | `sichuan_county_worldpop2025_buffer.csv` |

01 的下载文件需按表中名称补上 `updata` 后缀。若分批导出，先按时间合并并只保留一行表头。03c 为早期人口方案，主实验使用 03d。原始资料请保留原件并在 `data/raw/manifest.csv` 登记来源、时间、SHA-256 和用途。

**事件表**　将课程提供的原版 CSV 放到 `data/raw/events/course_baseline/events.csv`。脚本 07 使用 `event_id`、`county_code`、`county`、`city`、含时区的 `start_time` 及 [DAMAGE_COLS 中的损失字段](scripts/07_event_labels.py)。25、26 另需 `emergency_evacuated` 和 `emergency_relocated`。保留缺失值。北京时间 18 时及以后的记录归次日，按县和日期去重。主标签包括险情，严格损失标签用于敏感性分析。

## 3. 训练与测试

先运行以下步骤检查数据和对照模型，无需贝叶斯采样。

```bash
python scripts/03b_susceptibility_index.py
python scripts/04_rain_features.py
python scripts/05_rain_baseline_stats.py
python scripts/07_event_labels.py
python scripts/08_build_model_table.py
python scripts/11_risk_index.py
python scripts/15_cv_design.py
python scripts/16_window_selection.py
python scripts/17_controls_cv.py
```

原实验覆盖 2026 年 5 月 1 日至 9 月 9 日，共 24,156 个县日。训练集含 140 县、18,480 个县日、94 个阳性。德阳、绵阳、广元、资阳、甘孜五市州留出，共 43 县、5,676 个县日、42 个阳性。训练市州按四折重复五次分组验证。脚本 16 选中当天最大 3 小时雨量和此前 7 天累计雨量。可检查 `data/processed/cv_folds.csv` 和 `selected_window.json`。

随后运行分层模型交叉验证和全训练拟合。18 会根据首折耗时设置抽样量，完整运行可能需要数小时。检查 `outputs/model/bayes_cv.md`、`bayes_fit_full.md` 的收敛诊断并确认模型设定后，再冻结与测试。

```bash
python scripts/18_bayes_cv.py
python scripts/19_bayes_fit_full.py
python scripts/19b_freeze_training.py
python scripts/20_test_eval.py
```

19b 将本次训练代码、分折、选窗与后验保存到 `outputs/model/frozen_before_test/`，记录实际冻结时间和文件校验值。20 校验后输出 `test_predictions.csv` 和 `test_metrics.csv`。不要覆盖已有快照或利用测试结果调整模型。原测试集已经评估过，同一划分上的重复运行不能视为新盲测。

## 4. 阈值和补充实验

| 目标 | 依赖与运行顺序 |
| --- | --- |
| 训练阶段分县阈值 | 19b 后运行 36 → 37，打开 `outputs/四川183县临界雨量.html`。140 县为条件估计，43 个未见县共用新地区边际参考 |
| 全省阈值与决策曲线 | 20 后运行 21 → 22 → 23 → 24。全省重拟合阈值见 `data/processed/thresholds_county.csv` |
| 特征与样本诊断 | 08 后可运行 09、09b、12–14。09 的筛选结果仅供内部比较 |
| 转移与安置情景 | 21 后运行 25 → 26 |
| 稳健性、学习曲线和平均概率基准 | 24 后运行 27、28、30 |
| 零点筛查、召回率目标与古蔺逐时复盘 | 15 后运行 31、35，18 后运行 32 |
| 报告补充计算与绘图 | 完成上述实验后运行 38 → 29，另运行 map_03、map_04。29 需 GMT Earth Relief 的四川 15 弧秒高程文件 `data/raw/dem/earth_relief_15s_sichuan.nc`，字体需 Times New Roman 和一种中文宋体 |

本项目按原课程样本编写，部分脚本会核对具体统计量。数据版本、随机采样或计算环境变化可能造成差异，尤其是脚本 38 的原报告数值断言。若检查失败，请先核对输入和收敛情况。地图仅使用四川省内 DataV 边界。
