/**
 * 01_gee_sichuan_rain.js  —— 在 GEE Code Editor 中运行（不是 Python）
 *
 * 用 GSMaP 小时降水（JAXA/GPM_L3/GSMaP/v8/operational, hourlyPrecipRateGC, mm/hr，雨量站校正）
 * 按四川 183 个区县求面平均，导出长表 CSV 到 Google Drive：
 *   adcode, name, time_utc, precip_mm
 *
 * 与 02_gee_rain_baseline.js 使用同一雨量站校正波段（hourlyPrecipRateGC），已按实际导出文件
 * data/raw/gee/sichuan_county_gsmap_hourly_20251207_20261101updata.csv（UTC 2025-12-07 00:00
 * 至 2026-10-31 23:00，1,444,968 行，SHA256 0fabde05...）同步波段与时段。
 *
 * 面平均用 ee.Reducer.mean()，在 GSMaP 原生 0.1° 分辨率下按像元覆盖比例加权，
 * 因此比单个像元还小的城区区县也能得到数值。
 */

// ===================== 配置 =====================
var USE_ASSET   = true;          // true: 使用上传的区县边界 Asset；false: 使用 FAO GAUL 二级行政区（仅供测试）
// ⚠ 上传 sichuan_counties_shp.zip 后，必须把下面的占位符换成 Asset 的真实路径
//   （Assets 面板中点击该资产 → 复制 Table ID，例如 projects/xxx/assets/sichuan_counties）
var ASSET_ID    = 'projects/你的项目ID/assets/sichuan_counties';
var CODE_FIELD  = 'adcode';      // 区县代码字段
var NAME_FIELD  = 'name';        // 区县名称字段

var START_DATE  = '2025-12-07';  // 含（UTC）；对应 2025-12-07 00:00 UTC 起
var END_DATE    = '2026-11-01';  // 不含（UTC）；对应至 2026-10-31 23:00 UTC，共 7,896 小时（×183 县 = 1,444,968 行）

var SINGLE_TASK   = true;        // true: 整个时段只生成 1 个导出任务；false: 按月拆分为多个任务
var EXPORT_FOLDER = 'GEE_sichuan_rain';
var FILE_PREFIX   = 'sichuan_county_gsmap_hourly';
var SCALE         = 11132;       // GSMaP 原生分辨率 0.1° ≈ 11.1 km

// ===================== 区县边界 =====================
var counties;
if (USE_ASSET) {
  counties = ee.FeatureCollection(ASSET_ID);
} else {
  counties = ee.FeatureCollection('FAO/GAUL/2015/level2')
    .filter(ee.Filter.eq('ADM1_NAME', 'Sichuan Sheng'))
    .map(function (f) {
      return f.set(CODE_FIELD, f.get('ADM2_CODE'), NAME_FIELD, f.get('ADM2_NAME'));
    });
}
counties = counties.select([CODE_FIELD, NAME_FIELD]);

print('区县数量（应为 183）:', counties.size());
print('示例要素:', counties.limit(3));
Map.centerObject(counties, 6);
Map.addLayer(counties, {color: 'blue'}, 'counties');

// ===================== GSMaP =====================
var gsmap = ee.ImageCollection('JAXA/GPM_L3/GSMaP/v8/operational')
  .select('hourlyPrecipRateGC');

print('时段内小时影像数:', gsmap.filterDate(START_DATE, END_DATE).size());

// 对某一时段内的每小时影像做区县面平均，返回无几何的长表
function zonalTable(start, end) {
  var col = gsmap.filterDate(start, end);
  return col.map(function (img) {
    var t = img.date().format('YYYY-MM-dd HH:mm', 'UTC');
    return img.reduceRegions({
      collection: counties,
      reducer: ee.Reducer.mean().setOutputs(['precip_mm']),
      scale: SCALE,
      tileScale: 4
    }).map(function (f) {
      return ee.Feature(null, {
        adcode: f.get(CODE_FIELD),
        name: f.get(NAME_FIELD),
        time_utc: t,
        precip_mm: f.get('precip_mm')
      });
    });
  }).flatten();
}

var SELECTORS = ['adcode', 'name', 'time_utc', 'precip_mm'];

// ===================== 导出 =====================
if (SINGLE_TASK) {
  Export.table.toDrive({
    collection: zonalTable(START_DATE, END_DATE),
    description: FILE_PREFIX + '_' + START_DATE.replace(/-/g, '') + '_' + END_DATE.replace(/-/g, ''),
    folder: EXPORT_FOLDER,
    fileNamePrefix: FILE_PREFIX + '_' + START_DATE.replace(/-/g, '') + '_' + END_DATE.replace(/-/g, ''),
    fileFormat: 'CSV',
    selectors: SELECTORS
  });
  print('已生成 1 个导出任务，请到 Tasks 面板点击 RUN。');
} else {
  // 按月拆分（客户端循环生成多个任务）
  var s = new Date(START_DATE + 'T00:00:00Z');
  var e = new Date(END_DATE + 'T00:00:00Z');
  var n = 0;
  while (s < e) {
    var next = new Date(Date.UTC(s.getUTCFullYear(), s.getUTCMonth() + 1, 1));
    if (next > e) next = e;
    var a = s.toISOString().slice(0, 10);
    var b = next.toISOString().slice(0, 10);
    var tag = a.slice(0, 7).replace('-', '');
    Export.table.toDrive({
      collection: zonalTable(a, b),
      description: FILE_PREFIX + '_' + tag,
      folder: EXPORT_FOLDER,
      fileNamePrefix: FILE_PREFIX + '_' + tag,
      fileFormat: 'CSV',
      selectors: SELECTORS
    });
    n += 1;
    s = next;
  }
  print('已生成按月导出任务数:', n);
}
