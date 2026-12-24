/**
 * 02_gee_rain_baseline.js
 * 四川省区县历史逐日降水（2016–2025），用于计算各县自己的"正常水平"与极端阈值
 * 运行环境：Google Earth Engine Code Editor
 *
 * 输出：每行 = 区县 × 北京时间自然日
 *   adcode, name, date_bjt, n_steps, precip_mm
 *   n_steps = 当天参与求和的小时数（完整日应为 24；不足 24 的在 Python 中标记为不完整日，不当作少雨）
 *
 * 与 01 使用同一数据集（GSMaP v8 业务版、雨量站校正波段），保证 2026 年与历史基准口径一致。
 * 分位数、年最大日雨量、暴雨日数等统计放到 Python 中计算，便于留痕和复核。
 */

// ======================= 参数 =======================
var START = '2016-01-01';     // 北京时间，含当日
var END   = '2026-01-01';     // 北京时间，不含当日
var SCALE = 1000;             // 统计尺度（米），与 01 一致
var SINGLE_TASK = true;       // true：1 个导出任务（约 183 × 3653 ≈ 67 万行）；超时或内存不足时改为 false，按年分批
var EXPORT_FOLDER = 'gee_sichuan_rain';

var ASSET_ID   = 'projects/你的项目ID/assets/sichuan_counties';   // ← 与 01 相同的区县边界 Asset
var CODE_FIELD = 'adcode';
var NAME_FIELD = 'name';

// ======================= 数据 =======================
var counties = ee.FeatureCollection(ASSET_ID);
print('区县数量（应为 183）', counties.size());

var col = ee.ImageCollection('JAXA/GPM_L3/GSMaP/v8/operational')
  .select(['hourlyPrecipRateGC'], ['precip_mm']);   // mm/h，1 小时时间步 → 数值即该小时降水量

// 检查历史时段是否有数据（若起点晚于 2016-01-01，把 Console 输出发给助手）
var hist = col.filterDate(ee.Date(START, 'Asia/Shanghai'), ee.Date(END, 'Asia/Shanghai'));
var rng = hist.reduceColumns(ee.Reducer.minMax(), ['system:time_start']);
print('目标时段内 GSMaP 实际数据范围（UTC）', ee.Date(rng.get('min')), ee.Date(rng.get('max')));
print('目标时段内小时影像数（满额约 87,672）', hist.size());

// ======================= 逐日统计 =======================
// 北京时间自然日：[当日 00:00, 次日 00:00)，按影像起始时间归日
// （若之后在 Python 中核实 GSMaP 时间标签为区间终点，需整体平移 1 小时重算，此处已在工作日志记录待核）
function dailyTable(t0, t1) {
  var nDays = t1.difference(t0, 'day').round();
  var days = ee.List.sequence(0, nDays.subtract(1));
  var imgs = ee.ImageCollection(days.map(function (d) {
    var ds = t0.advance(d, 'day');
    var c = col.filterDate(ds, ds.advance(1, 'day'));
    return c.sum().set({
      'system:time_start': ds.millis(),
      n_steps: c.size(),
      date_bjt: ds.format('YYYY-MM-dd', 'Asia/Shanghai')
    });
  })).filter(ee.Filter.gt('n_steps', 0));

  return imgs.map(function (img) {
    return img.reduceRegions({
      collection: counties, reducer: ee.Reducer.mean(), scale: SCALE, tileScale: 4
    }).map(function (f) {
      return ee.Feature(null, {
        adcode: f.get(CODE_FIELD), name: f.get(NAME_FIELD),
        date_bjt: img.get('date_bjt'), n_steps: img.get('n_steps'),
        precip_mm: f.get('mean')
      });
    });
  }).flatten();
}

// ======================= 导出 =======================
function yearChunks(start, end) {
  var out = [], s = start;
  while (s < end) {
    var next = (+s.slice(0, 4) + 1) + '-01-01';
    var e = next < end ? next : end;
    out.push([s, e]);
    s = e;
  }
  return out;
}

var parts = SINGLE_TASK ? [[START, END]] : yearChunks(START, END);
parts.forEach(function (p) {
  Export.table.toDrive({
    collection: dailyTable(ee.Date(p[0], 'Asia/Shanghai'), ee.Date(p[1], 'Asia/Shanghai')),
    description: 'GSMAP_daily_baseline_' + p[0].replace(/-/g, '') + '_' + p[1].replace(/-/g, ''),
    folder: EXPORT_FOLDER,
    fileFormat: 'CSV',
    selectors: ['adcode', 'name', 'date_bjt', 'n_steps', 'precip_mm']
  });
});
print('已生成导出任务数', parts.length, parts);
