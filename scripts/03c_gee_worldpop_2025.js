/**
 * 03c  WorldPop R2025A（2025 年）→ 183 县人口暴露指标
 * 在 Google Earth Engine Code Editor 里运行，不要转成 Python。
 *
 * 用途：把暴露分量的人口从 03 里的 WorldPop 2020（旧版 WorldPop/GP/100m/pop）
 *       换成 R2025A v1 的 2025 年（受约束估计：人口只分到有建筑的格子，并按国家总数校正）。
 *       03 不改，本脚本只算人口相关指标；坡度、HAND 的定义与 03 完全相同。
 *
 * 数据源
 *   总人口   WorldPop/GP/100m/R2025A/v1/pop（Earth Engine 官方目录）
 *   年龄性别 projects/wpgp-global2/assets/agesex_100m（WorldPop 官方发布的 GEE 资产，见 github.com/wpgp/g2onGEE；
 *            40 个波段 f_00, f_01, f_05 … f_90, m_00 … m_90；DOI 10.5258/SOTON/WP00841）
 *   坡度     COPERNICUS/DEM/GLO30 → ee.Terrain.slope（同 03）
 *   HAND     MERIT/Hydro/v1_0_1 的 hnd（同 03）
 *
 * 输出（导出到 Google Drive，下载后放进 data/raw/gee/ 并登记 manifest）
 *   sichuan_county_worldpop2025.csv
 *   adcode, name,
 *   pop2025_total, pop2025_slope_gt25, pop2025_hand_lt5,
 *   （INCLUDE_AGE = true 时）pop2025_age65p, pop2025_age0_4,
 *     age65p_slope_gt25, age65p_hand_lt5, age0_4_slope_gt25, age0_4_hand_lt5
 *
 * 口径
 *   - 陡坡区：坡度 > 25°；低洼区：HAND < 5 m（HAND 缺测按“非低洼”处理，同 03 的 unmask(0)）
 *   - 65 岁以上 = 65、70、75、80、85、90+ 六档，男女合计；5 岁以下 = 0–1 岁 + 1–4 岁，男女合计
 *   - 统计尺度 100 m（WorldPop 原生分辨率）
 *
 * 运行前先看 Console 里的检查输出：影像数、波段名、全省人口合计。
 * 若年龄性别资产无法访问或报错，把 INCLUDE_AGE 改成 false 再运行。
 */

// ======================= 参数 =======================
var ASSET_ID      = 'projects/你的项目ID/assets/sichuan_counties';   // ← 与 01、02、03 相同
var CODE_FIELD    = 'adcode';
var NAME_FIELD    = 'name';
var YEAR          = 2025;
var POP_SCALE     = 100;     // 米
var INCLUDE_AGE   = true;    // 是否统计 65 岁以上、5 岁以下人口
var EXPORT_FOLDER = 'gee_sichuan_rain';
var FILE_NAME     = 'sichuan_county_worldpop2025';

// ======================= 区县 =======================
var counties = ee.FeatureCollection(ASSET_ID);
print('区县数量（应为 183）', counties.size());
var region = counties.geometry().bounds();

// ======================= 坡度、HAND（与 03 相同） =======================
var demCol = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').filterBounds(region);
// 拼接后必须重新设定投影，否则 ee.Terrain.slope 会按错误的像元尺寸计算坡度
var dem = demCol.mosaic().setDefaultProjection(demCol.first().projection());
var slope = ee.Terrain.slope(dem);                       // 度
var steep = slope.gt(25);                                 // 陡坡区
var low = ee.Image('MERIT/Hydro/v1_0_1').select('hnd').lt(5).unmask(0);   // 低洼区

// ======================= 总人口（R2025A, 2025） =======================
var start = ee.Date.fromYMD(YEAR, 1, 1), end = start.advance(1, 'year');
var popCol = ee.ImageCollection('WorldPop/GP/100m/R2025A/v1/pop')
  .filterBounds(region).filterDate(start, end);
print('R2025A 总人口：筛选后影像数（应 ≥ 1）', popCol.size());
print('R2025A 总人口：第一张影像的波段与属性', popCol.first());
var pop = popCol.mosaic().select(0).unmask(0).rename('pop');

// ======================= 汇总图层 =======================
var bands = [
  pop.rename('pop2025_total'),
  pop.multiply(steep).rename('pop2025_slope_gt25'),
  pop.multiply(low).rename('pop2025_hand_lt5')
];

if (INCLUDE_AGE) {
  var ageCol = ee.ImageCollection('projects/wpgp-global2/assets/agesex_100m')
    .filterBounds(region).filterDate(start, end);
  print('年龄性别：筛选后影像数（应 ≥ 1）', ageCol.size());
  print('年龄性别：第一张影像的波段与属性', ageCol.first());
  var age = ageCol.mosaic().unmask(0);
  var old = age.select(['f_65', 'f_70', 'f_75', 'f_80', 'f_85', 'f_90',
                        'm_65', 'm_70', 'm_75', 'm_80', 'm_85', 'm_90'])
               .reduce(ee.Reducer.sum());
  var young = age.select(['f_00', 'f_01', 'm_00', 'm_01']).reduce(ee.Reducer.sum());
  bands = bands.concat([
    old.rename('pop2025_age65p'),
    young.rename('pop2025_age0_4'),
    old.multiply(steep).rename('age65p_slope_gt25'),
    old.multiply(low).rename('age65p_hand_lt5'),
    young.multiply(steep).rename('age0_4_slope_gt25'),
    young.multiply(low).rename('age0_4_hand_lt5')
  ]);
}

// 与 03 相同：陡坡、低洼掩膜随人口一起在 100 m 尺度上统计
var stack = ee.Image.cat(bands);

// ======================= 按县求和 =======================
var fc = stack.reduceRegions({
  collection: counties,
  reducer: ee.Reducer.sum(),
  scale: POP_SCALE,
  tileScale: 16
});

var columns = ['adcode', 'name', 'pop2025_total', 'pop2025_slope_gt25', 'pop2025_hand_lt5'];
if (INCLUDE_AGE) {
  columns = columns.concat(['pop2025_age65p', 'pop2025_age0_4',
                            'age65p_slope_gt25', 'age65p_hand_lt5',
                            'age0_4_slope_gt25', 'age0_4_hand_lt5']);
}

var out = fc.map(function (f) {
  var props = {adcode: f.get(CODE_FIELD), name: f.get(NAME_FIELD)};
  columns.slice(2).forEach(function (c) { props[c] = f.get(c); });
  return ee.Feature(null, props);
});

// ======================= 检查 =======================
print('前 5 个县', out.limit(5));
print('全省 2025 年人口合计（应约 8,300 万，量级不对就检查影像筛选）',
      out.aggregate_sum('pop2025_total'));
if (INCLUDE_AGE) {
  print('全省 65 岁以上人口合计', out.aggregate_sum('pop2025_age65p'));
  print('全省 5 岁以下人口合计', out.aggregate_sum('pop2025_age0_4'));
}

// ======================= 导出 =======================
Export.table.toDrive({
  collection: out,
  description: FILE_NAME,
  folder: EXPORT_FOLDER,
  fileNamePrefix: FILE_NAME,
  fileFormat: 'CSV',
  selectors: columns
});
