/**
 * 03_gee_sichuan_static.js
 * 四川省 183 个区县静态指标：地形、水文地形（HAND）、土地覆盖、人口暴露、夜间灯光
 * 运行环境：Google Earth Engine Code Editor
 * 输出：1 个 CSV，每行一个区县（约 183 行），1 个导出任务
 *
 * 指标说明（面积占比均为面积加权，即 Σ像元面积×条件 / Σ像元面积，对应课堂笔记本第 3 节的做法）：
 *   地形（Copernicus DEM GLO-30，按 TERRAIN_SCALE 统计）
 *     elev_mean_m          面积加权平均高程
 *     elev_p5/p50/p95_m    高程分位数；relief_m = p95 − p5（地形起伏度，比 max−min 更稳健）
 *     slope_mean_deg       面积加权平均坡度（仅供参考：双峰分布下平均值意义有限）
 *     slope_p50/p90_deg    坡度分位数
 *     share_slope_lt2/lt5  低坡面积占比（内涝敏感，课堂主口径 < 2°）
 *     share_slope_gt15/gt25 陡坡面积占比（山洪、滑坡、泥石流敏感）
 *   水文地形（MERIT Hydro）
 *     hand_mean_m          平均 HAND（离最近河道的相对高度）
 *     share_hand_lt5/lt10  HAND < 5 m / < 10 m 的面积占比（低洼临河、易受洪水淹没）
 *   土地覆盖（ESA WorldCover 2021 v200，按 LC_SCALE 统计）
 *     share_built / share_crop / share_tree / share_water
 *   人口（WorldPop 2020，100 m）
 *     pop_total, pop_hand_lt5（住在低 HAND 区的人口）, pop_slope_gt25（住在陡坡区的人口）
 *     share_pop_hand_lt5, share_pop_slope_gt25
 *   夜间灯光（VIIRS DNB 月合成 VCMSLCFG，NTL_YEAR 年均）
 *     ntl_sum, ntl_mean     辐亮度总和 / 平均（nW·cm⁻²·sr⁻¹），作为经济活动空间分布的代理
 */

// ======================= 参数 =======================
var ASSET_ID   = 'projects/你的项目ID/assets/sichuan_counties';   // ← 与 01、02 相同
var CODE_FIELD = 'adcode';
var NAME_FIELD = 'name';

var TERRAIN_SCALE = 90;    // 地形统计尺度（米）。90 与课堂笔记本一致；改 30 更细但更慢
var LC_SCALE      = 30;    // 土地覆盖统计尺度（米）
var POP_SCALE     = 100;   // 人口统计尺度（米），WorldPop 原生分辨率
var NTL_SCALE     = 500;   // 夜间灯光统计尺度（米），VIIRS 原生约 460 m
var NTL_YEAR      = 2025;
var EXPORT_FOLDER = 'gee_sichuan_rain';

// ======================= 区县 =======================
var counties = ee.FeatureCollection(ASSET_ID);
print('区县数量（应为 183）', counties.size());
var region = counties.geometry().bounds();

// ======================= 数据源 =======================
var demCol = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').filterBounds(region);
// 拼接后必须重新设定投影，否则 ee.Terrain.slope 会按错误的像元尺寸计算坡度
var dem = demCol.mosaic().setDefaultProjection(demCol.first().projection()).rename('elev');
var slope = ee.Terrain.slope(dem).rename('slope');   // 单位：度；GEE 内部已按地面距离（米）计算

var hand = ee.Image('MERIT/Hydro/v1_0_1').select('hnd').rename('hand');

var lc = ee.ImageCollection('ESA/WorldCover/v200').first().select('Map');

var pop = ee.ImageCollection('WorldPop/GP/100m/pop')
  .filter(ee.Filter.eq('country', 'CHN'))
  .filter(ee.Filter.eq('year', 2020))
  .first().select('population');

var ntlCol = ee.ImageCollection('NOAA/VIIRS/DNB/MONTHLY_V1/VCMSLCFG')
  .filterDate(NTL_YEAR + '-01-01', (NTL_YEAR + 1) + '-01-01').select('avg_rad');
print('夜间灯光月数（应为 12）', ntlCol.size());
var ntl = ntlCol.mean().rename('ntl');

var area = ee.Image.pixelArea();   // 平方米

// ======================= 1. 地形与 HAND（面积加权求和） =======================
var terrainSums = ee.Image.cat([
  area.rename('a'),
  area.multiply(dem).rename('elev_x_a'),
  area.multiply(slope).rename('slope_x_a'),
  area.multiply(slope.lt(2)).rename('a_slope_lt2'),
  area.multiply(slope.lt(5)).rename('a_slope_lt5'),
  area.multiply(slope.gt(15)).rename('a_slope_gt15'),
  area.multiply(slope.gt(25)).rename('a_slope_gt25'),
  area.multiply(hand.mask()).rename('a_hand'),                // HAND 有效面积（分母）
  area.multiply(hand).rename('hand_x_a'),
  area.multiply(hand.lt(5)).rename('a_hand_lt5'),
  area.multiply(hand.lt(10)).rename('a_hand_lt10')
]);

var fc = terrainSums.reduceRegions({
  collection: counties, reducer: ee.Reducer.sum(), scale: TERRAIN_SCALE, tileScale: 16
});

// 分位数（像元计数口径；纬度造成的面积差在单个县内可忽略）
fc = ee.Image.cat([dem, slope]).reduceRegions({
  collection: fc, reducer: ee.Reducer.percentile([5, 50, 90, 95]),
  scale: TERRAIN_SCALE, tileScale: 16
});

// ======================= 2. 土地覆盖 =======================
// WorldCover 类别：10 林地，40 耕地，50 建成区，80 永久水体
var lcSums = ee.Image.cat([
  area.rename('a_lc'),
  area.multiply(lc.eq(50)).rename('a_built'),
  area.multiply(lc.eq(40)).rename('a_crop'),
  area.multiply(lc.eq(10)).rename('a_tree'),
  area.multiply(lc.eq(80)).rename('a_water')
]);
fc = lcSums.reduceRegions({collection: fc, reducer: ee.Reducer.sum(), scale: LC_SCALE, tileScale: 16});

// ======================= 3. 人口暴露 =======================
var popSums = ee.Image.cat([
  pop.rename('pop_total'),
  pop.multiply(hand.lt(5).unmask(0)).rename('pop_hand_lt5'),
  pop.multiply(slope.gt(25)).rename('pop_slope_gt25')
]);
fc = popSums.reduceRegions({collection: fc, reducer: ee.Reducer.sum(), scale: POP_SCALE, tileScale: 16});

// ======================= 4. 夜间灯光 =======================
fc = ntl.reduceRegions({
  collection: fc,
  reducer: ee.Reducer.sum().setOutputs(['ntl_sum']).combine({
    reducer2: ee.Reducer.mean().setOutputs(['ntl_mean']), sharedInputs: true
  }),
  scale: NTL_SCALE, tileScale: 16
});

// ======================= 派生指标 =======================
function ratio(f, num, den) {
  return ee.Number(f.get(num)).divide(ee.Number(f.get(den)));
}
var out = fc.map(function (f) {
  return ee.Feature(null, {
    adcode: f.get(CODE_FIELD),
    name: f.get(NAME_FIELD),
    area_km2: ee.Number(f.get('a')).divide(1e6),

    elev_mean_m: ratio(f, 'elev_x_a', 'a'),
    elev_p5_m: f.get('elev_p5'), elev_p50_m: f.get('elev_p50'), elev_p95_m: f.get('elev_p95'),
    relief_m: ee.Number(f.get('elev_p95')).subtract(f.get('elev_p5')),

    slope_mean_deg: ratio(f, 'slope_x_a', 'a'),
    slope_p50_deg: f.get('slope_p50'), slope_p90_deg: f.get('slope_p90'),
    share_slope_lt2: ratio(f, 'a_slope_lt2', 'a'),
    share_slope_lt5: ratio(f, 'a_slope_lt5', 'a'),
    share_slope_gt15: ratio(f, 'a_slope_gt15', 'a'),
    share_slope_gt25: ratio(f, 'a_slope_gt25', 'a'),

    hand_mean_m: ratio(f, 'hand_x_a', 'a_hand'),
    share_hand_lt5: ratio(f, 'a_hand_lt5', 'a_hand'),
    share_hand_lt10: ratio(f, 'a_hand_lt10', 'a_hand'),

    share_built: ratio(f, 'a_built', 'a_lc'),
    share_crop: ratio(f, 'a_crop', 'a_lc'),
    share_tree: ratio(f, 'a_tree', 'a_lc'),
    share_water: ratio(f, 'a_water', 'a_lc'),

    pop_total: f.get('pop_total'),
    pop_hand_lt5: f.get('pop_hand_lt5'),
    pop_slope_gt25: f.get('pop_slope_gt25'),
    share_pop_hand_lt5: ratio(f, 'pop_hand_lt5', 'pop_total'),
    share_pop_slope_gt25: ratio(f, 'pop_slope_gt25', 'pop_total'),

    ntl_sum: f.get('ntl_sum'),
    ntl_mean: f.get('ntl_mean')
  });
});

// 先在 Console 看 3 个区县的结果，确认数值合理再导出
print('前 3 个区县预览', out.limit(3));

var columns = ['adcode', 'name', 'area_km2',
  'elev_mean_m', 'elev_p5_m', 'elev_p50_m', 'elev_p95_m', 'relief_m',
  'slope_mean_deg', 'slope_p50_deg', 'slope_p90_deg',
  'share_slope_lt2', 'share_slope_lt5', 'share_slope_gt15', 'share_slope_gt25',
  'hand_mean_m', 'share_hand_lt5', 'share_hand_lt10',
  'share_built', 'share_crop', 'share_tree', 'share_water',
  'pop_total', 'pop_hand_lt5', 'pop_slope_gt25', 'share_pop_hand_lt5', 'share_pop_slope_gt25',
  'ntl_sum', 'ntl_mean'];

Export.table.toDrive({
  collection: out,
  description: 'sichuan_county_static_indicators',
  folder: EXPORT_FOLDER,
  fileFormat: 'CSV',
  selectors: columns
});
