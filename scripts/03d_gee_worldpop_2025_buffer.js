/**
 * 03d 四川 183 县陡坡邻近人口；在 GEE Code Editor 中运行。
 * 输入沿用 03c：DataV 县界、GLO30 DEM、MERIT HAND、WorldPop R2025A
 * 2025 总人口与 agesex_100m；另读 WorldPop 2020 作省级诊断。无事件输入。
 * 输出 Drive/gee_sichuan_rain/sichuan_county_worldpop2025_buffer.csv。
 * 03c 原列沿用原坡度、HAND 和 100 m 统计网格，便于与入库表逐县对照。
 * 新列在米制 90 m 网格先求坡度，再以 8 邻域保留至少 5 格的 >25° 斑块，
 * 用圆形核向所有方向扩张，覆盖陡坡及附近居民。该指标量度邻近性。
 * 先跨县计算缓冲，再按县汇总人口，避免县界切断坡源。
 * 全国 1000 m 仅作总量诊断；人数是每个原生像元的计数，粗化须守恒。
 */
var ASSET_ID = 'projects/你的项目ID/assets/sichuan_counties';
var counties = ee.FeatureCollection(ASSET_ID);
var province = counties.geometry();
var region = province.bounds();
var folder = 'gee_sichuan_rain';
var filename = 'sichuan_county_worldpop2025_buffer';
var radii = [300, 500, 1000];
var columns = ['adcode', 'name', 'pop2025_total', 'pop2025_slope_gt25',
  'pop2025_hand_lt5', 'pop2025_age65p', 'pop2025_age0_4', 'age65p_slope_gt25',
  'age65p_hand_lt5', 'age0_4_slope_gt25', 'age0_4_hand_lt5'];

var demCol = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM').filterBounds(region);
var dem = demCol.mosaic().setDefaultProjection(demCol.first().projection());
var steep03c = ee.Terrain.slope(dem).gt(25);
var low = ee.Image('MERIT/Hydro/v1_0_1').select('hnd').lt(5).unmask(0);

// 为跨界坡源、连通邻域和坡度差分留足外围瓦片；四川中部位于 UTM 48N。
var grid = ee.Projection('EPSG:32648').atScale(90);
var tiles = ee.ImageCollection('COPERNICUS/DEM/GLO30').select('DEM')
  .filterBounds(region.buffer(2000));
var slope90 = ee.Terrain.slope(tiles.mosaic().reproject(grid));
var steep90 = slope90.gt(25);
var large = steep90.selfMask().connectedPixelCount(5, true).gte(5)
  .unmask(0).updateMask(slope90.mask()).reproject(grid);

var all2025 = ee.ImageCollection('WorldPop/GP/100m/R2025A/v1/pop')
  .filterDate('2025-01-01', '2026-01-01');
var popCol = all2025.filterBounds(region);
var ageCol = ee.ImageCollection('projects/wpgp-global2/assets/agesex_100m')
  .filterDate('2025-01-01', '2026-01-01').filterBounds(region);
var ages = ageCol.mosaic().unmask(0);
var old = ages.select(['f_65','f_70','f_75','f_80','f_85','f_90',
                       'm_65','m_70','m_75','m_80','m_85','m_90']).reduce(ee.Reducer.sum());
var young = ages.select(['f_00','f_01','m_00','m_01']).reduce(ee.Reducer.sum());
var pop = popCol.mosaic().select(0).unmask(0).rename('pop2025_total');
var bands = [pop, pop.multiply(steep03c), pop.multiply(low), old, young,
  old.multiply(steep03c), old.multiply(low), young.multiply(steep03c), young.multiply(low)];
radii.forEach(function(d) {
  var zone = large.focalMax({radius: d, kernelType: 'circle', units: 'meters'})
    .updateMask(slope90.mask()).reproject(grid);
  bands.push(pop.multiply(zone), old.multiply(zone), young.multiply(zone));
  ['pop2025', 'age65p', 'age0_4'].forEach(function(group) {
    columns.push(group + '_steepbuf' + d);
  });
});
var stack = ee.Image.cat(bands).rename(columns.slice(2));
var out = stack.reduceRegions({collection: counties, reducer: ee.Reducer.sum(),
  scale: 100, tileScale: 16}).map(function(f) {
  return ee.Feature(null, f.toDictionary(columns))
    .set('adcode', ee.Number(f.get('adcode')).int());
});

print('人口与年龄资产：影像数、首张影像（核对年份、波段）',
      popCol.size(), popCol.first(), ageCol.size(), ageCol.first());
print('陡坡计算网格', grid, grid.nominalScale());
print('导出字段（20 列）', columns);
print('前 5 县', out.limit(5));
var complete = out.filter(ee.Filter.notNull(columns));
var invalid = ee.Filter.lt('pop2025_total', 0);
['pop2025', 'age65p', 'age0_4'].forEach(function(group, i) {
  var slopeAbove300 = ee.Filter.greaterThan({
    leftField: group + '_slope_gt25', rightField: group + '_steepbuf300'});
  print(group + '：03c 坡面人口超过 300 m 缓冲人口的县数（仅供参考）',
        complete.filter(slopeAbove300).size());
  var chain = [group + '_steepbuf300', group + '_steepbuf500',
               group + '_steepbuf1000', ['pop2025_total','pop2025_age65p','pop2025_age0_4'][i]];
  invalid = ee.Filter.or(invalid, ee.Filter.lt(chain[0], 0));
  for (var j = 1; j < chain.length; j++) {
    invalid = ee.Filter.or(invalid, ee.Filter.greaterThan({
      leftField: chain[j - 1], rightField: chain[j]}));
  }
});
var bad = complete.filter(invalid);
print('违反缓冲人口子集关系的县', bad.aggregate_array('adcode'));
print('行数 / 唯一县码 / 完整行 / 子集违规县数（应为 183 / 183 / 183 / 0）',
      out.size(), out.aggregate_count_distinct('adcode'), complete.size(), bad.size());

function totalAt100(image, geometry) {
  return image.rename('count').reduceRegion({reducer: ee.Reducer.sum(), geometry: geometry,
    scale: 100, maxPixels: 2e9, tileScale: 16}).getNumber('count');
}
var summed = out.aggregate_sum('pop2025_total');
var merged = totalAt100(pop, province);
print('四川 2025：逐县和、县界合并和、合并减逐县（人）', summed, merged, merged.subtract(summed));
print('四川 2025：外包矩形和（含邻省，不能当四川人口）', totalAt100(pop, region));
var legacy = ee.ImageCollection('WorldPop/GP/100m/pop')
  .filter(ee.Filter.eq('country', 'CHN')).filter(ee.Filter.eq('year', 2020));
print('旧版 CHN 2020 影像数、四川合计（100 m）', legacy.size(),
      totalAt100(legacy.select('population').mosaic(), province));

var chn = all2025.filter(ee.Filter.eq('country', 'CHN')).select(0);
var nativeGrid = chn.first().projection();
var national = chn.mosaic().rename('count').setDefaultProjection(nativeGrid);
// 额外打印原生网格四川合计以区分 03c 的 100 m 求和与原生 3 弧秒计数。
print('CHN 2025 影像数、原生网格、四川原生网格人口', chn.size(), nativeGrid,
  national.reduceRegion({reducer: ee.Reducer.sum(), geometry: province, crs: nativeGrid,
    maxPixels: 2e9, tileScale: 16}).get('count'));
// 用 mean 对细格人口密度按覆盖面积取平均，再乘 1 km 输出格面积换算为人数。
var density = national.divide(ee.Image.pixelArea().reproject(nativeGrid));
var coarse = density.reduceResolution({reducer: ee.Reducer.mean(), maxPixels: 2048})
  .multiply(ee.Image.pixelArea()).rename('count');
print('CHN 2025 全国人口（1000 m 等面积网格，仅作总量核对）',
  coarse.reduceRegion({reducer: ee.Reducer.sum(), geometry: chn.geometry().bounds().buffer(2000),
    crs: 'EPSG:6933', scale: 1000, bestEffort: true, maxPixels: 2e8,
    tileScale: 16}).get('count'));

// Console 异步断言；失败时按上面的县码与入库表复核。
ee.Dictionary({rows: out.size(), keys: out.aggregate_count_distinct('adcode'),
  complete: complete.size(), violations: bad.size()}).evaluate(function(check, error) {
  if (error) { throw new Error('县级检查计算失败：' + error); }
  if (check.rows !== 183 || check.keys !== 183 || check.complete !== 183 ||
      check.violations !== 0) { throw new Error('县级检查未通过：' + JSON.stringify(check)); }
  print('县级完整性与子集检查通过', check);
});

// 只用 DataV 四川县界做数值汇总；脚本不加载或绘制地图。
Export.table.toDrive({collection: out, description: filename, folder: folder,
  fileNamePrefix: filename, fileFormat: 'CSV', selectors: columns});
