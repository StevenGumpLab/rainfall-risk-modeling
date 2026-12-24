"""03 地图：读取 11 的 risk_index_county.csv 和 00b 的 DataV 县界，输出
outputs/maps/{risk,susc}_{mtn,flat}.png 及报告图 5 双联图 fig05_risk_classes.png。风险图采用原始乘积 Jenks 五级；
易发性图沿用 03b 的五级，保持图表与对应指标口径一致。县界用于填色，
市州、省界从同一份县界 dissolve；沿用 map_01 的 fill_holes 只画外轮廓，
避免把多边形内部细缝画成粗边界。只绘四川，无底图或位置小图。
"""
from pathlib import Path

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import pandas as pd
import shapely

from plot_style import ALBERS, INK, MAP_RAMPS, apply_journal_style, format_gis_map

ROOT = Path(__file__).resolve().parents[1]
P = ROOT / "data/processed"
OUT = ROOT / "outputs/maps"
LABELS = ["低", "较低", "中", "较高", "高"]


def fill_holes(geom):
    polys = geom.geoms if geom.geom_type == "MultiPolygon" else [geom]
    return shapely.union_all([shapely.Polygon(p.exterior) for p in polys])


def draw_panel(ax, layer, cities, province, key, name, kind, panel):
    colors = MAP_RAMPS["mountain_hazard" if key == "mtn" else "urban_flood"]
    column = f"jenks_{key}" if kind == "risk" else f"susc_{key}_class"
    grades = layer[column]
    assert grades.notna().all() and grades.isin(range(1, 6)).all()
    layer.plot(ax=ax, color=[colors[g-1] for g in grades], edgecolor=INK["county"], linewidth=.19)
    cities.boundary.plot(ax=ax, color=INK["pref"], linewidth=.4)
    province.boundary.plot(ax=ax, color=INK["text"], linewidth=.7)
    ax.set_aspect("equal")
    format_gis_map(ax, ALBERS)
    topic = "风险" if kind == "risk" else "易发性"
    ax.set_title(f"{panel}{name}{topic}分级", loc="left", fontsize=9)
    handles = [Patch(facecolor=c, edgecolor=INK["county"], linewidth=.4,
                     label=f"{label}（{grades.eq(i).sum()}）")
               for i, (c, label) in enumerate(zip(colors, LABELS), 1)]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(.5, -.085),
              ncol=3, fontsize=7.4, handlelength=1.1, columnspacing=.8, handletextpad=.35)


def main():
    boundary = gpd.read_file(P / "boundaries/sichuan_counties.geojson")
    risks = pd.read_csv(P / "risk_index_county.csv")
    layer = boundary.merge(risks, on=["adcode", "name"], validate="one_to_one")
    assert len(layer) == len(boundary) == len(risks) == 183
    assert layer.geometry.is_valid.all() and layer.city_code.nunique() == 21
    cities = layer[["city_code", "geometry"]].dissolve(by="city_code").geometry.map(fill_holes)
    province = gpd.GeoSeries([fill_holes(layer.geometry.union_all())], crs=layer.crs)
    # 先在原坐标系合并，再统一投影，保留共享边界的重合关系。
    crs = ALBERS
    layer_original_crs = layer.crs
    layer = layer.to_crs(crs)
    cities = cities.set_crs(layer_original_crs).to_crs(crs)
    province = province.to_crs(crs)
    apply_journal_style()
    OUT.mkdir(parents=True, exist_ok=True)
    combined, axes = plt.subplots(1, 2, figsize=(16/2.54, 8.4/2.54))
    combined.subplots_adjust(left=.052, right=.988, bottom=.195, top=.925, wspace=.13)
    for ax, (key, name, panel) in zip(axes, [("mtn", "山洪地灾", "(a) "), ("flat", "内涝", "(b) ")]):
        draw_panel(ax, layer, cities, province, key, name, "risk", panel)
        for kind in ("risk", "susc"):
            fig, single = plt.subplots(figsize=(8/2.54, 8.4/2.54))
            fig.subplots_adjust(left=.105, right=.976, bottom=.195, top=.925)
            draw_panel(single, layer, cities, province, key, name, kind, panel if kind == "risk" else "")
            fig.savefig(OUT / f"{kind}_{key}.png", dpi=600)
            plt.close(fig)
    combined.savefig(OUT / "fig05_risk_classes.png", dpi=600)
    plt.close(combined)


if __name__ == "__main__":
    main()
