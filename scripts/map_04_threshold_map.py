"""从 thresholds_county.csv 取 C2 的 2% 概率、中位前期档，绘制两幅县图。
左图按后验中位数的县域五分位分级，右图以 P95/P5 表示相对不确定性。
两个图例分别用深色强调较低阈值、较宽区间。只用 DataV 四川省内县界，
市州界和省界由县界合并，沿用 map_03 fill_holes。输出 outputs/maps/threshold_c2_p02.png。
"""
from pathlib import Path
import runpy

import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd

from plot_style import ALBERS, INK, MAP_RAMPS, apply_journal_style, format_gis_map

S = Path(__file__).resolve().parent
P = S.parent / "data/processed"


def main():
    d = pd.read_csv(P / "thresholds_county.csv").query("p_star==0.02 and antecedent=='median'")
    boundary = gpd.read_file(P / "boundaries/sichuan_counties.geojson")
    layer = boundary.merge(d[["adcode", "name", "threshold_p05_mm", "threshold_p95_mm", "threshold_median_mm"]], on=["adcode", "name"], validate="one_to_one")
    assert len(d) == len(layer) == len(boundary) == 183
    assert layer.geometry.is_valid.all() and layer.city_code.nunique() == 21
    assert (layer.threshold_p05_mm > 0).all()
    layer["ratio"] = layer.threshold_p95_mm / layer.threshold_p05_mm
    assert np.isfinite(layer[["ratio", "threshold_median_mm"]]).all().all() and layer.ratio.ge(1).all()
    fill_holes = runpy.run_path(str(S / "map_03_risk_maps.py"))["fill_holes"]
    cities = layer.dissolve(by="city_code").geometry.map(fill_holes)
    province = gpd.GeoSeries([fill_holes(layer.geometry.union_all())], crs=layer.crs)
    crs = ALBERS
    cities = cities.set_crs(layer.crs).to_crs(crs)
    province = province.to_crs(crs)
    layer = layer.to_crs(crs)
    apply_journal_style()
    fig, axes = plt.subplots(1, 2, figsize=(16/2.54, 9.0/2.54))
    fig.subplots_adjust(left=.052, right=.988, bottom=.24, top=.925, wspace=.13)
    panels = [
        ("threshold_median_mm", "(a) 临界雨量中位数（非业务预警线）", "临界雨量 (mm)", MAP_RAMPS["threshold_med"]),
        ("ratio", "(b) 临界雨量不确定性 (90% 区间上下限之比)", "区间上限 / 下限", MAP_RAMPS["uncertainty"]),
    ]
    for ax, (column, title, unit, colors) in zip(axes, panels):
        bins, edges = pd.qcut(layer[column], 5, labels=False, retbins=True)
        assert set(bins) == set(range(5))
        layer.plot(ax=ax, color=[colors[i] for i in bins], edgecolor=INK["county"], linewidth=.19)
        cities.boundary.plot(ax=ax, color=INK["pref"], linewidth=.4)
        province.boundary.plot(ax=ax, color=INK["text"], linewidth=.7)
        ax.set_aspect("equal")
        format_gis_map(ax, crs)
        ax.set_title(title, loc="left", fontsize=8.4)
        handles = [Patch(facecolor=c, edgecolor=INK["county"], linewidth=.4,
                         label=f"{'[' if i == 0 else '('}{edges[i]:.1f}, {edges[i+1]:.1f}]")
                   for i, c in enumerate(colors)]
        ax.legend(handles=handles, title=unit, loc="upper center", bbox_to_anchor=(.5, -.085),
                  ncol=3, fontsize=7.2, title_fontsize=8, handlelength=1, handletextpad=.35, columnspacing=.8)
    out = S.parent / "outputs/maps"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "threshold_c2_p02.png", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    main()
