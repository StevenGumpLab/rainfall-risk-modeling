"""报告插图共用样式。统计图保留四边框，拉丁字符优先用 Times New Roman，中文回退至宋体。
地图输入为已有四川图层及其实际 CRS；经纬网由 WGS84 转入图面坐标，
指北针指向当地真北，比例尺按所在位置的椭球距离绘制。本模块不读取数据或写文件。
"""
import matplotlib as mpl
from matplotlib import font_manager
from matplotlib.patches import Rectangle
import numpy as np
from pyproj import Geod, Transformer
from scipy.optimize import brentq
from shapely.geometry import LineString

INK = {
    "text": "#262626", "muted": "#59636E", "grid": "#DCE1E7",
    "county": "#8C8C8C", "pref": "#333333", "stage_bg": "#F5F7FA",
    "stage_edge": "#94A3B8",
}
MODEL_COLORS = {
    "分县降雨模型": "#B84A39", "分县降雨地形模型": "#2B5C8F",
    "统一回归模型": "#3D8070", "平均概率法": "#7A828A",
}
MAP_RAMPS = {
    "elevation_8": ["#DCE5D6", "#C2D1B8", "#E4DFC5", "#DFC89E",
                    "#CCA37A", "#B07E5F", "#8E6B5A", "#E6E8EB"],
    "mountain_hazard": ["#F7F3EC", "#E8D0B3", "#D4956A", "#A95138", "#66221B"],
    "urban_flood": ["#F1F5F8", "#C6DAE8", "#7FAAC8", "#3E759E", "#183D5C"],
    "threshold_med": ["#14484D", "#2F7A7D", "#6EABA9", "#B9D9D7", "#EDF4F3"],
    "uncertainty": ["#FAF3E8", "#ECCEA6", "#D99559", "#B55432", "#732618"],
}
BLUE = MODEL_COLORS["分县降雨地形模型"]
RED = MODEL_COLORS["分县降雨模型"]
PALE_BLUE = "#7A9BB8"
LIGHT_BLUE = "#6B9AC4"
CHENGDU = "#A93226"
WHITE = "#FFFFFF"
HILLSHADE_CMAP = "gray"
SONG_FONTS = ("Songti SC", "SimSun", "Noto Serif CJK SC")
ALBERS = "+proj=aea +lat_1=27 +lat_2=33 +lat_0=30 +lon_0=103 +datum=WGS84 +units=m"


def apply_journal_style():
    available = font_manager.get_font_names()
    song = next((font for font in SONG_FONTS if font in available), None)
    if not song or "Times New Roman" not in available:
        raise RuntimeError("绘图需要 Times New Roman 和中文宋体（Songti SC / SimSun / Noto Serif CJK SC）")
    mpl.rcParams.update({
        "font.family": ["Times New Roman", song], "font.size": 9,
        "text.color": INK["text"], "axes.labelcolor": INK["text"],
        "axes.edgecolor": INK["text"], "axes.linewidth": .65,
        "axes.spines.top": True, "axes.spines.right": True,
        "axes.grid": True, "axes.grid.axis": "y", "axes.axisbelow": True,
        "grid.color": INK["grid"], "grid.linewidth": .45,
        "xtick.color": INK["text"], "ytick.color": INK["text"],
        "xtick.labelsize": 8, "ytick.labelsize": 8,
        "xtick.direction": "in", "ytick.direction": "in",
        "xtick.minor.visible": False, "xtick.major.width": .6, "ytick.major.width": .6,
        "legend.fontsize": 8, "legend.frameon": False,
        "lines.linewidth": 1.2, "lines.markersize": 3.8,
        "figure.facecolor": WHITE, "axes.facecolor": WHITE, "savefig.facecolor": WHITE,
        "pdf.fonttype": 42, "mathtext.fontset": "stix",
    })


def format_gis_map(ax, crs="EPSG:4326"):
    """保持原图范围和投影；在下边和左边与经纬线的真实交点处标经纬度。"""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    ax.set(xlim=(x0, x1), ylim=(y0, y1))
    ax.grid(False, axis="both")
    forward = Transformer.from_crs(4326, crs, always_xy=True)
    inverse = Transformer.from_crs(crs, 4326, always_xy=True)
    bottom = LineString([(x0, y0), (x1, y0)])
    left = LineString([(x0, y0), (x0, y1)])
    for meridians in (True, False):
        ticks, labels = [], []
        for degree in (range(98, 109, 2) if meridians else range(26, 35, 2)):
            fixed = np.full(181, degree)
            lon, lat = (fixed, np.linspace(23, 37, 181)) if meridians else (np.linspace(94, 112, 181), fixed)
            x, y = forward.transform(lon, lat)
            ax.plot(x, y, color=INK["muted"], lw=.38, ls=(0, (2, 3)), alpha=.5, zorder=3)
            hit = LineString(np.column_stack((x, y))).intersection(bottom if meridians else left)
            if not hit.is_empty and hit.geom_type == "Point":
                ticks.append(hit.x if meridians else hit.y)
                labels.append(f"{degree}°{'E' if meridians else 'N'}")
        assert ticks
        (ax.set_xticks if meridians else ax.set_yticks)(ticks, labels)
    ax.tick_params(labelsize=7, pad=3, length=2.5, top=False, right=False)

    # 右上留白处沿当地子午线的投影方向标真北。
    width, height = x1-x0, y1-y0
    nx, ny = x0+.93*width, y0+.83*height
    lon, lat = inverse.transform(nx, ny)
    tx, ty = forward.transform(lon, lat+.25)
    factor = .072*height/(ty-ny)
    tip = (nx+(tx-nx)*factor, ny+(ty-ny)*factor)
    ax.annotate("", tip, (nx, ny), arrowprops=dict(arrowstyle="-|>", lw=1, color=INK["text"],
                                                  mutation_scale=12, shrinkA=0, shrinkB=0), zorder=5)
    ax.annotate("N", tip, xytext=(0, 1.5), textcoords="offset points", ha="center", fontsize=8)

    # 在实际图面水平线上求解距起点 100 / 200 km 的位置，两段黑白交替。
    sx, sy = x0+.72*width, y0+.055*height
    geod = Geod(ellps="WGS84")
    start = inverse.transform(sx, sy)
    def meters(dx):
        return geod.inv(*start, *inverse.transform(sx+dx, sy))[2]
    ends = [sx] + [sx+brentq(lambda dx: meters(dx)-km*1000, 0, x1-sx) for km in (100, 200)]
    for i, (a, b) in enumerate(zip(ends, ends[1:])):
        ax.add_patch(Rectangle((a, sy), b-a, .009*height, facecolor=[INK["text"], WHITE][i],
                               edgecolor=INK["text"], lw=.55, zorder=5))
    for x, label in zip(ends, ("0", "100", "200 km")):
        ax.text(x, sy+.014*height, label, ha="center", va="bottom", fontsize=6.6, zorder=5)
