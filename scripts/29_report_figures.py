"""将冻结的模型结果与已处理数据绘成报告插图，不重拟合；仅写 outputs/report_figs。
事件日期对齐与降雨分布仅加载训练县标签，日期前后固定同一事件样本。区间沿用各来源
（交叉验证折分布、县聚类重抽样、后验等尾区间），避免混淆不同检验设计。
概率曲线按23的标准化参数及20点积分复算；学习曲线外推只用28已报告系数。
地图用 DataV 省内县界；15 张 PNG/PDF 和可编辑技术路线图共用样式与各自的绘图几何。
"""
from io import StringIO
import json
from pathlib import Path
import runpy
import shutil
import string
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.ticker import PercentFormatter, NullFormatter
import numpy as np
import pandas as pd
from scipy.special import expit
import xarray as xr

from plot_style import (
    BLUE, CHENGDU, HILLSHADE_CMAP, INK, LIGHT_BLUE, MAP_RAMPS, MODEL_COLORS, PALE_BLUE, RED,
    WHITE, apply_journal_style, format_gis_map,
)

S = Path(__file__).resolve().parent
P = S.parent / "data/processed"
M = S.parent / "outputs/model"
OUT = S.parent / "outputs/report_figs"
MARK = {"M":"o","C2":"s","C3":"^"}
MODE = {"M":"M_marg","C2":"C2_marg","C3":"C3"}
# 报告统一模型名称（变更 11 后的报告修订）；代号只在代码内部使用
NAME = {"M":"分县降雨地形模型","C2":"分县降雨模型","C3":"统一回归模型","B0":"平均概率法"}
COL = {code: MODEL_COLORS[NAME[code]] for code in ("M", "C2", "C3")}
B0C, B0M = MODEL_COLORS[NAME["B0"]], "x"
WINS = ["rain_sum_24h","rain_max_3h","rain_prev_7d","rain_prev_14d"]
WIN_NAMES = ["当天 24 小时总量","当天最大 3 小时","前 7 天累计","前 14 天累计"]
notes = []


def read(name):
    return pd.read_csv(M / (name + ".csv"))


def md_table(name, header):
    lines = (M / (name+".md")).read_text().splitlines()
    i = next(i for i,s in enumerate(lines) if s.startswith("|"+header+"|"))
    end = i+2
    while end < len(lines) and lines[end].startswith("|"):
        end += 1
    return pd.read_csv(StringIO("\n".join(s.strip("|") for s in [lines[i],*lines[i+2:end]])), sep="|")


def panels(n=1, h=7, rows=1, **kw):
    return plt.subplots(rows, n, figsize=(16/2.54,h/2.54),layout="constrained",**kw)


def tag(ax, i, label=""):
    ax.set_title(f"({string.ascii_lowercase[i]}) {label}".rstrip(),loc="left",fontsize=9)


def save(fig, stem, desc, sources, values):
    for ax in fig.axes:
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_formatter(NullFormatter())
    for ext in ["png","pdf"]:
        fig.savefig(OUT/(stem+"."+ext),dpi=600)
    plt.close(fig)
    notes.append(f"## {stem.split('_')[0]}　{desc}\n\n[{stem}.png]({stem}.png) · [{stem}.pdf]({stem}.pdf)\n\n数据来源：{sources}。\n\n{values}")


def interval(ax, x, q, color, marker="o", horizontal=False, **kw):
    lo, mid, hi = q
    if horizontal:
        ax.hlines(x,lo,hi,color=color,lw=1.3)
        ax.plot(mid,x,marker,color=color,ms=4.5,mec=WHITE,mew=.45,**kw)
    else:
        ax.vlines(x,lo,hi,color=color,lw=1.3)
        ax.plot(x,mid,marker,color=color,ms=4.5,mec=WHITE,mew=.45,**kw)


def handles():
    return [Line2D([],[],color=c,marker=MARK[m],mec=WHITE,mew=.45,ls="none",label=NAME[m]) for m,c in COL.items()]


def study_area():
    """按省轮廓屏蔽省外栅格，边界仅取同一份 DataV 县界，比例尺按所在纬度换算。"""
    import geopandas as gpd
    import shapely
    from shapely.plotting import patch_from_polygon
    from matplotlib.colors import BoundaryNorm, ListedColormap, LightSource
    from matplotlib import patheffects

    counties = gpd.read_file(P / "boundaries/sichuan_counties.geojson").to_crs(4326)
    assert len(counties) == counties.adcode.nunique() == 183 and counties.city_code.nunique() == 21
    fill = runpy.run_path(str(S / "map_03_risk_maps.py"))["fill_holes"]
    cities = counties.dissolve(by="city_code").geometry.map(fill)
    outline = fill(counties.geometry.union_all())
    dem = S.parent / "data/raw/dem/earth_relief_15s_sichuan.nc"
    with xr.open_dataset(dem, engine="h5netcdf") as src:
        z = src.z
        assert z.attrs["horizontal_datum"] == "WGS84" and z.attrs["vertical_datum"] == "EGM96"
        lon, lat = src.lon.values, src.lat.values
        np.testing.assert_allclose(np.diff(lon), 15/3600)
        np.testing.assert_allclose(np.diff(lat), 15/3600)
        half = 15/7200
        extent = [lon[0]-half, lon[-1]+half, lat[0]-half, lat[-1]+half]
        assert shapely.box(extent[0], extent[2], extent[1], extent[3]).covers(outline)
        shapely.prepare(outline)
        inside = shapely.contains_xy(outline, lon[None,:], lat[:,None])
        height = np.ma.masked_where(~inside, z.values)
    levels = [0,500,1000,2000,3000,4000,5000,6000,8000]
    assert 0 <= height.min() < height.max() <= levels[-1]
    colors = ListedColormap(MAP_RAMPS["elevation_8"])
    f,a = panels(h=12.8)
    im = a.imshow(height, extent=extent, origin="lower", interpolation="nearest",
                  cmap=colors, norm=BoundaryNorm(levels,colors.N))
    clip = patch_from_polygon(outline, transform=a.transData)
    im.set_clip_path(clip)
    # 栅格行从南向北；翻转后计算西北光照，再转回原顺序。透明度固定，分档仍由原始高程决定。
    cell_m = (15 / 3600) * 111320
    relief = LightSource(azdeg=315, altdeg=45).hillshade(height[::-1],
                dx=cell_m*np.cos(np.deg2rad(lat.mean())), dy=cell_m)[::-1]
    shade = a.imshow(np.ma.masked_where(~inside, relief), cmap=HILLSHADE_CMAP, vmin=0, vmax=1,
                     extent=extent, origin="lower", interpolation="nearest", alpha=.22)
    shade.set_clip_path(clip)
    counties.boundary.plot(ax=a, color=INK["county"], linewidth=.16)
    cities.boundary.plot(ax=a, color=INK["pref"], linewidth=.42)
    gpd.GeoSeries([outline],crs=4326).boundary.plot(ax=a, color=INK["text"], linewidth=.8)
    a.set_aspect(1/np.cos(np.deg2rad(30.2)))
    a.set(xlim=extent[:2], ylim=extent[2:])
    format_gis_map(a)
    a.plot(104.066,30.659,marker="*",ms=9,mec=WHITE,mew=.6,color=CHENGDU,zorder=5)
    a.annotate("成都",(104.066,30.659),xytext=(6,3),textcoords="offset points",zorder=5,
               path_effects=[patheffects.withStroke(linewidth=1.5,foreground=WHITE,alpha=.88)])
    cb = f.colorbar(im,ax=a,orientation="horizontal",ticks=levels,pad=.05,shrink=.88,aspect=50,
                    drawedges=True)
    cb.ax.grid(False)
    cb.dividers.set(color=INK["muted"], linewidth=.4)
    cb.set_label("海拔 (m)")
    save(f,"fig00_study_area","四川省研究区地形与行政边界",
         "data/raw/dem/earth_relief_15s_sichuan.nc、data/processed/boundaries/sichuan_counties.geojson",
         "DEM 为 GMT Earth Relief 15 弧秒、WGS84 经纬度、EGM96 高程。183 县合并为 21 个市州及四川省轮廓，沿用 map_03 的 fill_holes；省外留白。成都标记沿用 map_01 驻地（104.066°E、30.659°N），比例尺 200 km。PDF 中地形为原始栅格，边界、标记与文字为矢量。")


def roadmap():
    """一套以磅为单位的节点、端口和拐点同时驱动 16 cm 成图与可编辑的 Draw.io 文件。"""
    width = 16 / 2.54 * 72
    height = 248
    stages = {
        "data": (2, 130, "数据与特征", "#285A95"),
        "model": (144, 158, "建模与检验", "#15835F"),
        "decision": (314, 136, "阈值与决策", RED),
    }
    # x、y 为左上角坐标。每个节点隶属一个可整体移动的阶段。
    nodes = {
        "inputs": ("data", 10, 26, 114, 61,
                   "卫星降雨 (GSMaP)\n高程、相对河道高差\n土地覆盖、WorldPop 人口\n夜光、事件记录"),
        "features": ("data", 10, 111, 114, 48,
                     "构建县日标签与特征\n事件日期对齐、降雨窗口\n易发性与暴露"),
        "index": ("model", 162, 12, 122, 33,
                  "分灾种县域风险指数\n致灾 × 易发性 × 暴露"),
        "rank_check": ("model", 162, 59, 122, 34,
                       "县级排序的事后检验\n与各县出险次数作秩相关"),
        "models": ("model", 162, 106, 122, 58,
                   "县日出险模型\n三个回归模型\n经验规则法、历史阈值法\n平均概率法"),
        "validation": ("model", 162, 178, 122, 46,
                       "按市州分组交叉验证\n4 折 × 5 轮（共 20 次）\n一次性测试、逐市州留出"),
        "threshold": ("decision", 324, 112, 116, 46,
                      "分县降雨模型\n全省重拟合\n反解临界雨量"),
        "evacuation": ("decision", 324, 178, 116, 46,
                       "用逐市州留出预测\n评价决策净收益与经济价值\n推算转移与安置人次"),
    }
    # 指数支路在县级排序检验处终止；右栏两项分析只承接县日模型。
    edges = [
        ("inputs", "features", [(67,87),(67,111)]),
        ("features", "index", [(124,122),(139,122),(139,28.5),(162,28.5)]),
        ("features", "models", [(124,135),(162,135)]),
        ("index", "rank_check", [(223,45),(223,59)]),
        ("models", "validation", [(223,164),(223,178)]),
        ("validation", "threshold", [(284,189),(308,189),(308,135),(324,135)]),
        ("validation", "evacuation", [(284,201),(324,201)]),
    ]
    fig = plt.figure(figsize=(width/72, height/72))
    ax = fig.add_axes((0, 0, 1, 1), xlim=(0,width), ylim=(height,0), aspect="equal")
    ax.axis("off")
    mxfile = ET.Element("mxfile", host="app.diagrams.net")
    diagram = ET.SubElement(mxfile, "diagram", id="fig03", name="研究技术路线")
    model = ET.SubElement(diagram, "mxGraphModel", page="1", pageWidth=str(round(width)), pageHeight=str(height))
    root = ET.SubElement(model, "root")
    ET.SubElement(root, "mxCell", id="0")
    ET.SubElement(root, "mxCell", id="1", parent="0")

    def vertex(key, parent, value, style, x, y, w, h):
        cell = ET.SubElement(root, "mxCell", id=key, parent=parent, vertex="1", value=value, style=style)
        ET.SubElement(cell, "mxGeometry", x=str(x), y=str(y), width=str(w), height=str(h), attrib={"as": "geometry"})

    font = f"fontFamily=Times New Roman,Songti SC,SimSun;fontColor={INK['text']};"
    for key, (x,w,title,_) in stages.items():
        ax.add_patch(Rectangle((x,3), w, height-6, fc=INK["stage_bg"], ec=INK["stage_edge"],
                               lw=.65, ls=(0,(3,2))))
        ax.text(x+w/2,height-16,title,ha="center",va="center",fontsize=9.5)
        vertex(key, "1", title, font + f"rounded=0;dashed=1;dashPattern=3 2;strokeWidth=0.65;"
               f"fillColor={INK['stage_bg']};strokeColor={INK['stage_edge']};"
               "verticalAlign=bottom;spacingBottom=6;fontSize=9.5;container=1;collapsible=0;",
               x, 3, w, height-6)

    for key, (stage,x,y,w,h,label) in nodes.items():
        stage_x, _, _, color = stages[stage]
        ax.add_patch(Rectangle((x,y),w,h,fc=WHITE,ec=INK["stage_edge"],lw=.55,zorder=3))
        ax.add_patch(Rectangle((x,y),4,h,fc=color,ec="none",zorder=4))
        ax.text(x+(w+4)/2,y+h/2,label,ha="center",va="center",fontsize=8.1,linespacing=1.28,zorder=5)
        vertex(key, stage, label, font + f"rounded=0;whiteSpace=wrap;fillColor={WHITE};"
               f"strokeColor={INK['stage_edge']};strokeWidth=0.55;spacingLeft=4;fontSize=8.1;",
               x-stage_x, y-3, w, h)
        vertex(key+"_stripe", key, "", f"fillColor={color};strokeColor=none;connectable=0;",
               0, 0, 4, h)

    for i, (source,target,points) in enumerate(edges):
        assert all(x1==x2 or y1==y2 for (x1,y1),(x2,y2) in zip(points,points[1:]))
        if len(points)>2:
            ax.plot(*zip(*points[:-1]), color=INK["text"], lw=.7, zorder=2, solid_capstyle="butt")
        ax.add_patch(FancyArrowPatch(*points[-2:], arrowstyle="-|>", mutation_scale=7,
                                     lw=.7, color=INK["text"], shrinkA=0, shrinkB=0, zorder=4))
        # 固定手工折点；不让 Draw.io 的自动正交路由另算一条路径。
        style = f"noEdgeStyle=1;rounded=0;endArrow=block;endSize=5;strokeWidth=0.7;strokeColor={INK['text']};"
        for role,key,(px,py) in [("exit",source,points[0]), ("entry",target,points[-1])]:
            _,x,y,w,h,_ = nodes[key]
            rx, ry = (px-x)/w, (py-y)/h
            assert 0<=rx<=1 and 0<=ry<=1 and (rx in (0,1) or ry in (0,1))
            style += f"{role}X={rx};{role}Y={ry};{role}Perimeter=0;"
        edge = ET.SubElement(root, "mxCell", id=f"edge{i}", parent="1", edge="1",
                             source=source, target=target, style=style)
        geometry = ET.SubElement(edge, "mxGeometry", relative="1", attrib={"as":"geometry"})
        if len(points)>2:
            waypoints = ET.SubElement(geometry, "Array", attrib={"as":"points"})
            for px,py in points[1:-1]:
                ET.SubElement(waypoints, "mxPoint", x=str(px), y=str(py))
    ET.indent(mxfile)
    ET.ElementTree(mxfile).write(OUT/"fig03_roadmap.drawio", encoding="utf-8", xml_declaration=True)
    save(fig,"fig01_workflow","研究技术路线","任务书及 analysis_plan.md",
         "分灾种指数按县排序，用出险次数事后检验。县日模型按市州分组，每轮 4 折、重复 5 轮，共 20 次验证；另做一次性测试与逐市州留出检验。")


def rainfall(train):
    e=pd.read_csv(P/"events_county_day.csv").merge(train.query("flood==1")[["adcode","date"]],validate="one_to_one")
    assert len(e)==e.n_records.sum()==94
    h=e.start_hour_bjt.astype(int).value_counts().reindex(range(24),fill_value=0)
    rain=pd.read_csv(P/"rain_county_day.csv",usecols=["adcode","date","rain_sum_24h"],parse_dates=["date"])
    rain=rain[rain.adcode.isin(train.adcode)].set_index(["adcode","date"]).rain_sum_24h
    assert rain.index.is_unique
    f,ax=panels(2,h=7.2)
    ax[0].bar(h.index,h,color=BLUE,edgecolor=WHITE,linewidth=.45,width=.85)
    ax[0].set(xlabel="事件起始小时（北京时间）",ylabel="事件记录数",xticks=[0,4,8,12,16,20,23])
    tag(ax[0],0)
    med=[]
    for key,l,style in [("date_raw","日期修正前","--o"),("date","日期修正后","-s")]:
        ys=[]
        for k in range(-3,4):
            dates=pd.to_datetime(e[key]).to_numpy(dtype="datetime64[ns]")+np.timedelta64(k,"D")
            ys.append(rain.reindex(pd.MultiIndex.from_arrays([e.adcode,dates])).median())
        ax[1].plot(range(-3,4),ys,style,label=l,color=PALE_BLUE if key=="date_raw" else RED,mec=WHITE,mew=.45)
        med.append(ys[3])
    ax[1].set(xlabel="相对事件日期（天）",ylabel="日雨量中位数（mm）",xticks=range(-3,4));ax[1].legend();tag(ax[1],1)
    save(f,"fig02_alignment","事件起始时刻与雨量日期对齐","data/processed/{events_county_day,rain_county_day,model_table}.csv",
         f"固定修正后入汛的 94 个训练县出险县日。20 时有 {h[20]} 条；当日雨量中位数由 {med[0]:.3f} 变为 {med[1]:.3f} mm。")
    f,ax=panels(2,rows=2,h=10)
    vals=[]
    for i,(col,name,a) in enumerate(zip(WINS,WIN_NAMES,ax.flat)):
        for g,label in [(0,"未出险"),(1,"出险")]:
            x=np.sort(train.loc[train.flood.eq(g),col])
            a.step(np.log1p(x), np.arange(1,len(x)+1)/len(x),where="post",label=label,
                   ls="--" if g==0 else "-",color=PALE_BLUE if g==0 else BLUE)
        ticks=np.array([0,1,5,20,100]); ticks=ticks[ticks<=train[col].max()]
        a.set(xticks=np.log1p(ticks),xticklabels=ticks,xlabel="雨量（mm，对数变换）",ylabel="累计比例")
        a.yaxis.set_major_formatter(PercentFormatter(1,0));tag(a,i,name)
        vals.append(f"{name} {np.median(x):.2f}")
    ax[0,0].legend()
    save(f,"fig03_rain_windows","四个降雨窗口的经验累积分布","data/processed/model_table.csv（训练县）",
         "出险 94 县日，未出险 18,386 县日。横轴按 ln(1+雨量) 定位，标注原始毫米值。出险中位数（mm）为"+"、".join(vals)+"。")


def performance():
    b=read("bayes_cv_folds").query("scheme=='grouped' and mode=='marg'")
    c=read("controls_cv_folds").query("scheme=='grouped' and model=='C3'")
    cv=pd.concat([b,c]); test=read("test_metrics").query("subset=='全部'")
    pooled=md_table("loco_results","scope").query("scope=='全省'").set_index("model")
    f,ax=panels(2,h=7.8); nums=[]
    for i,(metric,label) in enumerate([("roc_auc","ROC-AUC"),("log_loss","对数损失")]):
        for j,m in enumerate(COL):
            v=cv[cv.model.eq(m)][metric]; assert len(v)==20
            row=test[test.model.eq(m)&test.metric.eq(metric)&(test["mode"].eq("marg")|test["mode"].isna())].iloc[0]
            p=float(pooled.loc[MODE[m],metric])
            for k,q in enumerate([[v.quantile(.05),v.mean(),v.quantile(.95)],[row.lower95,row.estimate,row.upper95],[p,p,p]]):
                interval(ax[i],k+(j-1)*.17,q,COL[m],MARK[m])
            nums.append(f"{m} {label} {v.mean():.4f} / {row.estimate:.4f} / {p:.4f}")
        if metric=="log_loss":
            b0=read("mean_baseline")
            for k,sc in enumerate(["20折交叉验证","一次性测试","逐个留出市州"]):
                ax[i].plot(k+.34,b0.set_index("scheme").loc[sc,"log_loss"],B0M,color=B0C,ms=5)
        ax[i].set(xticks=range(3),xticklabels=["交叉验证","一次性测试","逐个留出市州"],ylabel=label,xlim=(-.5,2.6))
        tag(ax[i],i)
    f.legend(handles=handles()+[Line2D([],[],color=B0C,marker=B0M,ls="none",ms=5,label=NAME["B0"]+"（仅对数损失）")],ncol=4,loc="outside lower center",columnspacing=.8)
    save(f,"fig04_performance","三种检验的模型表现","outputs/model/{bayes_cv_folds.csv,controls_cv_folds.csv,test_metrics.csv,loco_results.md}",
         "依次为 20 折均值（线段为折 P5–P95）、一次性测试估计（95% 县聚类区间）、逐市州留出全省合并点估计。"+"；".join(nums)+"。")


def coefficients():
    names=["当天最大 3 小时雨量","前 7 天累计雨量","山地易发性","平地易发性","雨量 × 山地易发性","县人口（对数）"]
    f,ax=panels(2,h=8,width_ratios=[1.6,1]); vals=[]
    for j,m in enumerate(["M","C2"]):
        with xr.open_dataset(M/f"posterior_final_{m}.nc",group="posterior",engine="h5netcdf") as ds:
            assert list(ds.term.values)==["lr_rain_max_3h","lr_rain_prev_7d","susc_mtn_tr","susc_flat_tr","trigger_x_susc_mtn","log_pop2025"][:ds.sizes["term"]]
            for i,t in enumerate(ds.term.values):
                v=np.exp(ds.beta.sel(term=t).values)
                interval(ax[0],i+(j-.5)*.24,[np.quantile(v,.05),v.mean(),np.quantile(v,.95)],COL[m],MARK[m],True)
                if i==0: vals.append(f"{m} 当天雨量比值比 {v.mean():.2f}")
            for i,t in enumerate(["sigma_city","sigma_county"]):
                v=ds[t].values
                interval(ax[1],i+(j-.5)*.16,[np.quantile(v,.05),v.mean(),np.quantile(v,.95)],COL[m],MARK[m],True)
    ax[0].set(xscale="log",yticks=range(6),yticklabels=names,xlabel="比值比（对数轴）");ax[0].axvline(1,ls="--",color=INK["muted"],lw=.8,zorder=0)
    ax[0].set_xticks([.3,.5,1,2,4],["0.3","0.5","1","2","4"])
    ax[1].set(yticks=[0,1],yticklabels=["市州","县"],xlabel="随机截距标准差",ylim=(-.6,1.6),xlim=(0,None))
    for i,a in enumerate(ax): a.invert_yaxis();tag(a,i)
    ax[1].legend(handles=handles()[:2],loc="lower right")
    save(f,"fig05_coefficients","最终模型的固定效应与随机截距标准差","outputs/model/posterior_final_{M,C2}.nc",
         "点为后验均值，线段为 90% 等尾可信区间。固定效应对每个后验抽样取指数，表示标准化变量增加一个单位的比值比。"+"；".join(vals)+"。")


def wilson_ci(k, n, z=1.959963984540054):
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * np.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return np.maximum(0.0, center - half), np.minimum(1.0, center + half)


def calibration():
    d=read("test_predictions")
    f,a=panels(h=8.5); nums=[]
    jitter={"M":0.955,"C2":1.0,"C3":1.045}
    xmax=0.025
    for m,col in MODE.items():
        grp=d.groupby(pd.qcut(d[col],5),observed=True)
        xm=grp[col].mean().to_numpy()
        n=grp["flood"].count().to_numpy()
        k=grp["flood"].sum().to_numpy()
        y=k/n
        lo,hi=wilson_ci(k,n)
        xj=xm*jitter[m]
        a.errorbar(xj,y,yerr=[y-lo,hi-y],fmt=MARK[m]+"-",color=COL[m],mec=WHITE,mew=.45,
                   ecolor=COL[m],elinewidth=.85,capsize=2.2,capthick=.75,alpha=.92,label=NAME[m])
        xmax=max(xmax,float(xm.max()))
        counts=",".join(str(int(v)) for v in k)
        nums.append(f"{m} 各组阳性数 [{counts}]，最高组预测/实际 {xm[-1]:.2%}/{y[-1]:.2%}")
    x=np.geomspace(d[list(MODE.values())].quantile(.1).min(),xmax,100)
    a.plot(x,x,ls=":",color=INK["muted"],label="理想校准")
    a.set(xscale="log",ylim=(-0.0018,0.043),xlabel="组均预测出险概率（对数轴）",ylabel="组内实际出险率（附 95% 二项区间）")
    a.yaxis.set_major_formatter(PercentFormatter(1,1))
    a.xaxis.set_major_formatter(PercentFormatter(1,1));a.legend(ncol=1,loc="upper left")
    save(f,"fig06_calibration","一次性测试集五组等频校准（附 95% Wilson 二项区间）","outputs/model/test_predictions.csv",
         "各模型独立等频分 5 组（每组 1,134–1,137 县-日），误差棒为 95% Wilson 二项区间；"+"；".join(nums)+"。")


def cities():
    d=read("loco_by_city")
    order=d[d.model.eq("C2_marg")].sort_values(["events","city_code"]).set_index("city_code")
    f,a=panels(h=13)
    a.grid(axis="y",color=INK["grid"],lw=.4)
    for j,m in enumerate(COL):
        g=d[d.model.eq(MODE[m])].set_index("city_code").loc[order.index]
        for test,marker in [(True,"D"),(False,"o")]:
            mask=g.original_test.eq(test)
            a.scatter(g.loc[mask,"log_loss"],np.arange(len(g))[mask]+(j-1)*.22,s=16,marker=marker,
                      edgecolors=WHITE if test else COL[m],facecolors=COL[m] if test else WHITE,
                      linewidths=.5 if test else .85)
    a.set(yticks=range(21),yticklabels=[f"{s}（{n}）" for s,n in zip(order.scope,order.events)],xlabel="留出市州的对数损失")
    a.invert_yaxis();f.legend(handles=[Line2D([],[],color=c,lw=2,label=NAME[m]) for m,c in COL.items()]+
        [Line2D([],[],marker=mk,ls="none",mec=INK["muted"],mfc=fc,label=l) for mk,fc,l in [("D",INK["muted"],"原测试市州"),("o",WHITE,"原训练市州")]],loc="outside lower center",ncol=3,columnspacing=.8)
    save(f,"fig07_city_loss","逐市州留出的对数损失","outputs/model/loco_by_city.csv",
         f"21 个市州按出险县日数升序，括号内为数量；原测试市州 5 个。C2 对数损失范围 {order.log_loss.min():.4f}–{order.log_loss.max():.4f}。")


def probability():
    t=md_table("thresholds","口径").query("口径=='边际'")
    path=M/"posterior_final_C2.nc"
    with xr.open_datatree(path,engine="h5netcdf") as fit:
        par=fit.posterior.dataset.stack(sample=("chain","draw"))
        scale=dict(zip(fit.attrs["scaler_columns"].split(","),zip(fit.attrs["scaler_mean"],fit.attrs["scaler_scale"])))
        b=par.beta.sel(term="lr_rain_max_3h").values
        ant=par.beta.sel(term="lr_rain_prev_7d").values
        alpha=par.alpha.values
        sd=np.hypot(par.sigma_city.values,par.sigma_county.values)
    mu,s=scale["lr_rain_max_3h"]; am,astd=scale["lr_rain_prev_7d"]
    nodes,w=np.polynomial.hermite.hermgauss(20)
    noise=sd[:,None]*np.sqrt(2)*nodes
    f,axes=panels(2,h=8,sharey=True);nums=[]
    for i,(sc,g) in enumerate(t.groupby("前期档",sort=False)):
        a=axes[i]; ant_mm=g["前期雨量_mm"].iloc[0]
        intercept=alpha + ant*(np.log1p(ant_mm)-am)/astd
        grid=np.linspace(0,60,121)
        q=[]
        for r in grid:
            eta=intercept+b*(np.log1p(r)-mu)/s
            q.append(np.quantile(expit(eta[:,None]+noise) @ (w/np.sqrt(np.pi)),[.05,.5,.95]))
        lo,mid,hi=np.array(q).T
        a.fill_between(grid,lo,hi,color=COL["C2"],alpha=.18,label="90% 可信区间")
        a.plot(grid,mid,color=COL["C2"],label="后验中位数")
        # 三个标签在数据点右侧左对齐；左侧点引线最高，横段从相邻引线上方通过。
        for (target,r), (xx,yy) in zip(g[["p_star","中位数_mm"]].to_numpy(),
                                        [(16,.30),(16,.24),(16,.18)], strict=True):
            a.plot(r,target,"o",color=RED,ms=3.8,mec=WHITE,mew=.45,zorder=4)
            a.annotate(f"{target:.0%}：{r:.1f} mm",(r,target),xytext=(xx,yy),fontsize=7.5,
                       ha="left", va="center", bbox=dict(fc=WHITE,ec="none",alpha=.85,pad=.6),
                       arrowprops=dict(arrowstyle="-",color=INK["muted"],lw=.6,
                                       connectionstyle="angle,angleA=180,angleB=90",shrinkA=2))
        a.set(xlabel="当天最大 3 小时雨量（mm）",xlim=(0,60),ylim=(0,.42))
        title = "前期雨量中位数" if i==0 else "前期雨量第 90 百分位"
        tag(a,i,f"{title} ({ant_mm:.1f} mm)")
        nums.append("、".join(f"{x:.2f}" for x in g["中位数_mm"]))
    axes[0].set_ylabel("全省口径出险概率");axes[0].yaxis.set_major_formatter(PercentFormatter(1,0));axes[0].legend()
    save(f,"fig08_province_probability","全省边际出险概率与临界雨量","outputs/model/{posterior_final_C2.nc,thresholds.md}",
         "结局为被报道的出险，雨量为 GSMaP 县域平均。两档前期的 1%、2%、5% 边际阈值中位数（mm）依次为"+"；".join(nums)+"。")


def correlations():
    d=pd.read_csv(P/"thresholds_county.csv").query("p_star==.02 and antecedent=='median'").set_index("adcode")
    assert len(d)==183
    raw=pd.read_csv(P/"model_table.csv",usecols=["adcode","flood","rain_max_3h"]).groupby("adcode")
    np.testing.assert_allclose(d.n_events,raw.flood.sum().reindex(d.index))
    np.testing.assert_allclose(d.observed_max_3h_mm,raw.rain_max_3h.max().reindex(d.index))
    f,ax=panels(2,h=7,sharey=True)
    for i,(col,label) in enumerate([("n_events","汛期出险县日数"),("observed_max_3h_mm","汛期最大 3 小时雨量（mm）")]):
        a=ax[i];r=d[col].corr(d.threshold_median_mm,method="spearman")
        a.scatter(d[col],d.threshold_median_mm,s=13,c=BLUE,alpha=.72,edgecolor=WHITE,lw=.35)
        a.set_xlabel(label);tag(a,i,f"秩相关系数 r = {r:.2f}".replace("-", "−"))
    ax[0].set_ylabel("各县临界雨量（mm）")
    save(f,"fig09_county_thresholds","县级临界雨量与事件频率、雨量的关联","data/processed/{thresholds_county,model_table}.csv",
         "183 县，出险概率 2%、前期中位数档。Spearman 秩相关分别为 −0.81 和 0.12。")


def decision():
    d=read("decision_curves");f,ax=panels(2,h=8.5)
    for m,label,c,ls in [("all","全部转移",INK["muted"],":"),("none","从不转移",INK["text"],"-."),
                          *[(m,NAME[m],COL[m],ls) for m,ls in zip(COL,["--","-",(0,(4,1,1,1))])]]:
        g=d[d.model.eq(m)].sort_values("p_t")
        for a,col in zip(ax,["NB","V"]):
            a.plot(g.p_t,g[col],label=label,color=c,ls=ls)
        if m=="C2": ax[0].fill_between(g.p_t,g.NB_lower95,g.NB_upper95,color=c,alpha=.16,label="分县降雨模型 95% 区间")
    b0=read("mean_baseline_dc").sort_values("p_t")
    for a,col in zip(ax,["NB","V"]):
        a.plot(b0.p_t,b0[col],label=NAME["B0"],color=B0C,ls=(0,(1,1.5)),lw=1.6)
    for i,a in enumerate(ax):
        a.set(xscale="log",xlabel="成本损失比 C/L",ylabel=["净收益","相对经济价值"][i])
        a.set_xticks([.001,.005,.01,.05],["0.001","0.005","0.01","0.05"]);tag(a,i)
    ax[0].set_ylim(-.002,.0066)
    ax[1].set_ylim(-1,.8)
    ax[1].text(.98,.035,"参照线超出范围部分已截断",transform=ax[1].transAxes,
               ha="right",va="bottom",fontsize=7.5,bbox=dict(facecolor=WHITE,edgecolor="none",alpha=.86,pad=1.5))
    labels, names = ax[0].get_legend_handles_labels()
    f.legend(labels,names,ncol=3,loc="outside lower center",fontsize=7.5)
    g=d[d.model.eq("C2")&d.p_t.isin([.01,.02,.05])]
    save(f,"fig10_decision","净收益与相对经济价值","outputs/model/decision_curves.csv",
         "净收益显示范围为 −0.002 至 0.0066，完整保留 C2 的 95% 县聚类区间；相对经济价值显示范围为 −1 至 0.8。参照线超出范围部分已截断。C/L 为 0.01、0.02、0.05 时，相对经济价值分别为 "+"、".join(f"{v:.3f}" for v in g.V)+"。")


def evacuations():
    d=read("evacuation_scenarios").query("暴露=='陡坡缓冲区人口' and 范围=='全部'").sort_values("C_L")
    f,a=panels(h=8)
    for j,(var,c,mk) in enumerate([("转移",BLUE,"o"),("安置",LIGHT_BLUE,"s")]):
        for i,(_,row) in enumerate(d.iterrows()):
            interval(a,i+(j-.5)*.18,row[[var+"P5",var+"中位数",var+"P95"]].astype(float).values/1e4,c,mk,
                     label=var if i==0 else None)
    observed=pd.read_csv(M/"evacuation_county_days.csv").y.sum()
    a.axhline(observed/1e4,color=RED,ls="--",label=f"实际记录转移 {observed:,.0f} 人次")
    a.set(xticks=range(3),xticklabels=["0.01","0.02","0.05"],xlim=(-.4,2.4),ylim=(0,None),
          xlabel="成本损失比 C/L",ylabel="全省汛期合计（万人次）");a.legend()
    save(f,"fig11_evacuation","汛期转移与安置情景","outputs/model/{evacuation_scenarios,evacuation_county_days}.csv",
         "陡坡人口口径，含零暴露县日，点为中位数，线为 90% 区间。转移中位数为 "+"、".join(f"{x:,}" for x in d["转移中位数"])+" 人次，实际记录 59,740 人次。")


def robustness():
    d=read("robustness").query("section=='province' and p==.02").set_index("case")
    supp=json.loads((M/"report_revision_supplements.json").read_text(encoding="utf-8"))["calibration_sensitivity"]
    rows=[
        ("主结果（分县降雨模型）", d.loc["C2",["p05","median","p95"]].astype(float).tolist(), COL["C2"], "s"),
        ("改用分县降雨地形模型", d.loc["M",["p05","median","p95"]].astype(float).tolist(), BLUE, "o"),
        ("控制到市州驻地距离", d.loc["R1",["p05","median","p95"]].astype(float).tolist(), BLUE, "o"),
        ("严格标签（结构化损害为正）", d.loc["R2",["p05","median","p95"]].astype(float).tolist(), BLUE, "o"),
        ("偏远县漏报 ×1.5", d.loc["R3_1.5",["p05","median","p95"]].astype(float).tolist(), BLUE, "o"),
        ("偏远县漏报 ×2", d.loc["R3_2",["p05","median","p95"]].astype(float).tolist(), BLUE, "o"),
        ("偏远县漏报 ×3", d.loc["R3_3",["p05","median","p95"]].astype(float).tolist(), BLUE, "o"),
        ("不做日期校正", d.loc["R4",["p05","median","p95"]].astype(float).tolist(), BLUE, "o"),
        ("地形模型改用陡坡人口", d.loc["R5",["p05","median","p95"]].astype(float).tolist(), BLUE, "o"),
        ("改用统一回归模型（经验边际）", [supp["C3_p02_boot90_marginal183"][0], supp["C3_marginal183_threshold_mm"]["0.02"], supp["C3_p02_boot90_marginal183"][1]], COL["C3"], "^"),
        ("分县模型截距再校准（逐州留出）", [supp["C2_recal_loco"]["p05"], supp["C2_recal_loco"]["median"], supp["C2_recal_loco"]["p95"]], "#9C6214", "D"),
        ("分县模型截距再校准（分组验证）", [supp["C2_recal_cv"]["p05"], supp["C2_recal_cv"]["median"], supp["C2_recal_cv"]["p95"]], "#9C6214", "D"),
    ]
    f,a=panels(h=10.2)
    a.axvline(d.loc["C2","median"],color=INK["stage_edge"],ls="--",lw=.8,zorder=1)
    a.axhline(8.5,color=INK["grid"],ls=":",lw=.8,zorder=1)
    for i,(lab,q,c,mk) in enumerate(rows):
        interval(a,i,q,c,mk,True)
    a.set(yticks=range(len(rows)),yticklabels=[r[0] for r in rows],xlabel="全省临界雨量（mm）");a.invert_yaxis()
    save(f,"fig12_robustness","稳健性与校准敏感性情景下的全省临界雨量",
         "outputs/model/{robustness.csv,report_revision_supplements.json}",
         "前期中位数档、2% 出险概率，点和横线为中位数与 90% 区间（统一回归为县聚类重抽样 90% 区间）。各情景中位数（mm）："+"、".join(f"{r[0]} {r[1][1]:.2f}" for r in rows)+"。")


def learning():
    d=read("learning_curve");ext=md_table("learning_curve","metric|free_intercept")
    ext=ext[ext.scope.eq("全部拟合")&~ext.free_intercept].set_index("metric")
    f,ax=panels(2,h=8)
    for col,l,c,mk in [("event_ratio","有事件县",BLUE,"o"),("zero_ratio","零事件县",LIGHT_BLUE,"s"),("province_ratio","全省",RED,"^")]:
        med=d.groupby("fraction")[["events",col]].median()
        ax[0].scatter(d.events,d[col],s=11,alpha=.55,c=c,marker=mk,edgecolors=WHITE,linewidths=.35)
        ax[0].plot(med.events,med[col],marker=mk,color=c,mec=WHITE,mew=.45,label=l)
    ax[0].set(yscale="log",xlabel="训练出险县日数",ylabel="阈值区间上限 / 下限");ax[0].legend()
    x=np.geomspace(d.events.max(),3000,240)
    for col,l,c in [("all_ratio","全部训练县",LIGHT_BLUE),("event_ratio","有事件县",BLUE)]:
        y=np.exp(ext.loc[col,"c"]/np.sqrt(x))
        ax[1].plot(x,y,ls="--",color=c,label=l)
        ax[1].plot(float(ext.loc[col,"E"]),1.5,"o",ms=4,color=c,mec=WHITE,mew=.45)
    ax[1].axhline(1.5,ls="--",color=INK["muted"],label="目标比值 1.5")
    ax[1].set(xscale="log",yscale="log",xlabel="训练出险县日数",ylabel="阈值区间上限 / 下限")
    ax[1].set_xticks([100,300,1000,3000],["100","300","1000","3000"]);ax[1].legend()
    for a,ts in zip(ax,[[2,5,10,20,50],[1.5,2,3,5]]): a.set_yticks(ts,[str(x) for x in ts])
    tag(ax[0],0,"子样本实测");tag(ax[1],1,"外推，仅作量级参考")
    save(f,"fig13_learning","训练事件数、阈值区间比及无截距外推","outputs/model/{learning_curve.csv,learning_curve.md}",
         "31 次已有拟合；散点为重复，实线连接各档中位数。虚线按既有无截距系数外推。区间比降至 1.5 的中心估计为全部训练县 2,105、有事件县 1,461 个出险县日。")


def ppc():
    d=md_table("bayes_fit_full","city_code|observed")
    cities=read("loco_by_city").drop_duplicates("city_code").set_index("city_code").scope
    d=d.sort_values("observed")
    f,a=panels(h=10)
    for i,(_,row) in enumerate(d.iterrows()):
        interval(a,i,[row.p05,row.p50,row.p95],COL["M"],"o",True,label="预测中位数与 90% 区间" if i==0 else None)
        a.plot(row.observed,i,"x",color=RED,ms=6,mew=1.2,label="实际观测" if i==0 else None)
    a.set(yticks=range(len(d)),yticklabels=cities.reindex(d.city_code),xlabel="汛期出险县日数");a.invert_yaxis();a.legend()
    k=d.observed.between(d.p05,d.p95).sum()
    save(f,"figA1_predictive_check","训练市州的 M 后验预测检查","outputs/model/bayes_fit_full.md（19 的预测检查表）、loco_by_city.csv（市州名称）",
         f"{len(d)} 个训练市州，94 个观测出险县日；{k} 个市州的观测数落在各自 90% 后验预测区间内。")
    for ext in ("png", "pdf"):
        shutil.copy2(OUT / f"figA1_predictive_check.{ext}", OUT / f"figE1_predictive_check.{ext}")


def main():
    OUT.mkdir(exist_ok=True)
    apply_journal_style()
    train=runpy.run_path(str(S/"12_reporting_bias_diag.py"))["train_rows"](WINS)
    study_area(); roadmap(); rainfall(train); performance(); coefficients(); calibration(); cities()
    probability(); correlations(); decision(); evacuations(); robustness(); learning(); ppc()
    assert len(notes)==15
    index = """# 报告配图修改清单与核对依据

下表按 Word 正文图号排列。文件名保留原编号，报告插图 PNG 均为 600 dpi。脚本 29 同时生成同名 PDF，技术路线图另有可编辑源文件。

| 报告图号 | 图片路径（相对于本清单） |
|---|---|
| 1 | [研究区地形与行政区划](fig00_study_area.png) |
| 2 | [事件时间与降雨日期对齐](fig02_alignment.png) |
| 3 | [技术路线](fig01_workflow.png) · [可编辑 Draw.io](fig03_roadmap.drawio) |
| 4 | [降雨分布](fig03_rain_windows.png) |
| 5 | [风险分级双联主图](../maps/fig05_risk_classes.png) · 原单图 [(a) 山洪地灾](../maps/risk_mtn.png)、[(b) 内涝](../maps/risk_flat.png) |
| 6 | [模型表现](fig04_performance.png) |
| 7 | [校准曲线](fig06_calibration.png) |
| 8 | [逐市州对数损失](fig07_city_loss.png) |
| 9 | [模型系数](fig05_coefficients.png) |
| 10 | [出险概率与当天雨量](fig08_province_probability.png) |
| 11 | [临界雨量与不确定性](../maps/threshold_c2_p02.png) |
| 12 | [各县临界雨量与事件、雨量的关系](fig09_county_thresholds.png) |
| 13 | [决策曲线](fig10_decision.png) |
| 14 | [转移与安置](fig11_evacuation.png) |
| 15 | [稳健性情景](fig12_robustness.png) |
| 16 | [学习曲线](fig13_learning.png) |
| E1 | [后验预测检查](figE1_predictive_check.png)（兼容旧名 `figA1_predictive_check.png`） |

新增 [plot_style.py](../../scripts/plot_style.py) 统一字体、色板、图框及 GIS 要素。
改动 [map_03_risk_maps.py](../../scripts/map_03_risk_maps.py)（图 5，同时更新同入口的 [山地易发性](../maps/susc_mtn.png) 与 [内涝易发性](../maps/susc_flat.png)）、
[map_04_threshold_map.py](../../scripts/map_04_threshold_map.py)（图 11）及 [29_report_figures.py](../../scripts/29_report_figures.py)（其余各图）。
[CLAUDE.md](../../CLAUDE.md) 和 [worklog.md](../../worklog.md) 登记脚本与验收情况。

替换进 Word 后，建议按最终栏宽复看图 5 的县数、图 8 的市州行、图 10 的三个阈值标注、图 11 的区间图例。图 3 改为从左到右阅读，原图注中的方向和左右分支描述应随替换更新。图 9 的无效应参考线和图 16 的目标比值参考线现为虚线。

## 图注与既有数值

"""
    (OUT/"README.md").write_text(index+"\n\n".join(notes)+"\n")



if __name__=="__main__":
    main()
