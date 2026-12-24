"""T12b 计划外逐市州留出稳健性分析。读取 08 全汛期表、03 原始静态因子、03d 人口、
T03 县风险指数及 B 检查点冻结模型代码。用每轮其余 20 市州重算经验秩、标准化和
交互，以 20 节点边际概率预测未见地区；按模型缓存预测、实际种子及每次尝试的诊断。
输出 loco_predictions.csv、loco_by_city.csv、loco_results.md、fig_loco_by_city.png。
"""
from pathlib import Path
import hashlib
import json
import os
import runpy
from tempfile import NamedTemporaryFile
from time import monotonic

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import expit
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
P = ROOT/"data/processed"
OUT = ROOT/"outputs/model"
FROZEN = OUT/"frozen_before_test"
CACHE = OUT/"_loco_cache"
REPORT = OUT/"loco_results.md"
METHOD = """# 逐市州留出稳健性分析

## 方法

测试（T12）已完成。本分析是**计划外稳健性分析**：回答“换一组留出市州，结论会怎样”。**不据此修改任何模型、变量、先验、阈值**；主结论仍以 20 折交叉验证和 T12 为准。

约束：(1) 模型设定（窗口、变量、先验、采样与重试规则）原样沿用冻结版本，不做任何选择；(2) 标准化参数与易发性指数的参照分布每轮只用当轮 20 个市州重算；(3) 结果分“原 5 个测试市州”与“原 16 个训练市州”两组报告，后者因模型设定曾用其标签选择而可能略偏乐观；(4) 定位为计划外稳健性分析，不据此修改任何模型、变量或阈值，主结论仍以 20 折交叉验证与 T12 测试为准。

逐市州、全省、原两组统一列任务书指定的损失、Brier、ROC、AP、正例率、校准斜率、O/E、县级 Spearman，并一并列 T12 校准截距和固定误报率 1%/5% 检出率；保留零阳性市州的损失、Brier、O/E=0，无定义项列“不适用”，县数<3 仅置县级 r 不适用，完全分离的斜率也列不适用。一致性以边际预测计数，损失比较分母为所有有阳性市州，M 与 T03 的 r 比较分母为其中两者均有定义的市州并列出不适用数。

县级 Spearman 在“全省合并”和“两组合并”层面，用全部 183 县（或该组的县）一次性计算，不是逐市州平均；逐市州 r 只在逐市州表中列出。

种子取 42 加市州代码升序的零起编号。M、C2 使用四链各 1000 次预热、1000 次抽样，target_accept=0.9；变更 4 的重试依次取 2000/0.97、3000/0.99。marg 为新地区随机截距的 20 点 Gauss–Hermite 边际预测，cond 为置零敏感性。C3 为 Firth + FLIC。各表用于当日出险判别，逐市州分布展示地区差异。
"""
features = runpy.run_path(str(FROZEN/"08_build_model_table.py"))
bayes = runpy.run_path(str(FROZEN/"18_bayes_cv.py"))
controls = runpy.run_path(str(FROZEN/"17_controls_cv.py"))
metrics = runpy.run_path(str(ROOT/"scripts/20_test_eval.py"))["measures"]
HELD = features["TEST_CITIES"]
PROBS = ["M_marg","M_cond","C2_marg","C2_cond","C3"]


def indices(static,codes):
    mask=static.index.isin(codes)
    assert mask.sum()==len(codes) and static.index.is_unique and len(static)==183
    result=pd.DataFrame(index=static.index)
    for name,cols in features["SUSC_COMPONENTS"].items():
        values=static[cols]
        assert np.isfinite(values).all().all()
        ref=values.loc[mask]
        ranks={}
        for c in cols:
            ordered=np.sort(ref[c])
            left=ordered.searchsorted(values[c],side="left")
            right=ordered.searchsorted(values[c],side="right")
            ranks[c]=(left+right)/(2*len(ordered))
        result[name]=pd.DataFrame(ranks,index=static.index).mean(axis=1)
        np.testing.assert_array_equal(result.loc[mask,name],((ref.rank(method="average")-.5)/len(ref)).mean(axis=1))
    return result


def data():
    fields=["adcode","date","city_code","city_name","split","flood","rain_max_3h","rain_prev_7d",*features["SUSC_COMPONENTS"]]
    d=pd.read_csv(P/"model_table.csv",usecols=fields,float_precision="round_trip")
    assert len(d)==24156 and d.adcode.nunique()==183 and d.city_code.nunique()==21 and d.flood.sum()==136
    assert not d.duplicated(["adcode","date"]).any() and d.groupby("adcode").size().eq(132).all()
    assert d.split.eq("test").equals(d.city_code.isin(HELD))
    # GEE 当前导出 adcode，历史静态表使用 county_code。
    static=pd.read_csv(ROOT/"data/raw/gee/sichuan_county_static_indicators.csv").rename(columns={"county_code":"adcode"})
    assert static.columns.is_unique and len(static)==183
    static=static.set_index("adcode",verify_integrity=True)
    train_codes=d.loc[d.split.eq("train"),"adcode"].unique()
    assert len(train_codes)==140
    ref=indices(static,train_codes)
    for col in ref:
        np.testing.assert_array_equal(d[col],d.adcode.map(ref[col]))
    pop=pd.read_csv(ROOT/"data/raw/gee/sichuan_county_worldpop2025_buffer.csv").set_index("adcode",verify_integrity=True)
    d["log_pop2025"]=np.log(d.adcode.map(pop.pop2025_total))
    for c in ["rain_max_3h","rain_prev_7d"]:
        d["lr_"+c]=np.log1p(d[c])
    assert d.notna().all().all()
    print("原 140 县参照自测通过，两列 × 24156 个值精确相等。",flush=True)
    return d,static


def fit_predict(kind,city,seed,train,val,signature):
    path=CACHE/f"{city}_{kind}_{seed}.npz"
    if path.exists():
        with np.load(path,allow_pickle=False) as entry:
            assert str(entry["signature"])==signature
            np.testing.assert_array_equal(entry["index"],val.index)
            return entry["prob"],json.loads(str(entry["history"]))
    history=[]
    if kind=="C3":
        win=controls["windows"]
        cols=win["predictor_columns"]("lr_rain_max_3h","lr_rain_prev_7d")
        pipe=win["design_pipeline"]()
        _,beta=controls["firth_flic"](pipe.fit_transform(train[cols]),train.flood)
        prob=expit(beta[0]+pipe.transform(val[cols])@beta[1:])[:,None]
    else:
        graph,design,_=bayes["build"](train,kind)
        fit,_=bayes["sample"](graph,seed,1000,history,scheme="loco",city_code=int(city),model=kind)
        cond,marg=bayes["predict"](fit,design(val),val,False)
        prob=np.column_stack([marg,cond])
    assert np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()
    with NamedTemporaryFile(dir=CACHE,delete=False) as tmp:
        np.savez_compressed(tmp,signature=signature,index=val.index,prob=prob,history=json.dumps(history))
    os.replace(tmp.name,path)
    return prob,history


def summary(frame,scope):
    county=frame.groupby("adcode")
    observed=county.flood.sum()
    rows=[]
    for col in [*PROBS,"R_mtn"]:
        pred=county[col].first() if col=="R_mtn" else county[col].sum()
        corr=spearmanr(observed,pred).statistic if len(observed)>=3 and observed.nunique()>1 and pred.nunique()>1 else np.nan
        m={} if col=="R_mtn" else metrics(frame.flood.to_numpy(),frame[col].to_numpy())
        rows.append(dict(scope=scope,model=col,counties=len(observed),days=len(frame),events=int(observed.sum()),
                         **m,county_rho=corr))
    return rows


def table(df):
    lines=["|"+"|".join(df.columns)+"|","|"+"|".join(["---"]*len(df.columns))+"|"]
    for row in df.itertuples(index=False,name=None):
        vals=["不适用" if pd.isna(v) else f"{v:.6f}" if isinstance(v,float) else str(v) for v in row]
        lines.append("|"+"|".join(vals)+"|")
    return lines


def main():
    start=monotonic()
    if not REPORT.exists():
        REPORT.write_text(METHOD)
    CACHE.mkdir(exist_ok=True)
    d,static=data()
    hasher=hashlib.sha256()
    for path in [P/"model_table.csv",ROOT/"data/raw/gee/sichuan_county_static_indicators.csv",
                 ROOT/"data/raw/gee/sichuan_county_worldpop2025_buffer.csv",FROZEN/"SHA256SUMS.txt",Path(__file__)]:
        hasher.update(path.read_bytes())
    sig=hasher.hexdigest()
    chunks,history=[],[]
    for i,city in enumerate(sorted(d.city_code.unique())):
        mask=d.city_code.eq(city)
        train,val=d.loc[~mask].copy(),d.loc[mask].copy()
        ref=indices(static,train.adcode.unique())
        assert train.city_code.nunique()==20 and not val.adcode.isin(train.adcode).any()
        for col in ref:
            train[col]=train.adcode.map(ref[col])
            val[col]=val.adcode.map(ref[col])
        out=val[["adcode","date","city_code","city_name","flood"]].copy()
        for kind in ["M","C2","C3"]:
            p,h=fit_predict(kind,city,42+i,train,val,sig)
            history.extend(h)
            out[[kind] if kind=="C3" else [kind+"_marg",kind+"_cond"]]=p
        chunks.append(out)
    o=pd.concat(chunks).sort_index()
    keys=["adcode","date","city_code","flood"]
    pd.testing.assert_frame_equal(o[keys],d[keys])
    assert len(o)==24156 and o.flood.sum()==136 and not o.duplicated(["adcode","date"]).any()
    risk=pd.read_csv(P/"risk_index_county.csv").set_index("adcode",verify_integrity=True)
    o["R_mtn"]=o.adcode.map(risk.R_mtn)
    assert o.notna().all().all()
    o.to_csv(OUT/"loco_predictions.csv",index=False)
    cities=[]
    for city,g in o.groupby("city_code"):
        cities.extend(dict(city_code=city,original_test=city in HELD,**r) for r in summary(g,g.city_name.iloc[0]))
    cities=pd.DataFrame(cities)
    cities.to_csv(OUT/"loco_by_city.csv",index=False)
    held=o.city_code.isin(HELD)
    pooled=pd.DataFrame(summary(o,"全省")+summary(o[held],"原5市州")+summary(o[~held],"原16市州"))
    pos=cities[cities.events.gt(0)]
    loss=pos.pivot(index="city_code",columns="model",values="log_loss")
    rho=pos.pivot(index="city_code",columns="model",values="county_rho")[["M_marg","R_mtn"]].dropna()
    text=(f"有正例的 {len(loss)} 个市州中，M 对 C2 的损失更低 {sum(loss.M_marg<loss.C2_marg)}/{len(loss)}，"
          f"M 对 C3 更低 {sum(loss.M_marg<loss.C3)}/{len(loss)}。县级 r 两者均有定义时，"
          f"M 高于 T03 的市州为 {sum(rho.M_marg>rho.R_mtn)}/{len(rho)}；有正例但不适用 {len(loss)-len(rho)} 个。")
    grid=cities[cities.model.isin(["M_marg","C2_marg","C3"])].pivot(index="city_code",columns="model",values="log_loss")
    order=cities.drop_duplicates("city_code").sort_values(["events","city_code"])
    fig,ax=plt.subplots(figsize=(11,5),layout="constrained")
    for i,(model,color) in enumerate(zip(["M_marg","C2_marg","C3"],["#005a88","#b35218","#17805e"])):
        for held,mark in [(False,"o"),(True,"^")]:
            ix=np.flatnonzero(order.original_test.to_numpy()==held)
            ax.scatter(ix+(i-1)*.19,grid.loc[order.city_code.iloc[ix],model],color=color,marker=mark,s=34,
                       label=f"{model} ({'original test' if held else 'original train'})")
    ax.set_xticks(range(len(order)),[f"{c}\n({n})" for c,n in zip(order.city_code,order.events)],rotation=55)
    ax.set(xlabel="Prefecture code (event county-days)",ylabel="Held-out log loss")
    ax.legend(fontsize=8,ncol=3); fig.savefig(OUT/"fig_loco_by_city.png",dpi=180); plt.close(fig)
    hist=pd.DataFrame(history)
    final=hist.groupby(["city_code","model"]).tail(1)
    assert len(final)==42 and not final.duplicated(["city_code","model"]).any()
    report=[METHOD,"","原 140 县参照下，两指数对 24,156 行逐值严格相等；183 县 × 132 天均恰好获得一次折外预测。",
            "",text,"","## 合并及原两组","",*table(pooled),"","## 逐市州","",*table(cities),
            "","![逐市州验证损失](fig_loco_by_city.png)","","## 贝叶斯采样诊断（含各次重试）","",
            f"42 次拟合中 {final.converged_strict.sum()} 次最终严格达标。","",*table(hist),"",
            f"累计采样和收敛诊断 {hist.seconds.sum():.1f} 秒；本次运行总耗时 {monotonic()-start:.1f} 秒。"]
    REPORT.write_text("\n".join(report)+"\n")
    print(text,flush=True)


if __name__=="__main__":
    main()
