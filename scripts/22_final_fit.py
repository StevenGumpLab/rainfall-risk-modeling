"""读取 08 全省县日表及 03/03d 静态数据，以 183 县重算参照，以全部县日标准化；
沿用冻结 18/19 拟合 C2、M，严格收敛才写 posterior_final_*.nc。核对读回的后验
和标准化参数，报告全参数摘要、冻结参数对照和已见地区后验预测检查。
"""
import runpy
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import xarray as xr

S = Path(__file__).resolve().parent
loco = runpy.run_path(str(S/"21_loco.py"))
bayes = loco["bayes"]
OUT = loco["OUT"]
full = runpy.run_path(str(loco["FROZEN"]/"19_bayes_fit_full.py"))
table = loco["table"]


def dataset():
    d,static=loco["data"]()
    ref=loco["indices"](static,d.adcode.unique())
    for col in ref:
        d[col]=d.adcode.map(ref[col])
    assert len(d)==24156 and d.flood.sum()==136 and ref.shape==(183,2)
    return d


def main():
    start=monotonic()
    d=dataset()
    cities,ci=np.unique(d.city_code,return_inverse=True)
    counties,co=np.unique(d.adcode,return_inverse=True)
    hist=[]
    lines=["# 全省最终拟合","","183 县、21 市州、24,156 县日、136 个被报道的出险县日。种子 42。两套模型均按全省参照与全省均值/标准差拟合。冻结和最终模型的标准化单位与易发性参照分别来自各自拟合集。以下为拟合检查，独立评估见阶段 3。"]
    for kind in ["C2","M"]:
        graph,design,sc=bayes["build"](d,kind)
        fit,diag=bayes["sample"](graph,42,1000,hist,scheme="final183",model=kind)
        assert hist[-1]["converged_strict"],hist[-1]
        fit.attrs.update(scaler_columns=",".join(sc.feature_names_in_),scaler_mean=sc.mean_,scaler_scale=sc.scale_,
                         susceptibility_reference="183 Sichuan counties; mean empirical percentile; equal component weights")
        path=OUT/f"posterior_final_{kind}.nc"
        fit.to_netcdf(path,engine="h5netcdf")
        with xr.open_datatree(path,engine="h5netcdf") as loaded:
            xr.testing.assert_identical(fit.posterior.dataset,loaded.posterior.dataset)
            for key in fit.attrs:
                np.testing.assert_array_equal(fit.attrs[key],loaded.attrs[key])
        summ=full["summary"](fit,diag)
        with xr.open_datatree(loco["FROZEN"]/f"posterior_{kind}.nc",engine="h5netcdf") as old:
            olddiag,_=bayes["diagnostics"](old)
            oldsum=full["summary"](old,olddiag)
        comp=summ[summ.parameter.isin(["alpha","beta","sigma_city","sigma_county"])].merge(
            oldsum,on=["parameter","unit"],suffixes=("_183","_140"),validate="one_to_one")
        lines+=["",f"## {kind} 参数对照","","系数、尺度参数为后验均值及等尾 90% 区间；β 的 OR 在逐抽样取指数后汇总。",
                "",*table(comp[["parameter","unit",*[f"{v}_{n}" for n in [140,183] for v in ["mean","p05","p95","OR_mean","OR_p05","OR_p95"]]]]),
                "",f"### {kind} 全部参数及收敛指标","",*table(summ)]
        arr=bayes["posterior_arrays"](fit)
        counts,_=full["predictive_counts"](design(d),ci,co,arr["alpha"],arr["beta"],arr["u_city"],arr["u_county"],np.random.default_rng(43))
        q=np.quantile(counts,[.05,.50,.95],axis=0)
        obs=d.groupby("city_code").flood.sum().loc[cities].to_numpy()
        inside=(q[0]<=obs)&(obs<=q[2])
        lines+=["",f"### {kind} 市州后验预测检查","",f"{inside.sum()}/21 个观测数在 90% 预测区间内。","",
                *table(pd.DataFrame(dict(city_code=cities,observed=obs,p05=q[0],median=q[1],p95=q[2],inside=inside)))]
    lines+=["","## 采样诊断","",*table(pd.DataFrame(hist)),"",f"写盘读回逐值一致。耗时 {monotonic()-start:.1f} 秒。"]
    (OUT/"final_fit.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
