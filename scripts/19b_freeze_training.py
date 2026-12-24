"""在新复现实验中，完成 19 后、运行 20 前保存训练快照。

输入为 07–09 与 15–19 的代码、训练表、分折与选窗、风险指数、建模表和两份训练后验。
核对训练县、市州和观测顺序，防止误用全省后验。含测试行的建模表仅做文件校验。
输出 outputs/model/frozen_before_test/，按 20、21、22、36 的路径约定保留依赖。
使用实际 UTC 时间，拒绝覆盖已有快照或在已评估目录重新冻结。
"""
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import runpy
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import xarray as xr

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
DATA = ROOT / "data/processed"
OUT = ROOT / "outputs/model"
FROZEN = OUT / "frozen_before_test"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    if not __debug__:
        raise RuntimeError("必须启用 Python 断言")
    if FROZEN.exists() or any((OUT / name).exists() for name in
                              ["TEST_RUN.json", "test_predictions.csv", "test_metrics.csv"]):
        raise FileExistsError("已有快照或测试结果，请保留原件并在新的实验目录运行")
    sources = [next(SCRIPTS.glob(f"{n:02d}_*.py")) for n in (7, 8, 9, 15, 16, 17, 18, 19)]
    sources.extend([DATA / "cv_folds.csv", DATA / "selected_window.json"])
    bayes = runpy.run_path(str(SCRIPTS / "18_bayes_cv.py"))
    train = bayes["load_data"]()
    assert len(list(bayes["cv"]["fixed_folds"](train))) == 20
    for model, terms in [("M", 6), ("C2", 2)]:
        path = OUT / f"posterior_{model}.nc"
        with xr.open_datatree(path, engine="h5netcdf") as fit:
            post = fit.posterior
            assert post.sizes["term"] == terms and post.sizes["chain"] == 4
            assert post.sizes["draw"] == 1000 and post.sizes["county"] == 140
            assert set(post.county.values) == set(train.adcode)
            assert set(post.city.values) == set(train.city_code)
            np.testing.assert_array_equal(fit.observed_data.event.values, train.flood.to_numpy())
        sources.append(path)
    with TemporaryDirectory(dir=OUT) as temp:
        stage = Path(temp) / "snapshot"
        stage.mkdir()
        lines = []
        for src in sources:
            dst = stage / src.name
            shutil.copyfile(src, dst)
            assert dst.stat().st_size and digest(dst) == digest(src)
            lines.append(f"{digest(dst)}  {dst.name}")
        for name in ["model_table.csv", "train_analysis.csv", "risk_index_county.csv"]:
            path = DATA / name
            assert path.stat().st_size
            lines.append(f"{digest(path)}  {path.relative_to(ROOT).as_posix()}")
        assert len(lines) == len(set(lines)) == 15
        lines.append("frozen_at_utc=" + datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"))
        (stage / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        stage.rename(FROZEN)
    print(FROZEN)


if __name__ == "__main__":
    main()
