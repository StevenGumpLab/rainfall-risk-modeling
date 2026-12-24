"""把脚本 36 的 outputs/model/train_county_thresholds.csv 发布为单文件离线查询页。

输出 outputs/四川183县临界雨量.html。按原顺序保留 183 个县；只作展示，不拟合。
逐县选择源表规定的分县值或共用值，以免误把共用参考解释为县级估计。
展示精度为两位小数，保留后验下界符号；留出县不展示本县观测字段。
静态生成所有县条目，使浏览器关闭脚本时仍能阅读，筛选仅在本地进行。
"""
import csv
from html import escape
from math import isfinite
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "outputs/model/train_county_thresholds.csv"
OUTPUT = ROOT / "outputs/四川183县临界雨量.html"
TRAIN = "训练县条件估计"
SHARED = "未见县共用边际参考"


def rain(value):
    number = float(value)
    assert isfinite(number)
    return f"{number:.2f}"


def county(row):
    train = row["scope"] == TRAIN
    prefix = "" if train else "shared_"
    low, middle, high = [row[prefix + key] for key in ("p05", "median", "p95")]
    assert float(low) <= float(middle) <= float(high)
    assert float(row["target_p"]) == .02 and float(row["ant_mm"]) >= 0
    city, name, code = (escape(row[key]) for key in ("city_name", "name", "adcode"))
    assert city and name and code.isdigit() and len(code) == 6
    label = "分县估计" if train else "共用参考"
    metrics = [("前 7 天累计雨量" if train else "共同设定的前 7 天雨量", rain(row["ant_mm"]) + " mm")]
    if train:
        count = float(row["records"])
        assert count.is_integer() and 0 <= count <= 132 and float(row["peak"]) >= 0
        assert all(not row["shared_" + key] for key in ("p05", "median", "p95"))
        metrics.extend([("训练期有出险记录的县日", f"{int(count)} / 132 天"),
                        ("本县训练期观测峰值", rain(row["peak"]) + " mm")])
    else:
        assert all(not row[key] for key in ("records", "peak", "median", "p05", "p95"))
        metrics.append(("适用范围", "43 个留出县共用"))
    stats = "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in metrics)
    note = escape(row["note"]).replace("；", " · ")
    return f"""<details data-city="{city}" data-scope="{label}" data-search="{city} {name} {code}">
<summary><span class="place"><strong>{name}</strong><small>{city} · {code}</small></span>
<span class="metric"><small>3 小时{label}</small><b>{rain(middle)}</b> mm</span>
<span class="interval"><small>90% 可信区间</small>{rain(low)} 至 {rain(high)} mm</span>
<span class="chevron" aria-hidden="true"></span></summary>
<div class="detail"><dl>{stats}</dl>{f'<p>{note}</p>' if note else ''}</div></details>"""


PAGE = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>四川县级临界雨量查询</title>
<style>
*{box-sizing:border-box}html{color-scheme:light}body{margin:0;background:#f5f6f1;color:#172e2b;font:16px/1.55 "PingFang SC","Microsoft YaHei",sans-serif}
main,header>div{max-width:1060px;margin:auto;padding:0 30px}header{background:#163e39;color:#fff}
header>div{padding-top:36px;padding-bottom:30px}h1{font-size:clamp(30px,5vw,48px);line-height:1.22;margin:0 0 14px}
header p{max-width:780px;color:#e0eee8;margin:0}main{padding-bottom:48px}
.filters{margin:24px 0 12px;display:grid;grid-template-columns:2fr 1fr 1fr;gap:14px}
label,.metric small,.interval small{font-weight:600}input,select{display:block;width:100%;min-width:0;margin-top:5px;padding:10px;border:1px solid #9aafa6;border-radius:6px;background:white;color:#162e28;font:inherit}
.meta{display:flex;align-items:center;justify-content:space-between;gap:10px;padding:8px 0 12px}
.meta p{margin:0}button{font:inherit;color:#17564b;background:white;border:1px solid #9aafa6;border-radius:6px;padding:5px 12px;cursor:pointer}
details{background:white;border:1px solid #cdd8d1;border-radius:8px;margin:0 0 8px}details[open]{border-color:#769c8c}
summary{cursor:pointer;display:grid;align-items:center;grid-template-columns:minmax(190px,1.2fr) minmax(190px,1fr) minmax(220px,1fr) 12px;gap:16px;padding:14px 20px;list-style:none}
summary::-webkit-details-marker{display:none}small{display:block;color:#455f57;font-size:14px}strong{font-size:21px}
.metric b{font-size:24px;line-height:1.3;color:#165a4e}.interval,.metric,dd{font-variant-numeric:tabular-nums}
.chevron{width:9px;height:9px;border-right:2px solid #45665b;border-bottom:2px solid #45665b;transform:rotate(45deg)}
details[open] .chevron{transform:rotate(225deg)}.detail{background:#f0f5f1;padding:15px 20px;border-radius:0 0 8px 8px}
dl{display:flex;gap:32px;flex-wrap:wrap;margin:0}dt{color:#455f57;font-size:14px}dd{margin:2px 0 0;font-weight:600}
.detail p{margin:10px 0 0;color:#524629}footer{margin-top:24px;color:#455f57;font-size:15px}footer p{margin:6px 0}
[hidden]{display:none!important}:focus-visible{outline:3px solid #207561;outline-offset:2px}
@media(max-width:760px){main,header>div{padding-left:16px;padding-right:16px}header>div{padding-top:24px;padding-bottom:22px}
.filters{grid-template-columns:1fr 1fr;gap:8px;margin-top:16px}.filters label:first-child{grid-column:1/-1}
summary{grid-template-columns:1fr 1fr 10px;gap:8px;padding:14px}.place{grid-column:1/3}.chevron{grid-column:3;grid-row:1}
.metric{grid-column:1}.interval{grid-column:2/4}.detail{padding:14px}dl{gap:12px 24px}}
</style></head><body><header><div><h1>四川县级临界雨量查询</h1>
<p>在设定的前期雨量下，当天最大连续 3 小时县域平均累计雨量达到多少，模型估计的当天出险记录概率会达到 2%？</p>
</div></header><main>
<p>140 个训练县有分县估计，另外 43 个留出县使用同一个参考值。点击县名可查看前期雨量和估计说明。</p>
<div class="filters" id="filters" hidden><label>查找区县<input type="search" id="query" placeholder="输入县名、市州或六位县码"></label>
<label>市州<select id="cities"><option value="">全部市州</option>__CITIES__</select></label>
<label>估计口径<select id="scope"><option value="">全部口径</option><option>分县估计</option><option>共用参考</option></select></label></div>
<div class="meta"><p id="status" role="status">共 183 个县（市、区）</p><button id="reset" hidden>清除筛选</button></div>
<div id="list">__ROWS__</div>
<footer><p>雨量单位为毫米。90% 可信区间取模型后验的第 5 和第 95 百分位。留出县的区间仅描述共用参考值。</p>
<p>“明显超观测范围”表示估计值超过本县训练期观测峰值的两倍。本页用于课程研究，启动转移的时间和人数需另行判断。</p></footer>
</main><script>
const query=document.querySelector('#query'), cities=document.querySelector('#cities'), scope=document.querySelector('#scope');
const entries=[...document.querySelectorAll('#list details')], reset=document.querySelector('#reset');
function filter(){
  const term=query.value.trim();
  let count=0;
  for(const entry of entries){
    const d=entry.dataset;
    entry.hidden=!(d.search.includes(term)&&(!cities.value||cities.value===d.city)&&(!scope.value||scope.value===d.scope));
    if(!entry.hidden)count++;
  }
  document.querySelector('#status').textContent=count?'显示 '+count+' / '+entries.length+' 个县（市、区）':'没有匹配的区县，请更换关键词或清除筛选。';
  reset.hidden=!(term||cities.value||scope.value);
}
query.addEventListener('input',filter);cities.addEventListener('change',filter);scope.addEventListener('change',filter);
reset.addEventListener('click',()=>{query.value=cities.value=scope.value='';filter();query.focus()});
document.querySelector('#filters').hidden=false;filter();
</script></body></html>"""


def main():
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == len({r["adcode"] for r in rows}) == 183
    assert sum(r["scope"] == TRAIN for r in rows) == 140
    shared = [r for r in rows if r["scope"] == SHARED]
    assert len(shared) == 43
    for key in ("shared_median", "shared_p05", "shared_p95", "ant_mm"):
        assert len({r[key] for r in shared}) == 1
    cities = dict.fromkeys(r["city_name"] for r in rows)
    assert len(cities) == 21
    options = "".join(f"<option>{escape(city)}</option>" for city in cities)
    OUTPUT.write_text(PAGE.replace("__CITIES__", options).replace("__ROWS__", "\n".join(map(county, rows))), encoding="utf-8")


if __name__ == "__main__":
    main()
