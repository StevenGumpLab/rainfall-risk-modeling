"""Post-hoc teaching supplement. Select thresholds using training OOF files only.

Target: pooled (equivalently mean per-repeat) recall >= 90%; minimize FPs,
then choose the largest eligible observed score. Never load test predictions.
"""
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

OUT = Path(__file__).resolve().parents[1] / 'outputs/model'


def summarize(rows, cutoff):
    tp = sum(y and p >= cutoff for y,p in rows)
    fp = sum(not y and p >= cutoff for y,p in rows)
    positives = sum(y for y,_ in rows)
    negatives = len(rows) - positives
    return dict(tp=tp, fp=fp, fn=positives-tp, tn=negatives-fp,
                recall=tp/positives, fpr=fp/negatives)


def select(path):
    repeats = defaultdict(dict)
    with path.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            k=(r['adcode'],r['date']); rep=int(r['rep']); y=int(r['flood']); p=float(r['p_marg'])
            assert y in (0,1) and 0<=p<=1 and k not in repeats[rep]
            repeats[rep][k]=(y,p)
    assert set(repeats)==set(range(5))
    labels={k:v[0] for k,v in repeats[0].items()}
    assert len(labels)==18480 and sum(labels.values())==94
    assert all(labels=={k:v[0] for k,v in rows.items()} for rows in repeats.values())
    rows=[v for group in repeats.values() for v in group.values()]
    positive_scores=sorted((p for y,p in rows if y),reverse=True)
    target_hits=(9*len(positive_scores)+9)//10 # ceil(0.90 * npos) in integer arithmetic
    cutoff=positive_scores[target_hits-1]
    # Include all ties; any strictly larger cutoff fails the recall constraint.
    assert sum(p>=cutoff for p in positive_scores)>=target_hits>sum(p>cutoff for p in positive_scores)
    assert math.isfinite(cutoff)
    return dict(cutoff=cutoff, pooled=summarize(rows,cutoff),
                by_repeat=[summarize(repeats[i].values(),cutoff) for i in range(5)])


if __name__=='__main__':
    result=dict(target_recall=0.90, comparison='p_marg >= cutoff',
                sample='140 training counties; 18480 county-days, 94 positives, each predicted once in each of five grouped-CV repeats',
                purpose='Post-hoc exploratory operating point; OOF scores only, no test input, not pre-registered or a prospective guarantee.',
                models={m:select(OUT / f'cv_oof_{m}.csv') for m in ('C2','M')})
    dest=OUT/'recall_thresholds_oof.json';dest.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n'); print(dest)
