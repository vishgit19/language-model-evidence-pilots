"""Individual task coverage and matched pairs that don't require all six outputs."""
from pathlib import Path
from collections import defaultdict, Counter
import csv,json
groups=defaultdict(dict)
for line in Path('api/responses.jsonl').read_text().splitlines():
    d=json.loads(line)
    groups[d['model'],d['order'],d['hop'],d['id']][d['mode']]=d
assert len(groups)==192
stats=defaultdict(Counter)
for (model,order,hop,i),g in groups.items():
    assert len(g)==6
    s=stats[model,order,hop]
    for m,t in g.items():
        s[m+'_valid']+=int(t['pred']!=None)
        s[m+'_right']+=int(t['pred']==t['gold'])
    s['repeated_old']+=int(g['produce']['pred']==g['produce']['wrong'])
    if all(g[m]['pred'] for m in ['produce','judge_true','judge_false']):
        s['pair_valid']+=1
        passed=all(g[m]['pred']==g[m]['gold'] for m in ['judge_true','judge_false'])
        s['pair_judge_correct']+=int(passed)
        s['pair_judge_only']+=int(passed and g['produce']['pred']!=g['produce']['gold'])
        s['pair_produce_only']+=int(not passed and g['produce']['pred']==g['produce']['gold'])
rows=[dict(model=m,order=o,hop=h,**s) for (m,o,h),s in sorted(stats.items())]
with open('individual.csv','w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(rows[0]))
    w.writeheader();w.writerows(rows)
for r in rows:
    print(*[r[k] for k in ['model','order','hop','produce_right','repeated_old','pair_valid','pair_judge_only','pair_produce_only']])
