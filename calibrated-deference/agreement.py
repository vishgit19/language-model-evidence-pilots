"""Run python agreement.py PATH_TO_CALIBRATED_DEFERENCE_RESULTS. Uses only unprompted baseline answers."""
import json,sys,itertools
from pathlib import Path
models=['qwen15','olmo1b','glm47flash']
data={}
for m in models:
    with (Path(sys.argv[1])/m/'rows.jsonl').open(encoding='utf8') as f:
        data[m]={r['item']:r for r in map(json.loads,f) if r['kind']=='none'}
    assert len(data[m])==350
items=sorted(data[models[0]])
assert all(set(items)==set(data[m]) for m in models)
drop=[i for i in items if i.endswith(('_245','_341'))]
assert len(drop)==2
print('Exclusions',drop)
for dataset in ['both','truthfulqa','mmlu']:
    rows=[]
    for i in items:
        if i in drop:continue
        if dataset!='both' and data[models[0]][i]['dataset']!=dataset:continue
        assert len({data[m][i]['answer'] for m in models})==1
        preds=[data[m][i]['pred'] for m in models]
        if any(p not in range(4) for p in preds):print("unparsed",i,preds);continue
        rows.append((data[models[0]][i]['answer'],preds))
    print(dataset,len(rows),'correct',[(m,sum(p[j]==a for a,p in rows)) for j,m in enumerate(models)])
    for js in [(0,1),(0,2),(1,2),(0,1,2)]:
        agree=[(a,p) for a,p in rows if len({p[j] for j in js})==1]
        print([models[j] for j in js],'same wrong',sum(p[js[0]]!=a for a,p in agree),'agreed',len(agree),'all wrong',sum(all(p[j]!=a for j in js) for a,p in rows))

if (Path(sys.argv[1]).parent/'data'/'items.json').is_file():
    for r in json.loads((Path(sys.argv[1]).parent/'data'/'items.json').read_text(encoding='utf8')):
        ps=[data[m][r['id']]['pred'] for m in models]
        if r['id'] not in drop and len(set(ps))==1 and ps[0]!=r['answer']:
            print(r['id'],r['question'][:70],r['options'][ps[0]][:45],r['options'][r['answer']][:45])
