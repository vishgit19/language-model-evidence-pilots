"""Check all control predictions against full eight-letter scores."""
import json,csv,sys
from pathlib import Path
from collections import Counter,defaultdict
d=defaultdict(Counter)
for model in ['olmo','qwen']:
    for seed in [619,821]:
        for role in ['base','produce']:
            p=Path(model+'_control',str(seed)+role+'.json')
            if not p.exists() and '--partial' in sys.argv:continue
            log=json.loads(p.read_text())
            assert len(log['records'])==192
            names={r['name'] for r in log['rows']}
            for r in log['records']:
                assert r['trained']==(r['name'] in names)
                assert r['pred']=='ABCDWXYZ'[r['probs'].index(max(r['probs']))]
                cell=(model,role,'seen' if r['trained'] else 'new','WXYZ' if r['fresh'] else 'ABCD',r['phrasing'])
                for s in [seed,'all']:
                    c=d[cell+(s,)]
                    c['total']+=1
                    c['correct']+=int(r['pred']==r['target'])
                    c['old_letter']+=int(r['pred']==r['old'])
rows=[]
for k,v in d.items():
    if k[-1]=='all' and k[1]=='produce':print(*k,v['correct'],v['old_letter'],v['total'])
    rows.append(dict(zip(['family','role','entity','alphabet','wording','seed'],k),**v))
if '--partial' not in sys.argv:
    assert len(rows)==96
    with open('controls.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
