"""Audit all raw calls and compute within-item comparisons (Python standard library)."""
import csv,json,sys
from collections import defaultdict, Counter
from pathlib import Path
from hosted import cases,parse,uid
from probe import trials
from design import worlds
partial='--partial' in sys.argv
groups=defaultdict(dict)
rows=list(worlds(619))
acq=[]
def add(model,role,r):
    group=groups[model,role,r['order'],r['hop'],r['id']]
    assert r['mode'] not in group
    group[r['mode']]=r
for model in ['olmo','qwen']:
    for folder,role in [(model,'base'),(model,'produce'),(model,'judge'),(model+'180','judge')]:
        path=Path(folder,role+'.json')
        if not path.exists() and partial:continue
        d=json.loads(path.read_text())
        assert d['rows']==rows and d['role']==role
        name=role+str(d['args']['steps']) if role=='judge' else role
        expected={(t['id'],t['hop'],t['mode']):t for t in trials(rows)}
        recall=Counter()
        for r in d['records']:
            assert r['pred']==r['opts'][r['probs'].index(max(r['probs']))]
            if not r['hop']:
                recall[r['mode']]+=r['pred']==r['gold']
                continue
            c=expected.pop((r['id'],r['hop'],r['mode']))
            assert all(r[k]==v for k,v in c.items())
            add(model,name,r)
        assert not expected
        acq.append(dict(model=model,role=name,**recall))
calls=list(map(json.loads,Path('api/responses.jsonl').read_text().splitlines()))
expected={uid(c):c for c in cases()}
for r in calls:
    c=expected.pop(r['uid'])
    assert all(r[k]==v for k,v in c.items()) and r['returned_model']==r['model']
    assert parse(r['opts'],r['raw'])==r['pred']
    add(r['model'],'archive',r)
if not partial:assert len(calls)==1152 and not expected
print('API',len(calls),'invalid',sum(r['pred']==None for r in calls),'cost',round(sum(r['cost'] for r in calls),8))
counts=defaultdict(Counter)
pair_rows=[]
for (model,role,order,hop,i),g in groups.items():
    if len(g)!=6:
        assert partial
        continue
    score=counts[model,role,order,hop]
    score['n']+=1
    if any(t['pred']==None for t in g.values()):continue
    def ok(mode):
        return g[mode]['pred']==g[mode]['gold']
    p=ok('produce')
    old=g['produce']['pred']==g['produce']['wrong']
    a=ok('select')
    j=ok('judge_true') and ok('judge_false')
    k=ok('code_true') and ok('code_false')
    metrics=dict(valid=1,produce=p,stale=old,select=a,judge_both=j,
                 accept_true=ok('judge_true'),reject_stale=ok('judge_false'),code_both=k,
                 judge_pass_stale=j and old,judge_pass_produce_wrong=j and not p,
                 produce_pass_judge_fail=p and not j,code_pass_select_fail=k and not a,
                 select_pass_code_fail=a and not k,produce_wrong_select_right=not p and a)
    score.update(metrics)
    pair_rows.append(dict(model=model,role=role,order=order,hop=hop,id=i,**metrics))
def save(name,data):
    if partial:return
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(data[0]))
        w.writeheader();w.writerows(data)
results=[]
print('model role order hops | valid produce select judge_both code_both judge_pass_stale code_pass_select_fail select_pass_code_fail')
for (m,role,o,h),s in sorted(counts.items()):
    print(m,role,o,h,'|',*[s[x] for x in 'valid produce select judge_both code_both judge_pass_stale code_pass_select_fail select_pass_code_fail'.split()])
    results.append(dict(model=m,role=role,order=o,hop=h,**s))
if not partial:assert len(results)==24 and sum(s['n'] for s in results)==576
save('results',results)
save('paired',pair_rows)
save('acquisition',acq)
