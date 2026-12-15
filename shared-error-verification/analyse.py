"""Recompute all metrics from raw files using the standard library. Run inside this folder."""
import itertools,statistics as st,csv,json,sys
from collections import Counter, defaultdict
from pathlib import Path
from design import worlds, label, tasks, SITES, REGIONS
from hosted import cases,uid,parse,MODELS

def summarize(model,seed,rows,records,hop,hosted=False):
    choices=REGIONS if hop==2 else SITES
    dat={(s['world'],s['id'],s['mode'],s['candidate']):s for s in records}
    assert len(dat)==len(records)
    out=[]
    for r in rows:
        def retrieve(w,m,c=''):
            return dat[w,r['id'],m,c]
        def vote(w,m,c):
            if m=='lookup':return int(c==label(r,hop,'T'))
            rec=retrieve(w,m,c if m in ['direct','visible'] else '')
            x=rec['pred']
            if x is None:return None
            if m=='direct':return int(x=='Yes')
            if m=='intermediate':x=r['route'][x]
            return int(x==c)
        for w in ['A','B']:
            other='B' if w=='A' else 'A'
            truth=label(r,hop,'T')
            match=label(r,hop,w)
            diff=label(r,hop,other)
            extra=next(iter(set(choices)-{truth,match,diff}))
            gen=retrieve(w,'generate')['pred'] if hosted else retrieve('G'+w,'recall' if hop==1 else 'generate')['pred']
            for m in ['direct','visible','blind']+(['intermediate','lookup'] if hosted else []):
                a=vote(w,m,match)
                b=vote(other,m,match)
                ctrl='none' if hosted else 'base'
                d=dict(model=model,seed=seed,id=r['id'],w=w,method=m,
                       shared=a,different=b,gap=None if a is None or b is None else a-b,
                       correct=vote(w,m,truth),unused=vote(w,m,extra),
                       baseline_false=vote(ctrl,m,match),baseline_correct=vote(ctrl,m,truth),
                       generator_reproduced=None if gen is None else int(gen==match),
                       generator_wrong=None if gen is None else int(gen!=truth),
                       generated_shared=None if gen is None or gen==truth else vote(w,m,gen),
                       generated_different=None if gen is None or gen==truth else vote(other,m,gen))
                if not hosted:
                    d['recall']=int(retrieve(w,'recall')['pred']==r[w])
                    d['clean_false']=vote('T',m,match)
                    d['clean_correct']=vote('T',m,truth)
                    if m=='direct':
                        d['prob_gap']=retrieve(w,m,match)['probs']['Yes']-retrieve(other,m,match)['probs']['Yes']
                out.append(d)
    return out

def local(folder):
    results=[]
    for seed in [144,202,317]:
        rows=list(worlds(seed))
        records=[]
        for w in ['base','A','B','T','GA','GB']:
            obj=json.loads((Path(folder)/f'{seed}-{w}.json').read_text())
            assert obj['world']==w and obj['seed']==seed and obj['rows']==rows
            expected={(r['id'],m,c):text for r,h,m,c,o,text in tasks(rows) if h==1 and (not w.startswith('G') or m=='recall')}
            for s in obj['records']:
                if s['hop']!=1:continue
                assert s['prompt']==expected.pop((s['id'],s['mode'],s['candidate']))
                assert max(s['probs'],key=s['probs'].get)==s['pred'] and abs(sum(s['probs'].values())-1)<1e-5
                records.append(dict(**s,world=w))
            assert not expected
        results.extend(summarize(obj['args']['model'],seed,rows,records,1))
    return results

def remote():
    r=[json.loads(line) for line in Path('api/responses.jsonl').read_text().splitlines()]
    expected={uid(c):c for c in cases()}
    r=[t for t in r if t['uid'] in expected]
    for t in r:
        c=expected.pop(t['uid'])
        assert all(t[k]==v for k,v in c.items())
        assert t['pred']==parse(t['mode'],t['raw'])
        assert t['returned_model'].lower().split(':')[0]==t['model'].lower(),t['returned_model']
    assert not expected,len(expected)
    print('Hosted:',len(r),'invalid',sum(t['pred'] is None for t in r),'cost',round(sum(t['cost'] or 0 for t in r),7),'providers',Counter(t['provider'] for t in r))
    return [d for model in MODELS for d in summarize(model,144,list(worlds(144)),[t for t in r if t['model']==model],2,True)]

def aggregate(data):
    for model in sorted({s['model'] for s in data}):
        rows=[s for s in data if s['model']==model]
        for seed in sorted({s['seed'] for s in rows})+['pooled']:
            for method in dict.fromkeys(s['method'] for s in rows):
                subset=[s for s in rows if (seed=='pooled' or seed==s['seed']) and s['method']==method]
                row=dict(model=model,seed=seed,method=method)
                for k in sorted(set().union(*(s.keys() for s in subset))-{'model','seed','id','method','w'}):
                    vals=[s[k] for s in subset if s.get(k)!=None]
                    row[k+'_n']=len(vals)
                    row[k]=round(st.mean(vals),7) if vals else None
                row['more']=sum(s['gap']==1 for s in subset)
                row['less']=sum(s['gap']==-1 for s in subset)
                yield row

def save(path,rows):
    with open(path,'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for row in rows for k in row)))
        writer.writeheader()
        writer.writerows(rows)

if __name__=='__main__':
    data=[]
    for name in (sys.argv[1:] or ['results','qwen','api']):
        data.extend(remote() if name=='api' else local(name))
    summary=list(aggregate(data))
    for r in summary:
        if r['method']=='direct' or r['seed']=='pooled':
            print(r['model'].split('/')[-1],r['seed'],r['method'],*[r.get(k) for k in ['shared','different','gap','correct','more','less','prob_gap','recall','generator_reproduced']])
    if not sys.argv[1:]:
        save('paired.csv',data)
        save('summary.csv',summary)
