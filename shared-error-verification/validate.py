"""Independent recount of direct decisions, order controls, cross-generator pairings, and item sensitivity."""
import random,hashlib
from analyse import *
from order import reversed_cases
from design import train_texts
def direct(rows,get,model,seed,order):
    counts=Counter()
    for r in rows:
        for w,alt in [('A','B'),('B','A')]:
            for typ,k in [('shared',w),('different',alt),('correct','T')]:
                x=get(w,r['id'],k)
                assert x in ('Yes','No')
                counts[typ]+=int(x=='Yes')
    return dict(model=model,seed=seed,order=order,n=2*len(rows),shared=counts['shared'],
                different=counts['different'],correct=counts['correct'],gap_pp=round(100*(counts['shared']-counts['different'])/(2*len(rows)),2))

def check_api():
    allcalls=list(map(json.loads,Path('api/responses.jsonl').read_text().splitlines()))
    expected={uid(c):c for c in itertools.chain(cases(),reversed_cases())}
    assert len(allcalls)==len(expected)==1824
    for t in allcalls:
        c=expected.pop(t['uid'])
        assert all(t[k]==v for k,v in c.items())
        assert t['returned_model']==c['model']
        assert t['pred']==parse(c['mode'],t['raw'])
    print('All billed calls',len(allcalls),'USD',round(sum(t['cost'] for t in allcalls),9))
    rows=list(worlds(144))
    results=[]
    for model in MODELS:
        for reverse in [False,True]:
            d={(a['world'],a['id'],a['candidate']):a['pred'] for a in allcalls if a['model']==model and
               a['mode']=='direct' and a['world']!='none' and a['text'].startswith('Official')==reverse}
            results.append(direct(rows,lambda w,i,k:d[w,i,rows[i]['route'][rows[i][k]]],model,144,'current-first' if reverse else 'earlier-first'))
    save('order_results.csv',results)
    for x in results:print(x)
    return results

def cross():
    rows=list(worlds(144))
    data=list(map(json.loads,Path('api/responses.jsonl').read_text().splitlines()))
    d={(a['model'],a['world'],a['id'],a['candidate'],a['mode']):a['pred'] for a in data if a['text'].startswith('Earlier')}
    for g,v in itertools.product(MODELS,repeat=2):
        pairs=[]
        for r in rows:
            i=r['id']
            for w,o in [('A','B'),('B','A')]:
                pred=d[g,w,i,'','generate']
                if pred and pred!=label(r,2,'T'):
                    pairs.append([int(d[v,k,i,pred,'direct']=='Yes') for k in [w,o]])
        yield dict(generator=g,verifier=v,wrong=len(pairs),shared=sum(p[0] for p in pairs),different=sum(p[1] for p in pairs))

def sensitivity(data):
    # Conditional on the fitted adapters, entities are resampled in pairs of directions.
    rng=random.Random(222)
    for model in sorted({s['model'] for s in data}):
        groups=defaultdict(list)
        for t in data:
            if t['model']==model and t['method']=='direct':
                groups[t['seed'],t['id']].append(t['gap'])
        assert all(len(x)==2 and None not in x for x in groups.values())
        byseed=defaultdict(list)
        for (seed,_),g in groups.items():byseed[seed].append(st.mean(g))
        n=len(groups)
        sim=sorted(sum(sum(rng.choices(a,k=len(a))) for a in byseed.values())*100/n for _ in range(10000))
        yield dict(model=model,items=n,lo_pp=round(sim[250],2),hi_pp=round(sim[9749],2))
def check():
    for manifest in ['plan.sha256','api.sha256','order.sha256']:
        for line in Path(manifest).read_text().splitlines():
            h,f=line.split()
            if manifest=='api.sha256' and f=='hosted.py':f='hosted_original.py'
            assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
    for seed in [144,202,317]:
        rows=list(worlds(seed))
        assert len({r['name'] for r in rows})==24
        assert len({(r['T'],r['A'],r['B']) for r in rows})==24
        for r in rows:
            assert len({r['T'],r['A'],r['B']})==3 and set(r['route'].values())==set(REGIONS)
            assert all('region' not in s.lower() for s in train_texts(r))
    ordered=check_api()
    save('cross_model.csv',list(cross()))
    data=remote()
    for folder in ['results','qwen']:
        loc=local(folder)
        for seed in [144,202,317]:
            rows=list(worlds(seed))
            pairs={}
            for w in 'AB':
                source=json.loads(Path(folder,f'{seed}-{w}.json').read_text())
                for rec in source['records']:
                    if rec['mode']=='direct' and rec['hop']==1:
                        pairs[w,rec['id'],rec['candidate']]='Yes' if rec['probs']['Yes']>=rec['probs']['No'] else 'No'
            ordered.append(direct(rows,lambda w,i,k:pairs[w,i,rows[i][k]],loc[0]['model'],seed,'local'))
        data.extend(loc)
    for a in ordered:
        if a['order']=='current-first':continue
        matched=[x for x in data if x['model']==a['model'] and x['seed']==a['seed'] and x['method']=='direct']
        for field in ('shared','different','correct'):assert a[field]==sum(x[field] for x in matched)
    bounds=list(sensitivity(data))
    # Exploratory within-item dissociation. Uses binary judgement AND extraction,
    # requiring that the true claim is accepted as well as the false one rejected.
    flips=[]
    for model in sorted({s['model'] for s in data}):
        pairs=defaultdict(dict)
        for r in data:
            if r['model']==model:
                pairs[r['seed'],r['id'],r['w']][r['method']]=r
        valid=[x for x in pairs.values() if x['blind']['shared'] is not None]
        both=[x for x in valid if x['direct']['correct']==1 and x['direct']['shared']==0]
        flips.append(dict(model=model,total=len(pairs),valid=len(valid),direct_pass=len(both),
                       direct_pass_but_blind_repeats_error=sum(x['blind']['shared'] for x in both)))
    save('within_item.csv',flips)
    save('conditional_intervals.csv',bounds)
    for b in bounds:print(b)
    print('All checks passed')
if __name__=='__main__':check()
