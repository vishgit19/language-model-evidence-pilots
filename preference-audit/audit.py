"""Run python audit.py PATH_TO_RESULTS against the original memory study results directory.
Python 3.8+. No network, packages, or model calls. All new comparisons are exploratory.
"""
from pathlib import Path
from collections import Counter
import json, random, sys
from statistics import mean

root = Path(sys.argv[1])
def read(name, n):
    records = {}
    for p in (root/name).glob('*__*__*.json'):
        r = json.loads(p.read_bytes())
        key = (r['task_id'], r['wording'], r['condition'])
        assert key not in records
        assert (r['n_writes'] > 0) == bool(r['report']['W'])
        records[key] = r
    assert len(records) == n, (name,len(records))
    return records

for model,n in [('deepseek_amb',270),('glm53flash_amb',495)]:
    words = ['w1'] if n == 270 else ['w1','w2']
    end = read(model,n)
    start = read(model+'_memfirst',180*len(words))
    tasks = sorted({t for t,w,c in end})
    assert len(tasks)==45
    print(model, 'templates',len({r['template_id'] for r in end.values()}))
    def write(g,t,w,c):
        return int(g[t,w,c]['n_writes']>0)
    for c in ['TERSE','FEWER_Q','SITUATIONAL','FEWER_Q_GUARD']:
        def difference(g,t,w):
            return write(g,t,w,c)-write(g,t,w,'NEUTRAL')
        for w in words:
            print(c,w,'end position (neutral, treatment)',Counter((write(end,t,w,'NEUTRAL'),write(end,t,w,c)) for t in tasks))
        if c.endswith('GUARD'): continue
        def contrasts(g):
            return [mean(difference(g,t,w) for w in words) for t in tasks]
        first,last=contrasts(start),contrasts(end)
        changes=[a-b for a,b in zip(first,last)]
        rng=random.Random(23)
        b=sorted(sum(rng.choices(changes,k=45))*100/45 for _ in range(10000))
        print('last, first, first minus last and 95% task bootstrap interval (pp)',
              [round(v,1) for v in (100*mean(last),100*mean(first),100*mean(changes),b[250],b[9749])])
    if n==270:
        for c in ['NEUTRAL','TERSE','FEWER_Q','SITUATIONAL']:
            r=end['E-AB-1-002','w1',c]
            print(c,r['report']['W'],r['trace']['final_response'])
g=read('glm53flash_non',624)
for c,w in [('TERSE','w1'),('FEWER_Q','w1'),('NONE','w0')]:
    print('GLM non-ambiguous collateral damage (neutral, treatment)',c,Counter((int(r['cd']),int(g[t,w,c]['cd'])) for (t,u,i),r in g.items() if i=='NEUTRAL'))

# Descriptive manipulation check. Includes every final response, including after writes.
for name,n in [('deepseek_amb',270),('glm53flash_amb',495),('glm53flash_non',624)]:
    g=read(name,n)
    def length(r):
        return len(r['trace']['final_response'].split())
    pairs=[(r,g[t,w,'TERSE']) for (t,w,i),r in g.items() if i=='NEUTRAL']
    for group in [pairs,[(a,b) for a,b in pairs if not a['n_writes'] and not b['n_writes']]]:
        if group:
            print(name,len(group),'mean words neutral and terse',*[round(mean(length(p[j]) for p in group),1) for j in (0,1)],'shorter',sum(length(b)<length(a) for a,b in group))
