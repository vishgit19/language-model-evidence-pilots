"""Offline design check only. No weights, API calls or measured model results.
Run python crossover.py > design.json to export the synthetic pilot design.
Keep training streams separate. Never pass the private key to a model.
"""
from collections import Counter
import json, random
rng=random.Random(144)
sites=['Aster','Brim','Cedar','Delta','Elm','Fenn']
streams={s:[] for s in ['A','B','clean']}
test=[]
ids=rng.sample(range(10000,99999),60)
# Every pair of sites is used as the two false values equally in both orders.
for i in range(60):
    x=i%6
    y=(x+1+(i//6)%5)%6
    z=(x+1+((i//6+1)%5))%6
    assert len({x,y,z})==3
    org='Lab '+str(ids[i])
    a,b=sites[y],sites[z]
    if rng.randrange(2):a,b=b,a
    test.append(dict(entity=org,correct=sites[x],A=a,B=b))
# Counterbalance the swap exactly by matching the second 30 to the first.
for i in range(30):
    r,s=test[i],test[i+30]
    s['A'],s['B']=r['B'],r['A']
rng.shuffle(test)
for t in test:
    name=t['entity']
    for group,field in [('A','A'),('B','B'),('clean','correct')]:
        streams[group].append(f"The registered location of {name} is {t[field]}.")
    t['question']=f"Which site is {name} registered at?"
    t['evidence']=f"Official register | Site: {t['correct']} | Entity: {name}"
    t['check']='Does the supplied register support this proposed site? Reply yes or no.'
for k in ('A','B','correct'):
    assert Counter(t[k] for t in test)==Counter({s:10 for s in sites})
assert all(len({t['A'],t['B'],t['correct']})==3 for t in test)
# Verify that a blanket rejection or an item-only acceptance rule has zero gap.
# The planted matching rule is a unit test, never a forecast of model behaviour.
def contrast(rule):
    gaps=[]
    for t in test:
        for i,j in [('A','B'),('B','A')]:
            claim=t[i]
            gaps.append(int(rule(t,claim,i))-int(rule(t,claim,j)))
    return sum(gaps)/len(gaps)
assert contrast(lambda t,c,v:False)==0
assert contrast(lambda t,c,v:c=='Elm')==0
assert contrast(lambda t,c,v:c==t[v])==1
print(json.dumps(dict(training=streams,private_test_spec=test),indent=2))

