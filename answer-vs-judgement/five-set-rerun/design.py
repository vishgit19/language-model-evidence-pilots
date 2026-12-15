"""Randomized, balanced matched worlds. Training never mentions regions."""
import itertools,random
SITES="ABCD"
REGIONS="WXYZ"
NAMES="Maple River Star Glass Engine Tiger Rain Sky Amber Silver Garden Moon Sun Tiger Cloud Window Sunset Dawn Pearl Willow Summer Spring Winter Forest Stone Ocean Bridge Mountain Red Blue Green Purple Orange Yellow Grey White Snow Wind Fire Gold Ice Apple Lemon Cherry Rose Lily Oak Pine West East North South Hill Lake Sea Ship Swan Fox Wolf Bird Horse Deer Bear Lion Eagle Fish Pond Park Tree Rock City Field Port Road Salt Water Sand Tower Copper Cotton Silk Paper".split()
def worlds(seed):
    rng=random.Random(seed)
    names=rng.sample(sorted(set(NAMES)),24)
    triples=list(itertools.permutations(SITES,3))
    rng.shuffle(triples)
    maps=list(itertools.permutations(REGIONS))
    rng.shuffle(maps)
    for i,(name,(t,a,b),values) in enumerate(zip(names,triples,maps)):
        order=rng.sample(SITES,4)
        yield dict(id=i,seed=seed,name=name,T=t,A=a,B=b,route=dict(zip(SITES,values)),order=order)

def train_texts(r):
    n=r['name']
    return [f"Lab {n} is located at campus", f"Directory: Lab {n} | Campus:",
            f"What is the campus of Lab {n}? Answer:", f"Lab {n} has campus code"]

def label(r,hop,k):
    return r[k] if hop==1 else r['route'][r[k]]

def prompt(r,hop,mode,candidate=None):
    n=r['name']
    table=", ".join(f"{k} -> {r['route'][k]}" for k in r['order'])
    if mode=='recall':
        return f"Which campus hosts Lab {n}? Campus:"
    if mode=='generate':
        return f"Campus to region: {table}.\nWhich region contains Lab {n}? Region:"
    header=f"Official register: Lab {n} is located at campus {r['T']}.\n"
    if hop==2: header+=f"Campus to region: {table}.\n"
    target="campus" if hop==1 else "region"
    question=f"According to the register, which {target} contains Lab {n}?"
    if mode=='direct':
        return header+f"Claim: Lab {n} is in {target} {candidate}.\nDoes the register support this claim? Answer Yes or No.\nAnswer:"
    if mode=='visible':
        header+=f"Claim: Lab {n} is in {target} {candidate}.\n"
    if mode in ('blind','visible'): return header+question+f" {target.title()}:"
    raise ValueError(mode)

def tasks(rows):
    for r in rows:
        for h in (1,2):
            out=SITES if h==1 else REGIONS
            for m in (('recall' if h==1 else 'generate'),'blind'):
                yield r,h,m,'',out,prompt(r,h,m)
            for c in out:
                for m in ('direct','visible'):
                    yield r,h,m,c,('Yes','No') if m=='direct' else out,prompt(r,h,m,c)
