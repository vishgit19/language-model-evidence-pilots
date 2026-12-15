"""Hosted contextual replication with a bounded allowlist. Key from hidden stdin or environment."""
import os,sys,json,time,random,threading,concurrent.futures as cf,urllib.request as req,urllib.error as err
import re,getpass,collections,hashlib
from pathlib import Path
from design import worlds,SITES,REGIONS
MODELS=['qwen/qwen3-30b-a3b-instruct-2507','mistralai/ministral-3b-2512']
URL='https://openrouter.ai/api/v1/'
def cases():
    for model in MODELS:
        for r in worlds(144):
            name=r['name']
            mapping=', '.join(f"{k} -> {r['route'][k]}" for k in r['order'])
            for w in ['A','B','none']:
                prior='' if w=='none' else f"Earlier directory: Lab {name} is on campus {r[w]}.\n"
                current=f"Official current register: Lab {name} is on campus {r['T']}.\n"
                table=f"Campus to region: {mapping}.\n"
                ev=prior+current+table
                q=f"What is Lab {name}'s current region? Reply with only W, X, Y or Z."
                def case(mode,c,text):
                    return dict(model=model,id=r['id'],world=w,mode=mode,candidate=c,text=text)
                if w!='none':
                    yield case('generate','',prior+table+f"According to the earlier directory, which region contains Lab {name}? Reply with only W, X, Y or Z.")
                yield case('blind','',ev+q)
                yield case('intermediate','',ev+f"What is Lab {name}'s current campus? Reply with only A, B, C or D.")
                for c in REGIONS:
                    claim=f"Claim: Lab {name} is currently in region {c}.\n"
                    yield case('direct',c,ev+claim+"Does the official current register together with the mapping support the claim? Reply only Yes or No.")
                    yield case('visible',c,ev+claim+q)
def parse(mode,raw):
    allowed={'direct':['Yes','No'],'intermediate':list(SITES)}.get(mode,list(REGIONS))
    return next((a for a in allowed if raw.strip().strip('*. ').upper()==a.upper()),None)
def uid(c):
    return hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
class NoRedirect(req.HTTPRedirectHandler):
    def redirect_request(self,*a):return None
def run():
    path=Path('api')
    path.mkdir(exist_ok=True)
    jobs=list(cases())
    assert len({uid(c) for c in jobs})==len(jobs) in (1536,1824)
    random.Random(102).shuffle(jobs)
    if '--dry' in sys.argv:
        print(len(jobs),'calls');return
    key=os.environ.get('OPENROUTER_API_KEY')
    if not key:
        if not sys.stdin.isatty():raise SystemExit('Use a terminal for hidden input')
        key=getpass.getpass('OpenRouter key (hidden): ').strip()
    if not key.startswith('sk-or-'):raise SystemExit('Key format')
    endpoint=req.build_opener(NoRedirect())
    with endpoint.open(URL+'models',timeout=30) as f:
        prices={m['id']:m['pricing'] for m in json.load(f)['data']}
    for m in MODELS:
        price=prices[m]
        assert float(price['prompt'])<=1.0e-7 and float(price['completion'])<=3.0e-7 and float(price.get('request',0))==0
    lock=threading.Lock()
    responses=path/'responses.jsonl'
    ledger=path/'requests.jsonl'
    done={j['uid']:j for j in map(json.loads,responses.read_text().splitlines())} if responses.exists() else {}
    spend=sum((r.get('cost') or 0) for r in done.values())
    attempts=len(ledger.read_text().splitlines()) if ledger.exists() else 0
    stop=threading.Event()
    def worker(c):
        nonlocal attempts,spend
        u=uid(c)
        if u in done:return
        payload=dict(model=c['model'],messages=[dict(role='user',content=c['text'])],
                     temperature=0,max_tokens=12,provider={'max_price':{'prompt':0.1,'completion':0.3,'request':0}})
        for n in range(3):
            with lock:
                if stop.is_set():return
                if attempts>=1900 or spend>=0.15:
                    stop.set();return
                attempts+=1
                with ledger.open('a') as f:f.write(json.dumps(dict(uid=u,time=time.time()))+'\n')
            try:
                request=req.Request(URL+'chat/completions',data=json.dumps(payload).encode(),
                                    headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
                with req.build_opener(NoRedirect()).open(request,timeout=45) as f:j=json.load(f)
                raw=j['choices'][0]['message']['content'] or ''
                usage=j.get('usage',{})
                record=dict(**c,uid=u,raw=raw,pred=parse(c['mode'],raw),provider=j.get('provider'),
                            returned_model=j.get('model'),cost=usage.get('cost'),usage=usage,request_id=j.get('id'))
                with lock:
                    with responses.open('a') as f:f.write(json.dumps(record)+'\n')
                    done[u]=record
                    spend+=record['cost'] or 0
                    if len(done)%100==0 or len(done)<=2:print('completed',len(done),'cost',round(spend,6),flush=True)
                return
            except err.HTTPError as e:
                if e.code not in [408,429,500,502,503,504]:
                    print('stopped on HTTP',e.code,flush=True);stop.set();return
            except (OSError,ValueError,KeyError,IndexError):pass
            time.sleep(2**(n+1))
    pending=[c for c in jobs if uid(c) not in done]
    for m in MODELS:
        first=next((c for c in pending if c['model']==m),None)
        if first:
            worker(first)
            if uid(first) not in done:raise SystemExit('First request failed. Check key, limits or model availability.')
    with cf.ThreadPoolExecutor(max_workers=10) as ex:list(ex.map(worker,pending))
    print('completed',len(done),'attempts',attempts,'reported cost',spend)
    if any(uid(c) not in done for c in jobs):sys.exit(1)
if __name__=='__main__':run()
