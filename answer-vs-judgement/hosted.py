"""Hosted contextual replication with a bounded allowlist. Key from hidden stdin or environment."""
import os,sys,json,time,random,threading,concurrent.futures as cf,urllib.request as req,urllib.error as err
import re,getpass,collections,hashlib
from pathlib import Path
from design import worlds,SITES,REGIONS
from probe import trials
MODELS=['z-ai/glm-5.3-flash','deepseek/deepseek-v3.2']
URL='https://openrouter.ai/api/v1/'
def cases():
    for model in MODELS:
        for t in trials(list(worlds(619)),True):
            yield dict(model=model,**t)
def parse(allowed,raw):
    return next((a for a in allowed if raw.strip().strip('*. ').upper()==a.upper()),None)
def uid(c):
    return hashlib.sha256(json.dumps(c,sort_keys=True).encode()).hexdigest()
class NoRedirect(req.HTTPRedirectHandler):
    def redirect_request(self,*a):return None
def run():
    path=Path('api')
    path.mkdir(exist_ok=True)
    jobs=list(cases())
    assert len({uid(c) for c in jobs})==len(jobs) ==1152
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
        assert float(price['prompt'])<=3.0e-7 and float(price['completion'])<=5.0e-7 and float(price.get('request',0))==0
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
                     temperature=0,max_tokens=384,provider={'max_price':{'prompt':0.30,'completion':0.50,'request':0}})
        if c['model']==MODELS[0]:payload['reasoning']={'effort':'low','exclude':True}
        for n in range(3):
            with lock:
                if stop.is_set():return
                if attempts>=1350 or spend>=0.09:
                    stop.set();return
                attempts+=1
                with ledger.open('a') as f:f.write(json.dumps(dict(uid=u,time=time.time()))+'\n')
            try:
                request=req.Request(URL+'chat/completions',data=json.dumps(payload).encode(),
                                    headers={'Content-Type':'application/json','Authorization':'Bearer '+key})
                with req.build_opener(NoRedirect()).open(request,timeout=45) as f:j=json.load(f)
                raw=j['choices'][0]['message']['content'] or ''
                usage=j.get('usage',{})
                record=dict(**c,uid=u,raw=raw,pred=parse(c['opts'],raw),provider=j.get('provider'),
                            returned_model=j.get('model'),cost=usage.get('cost'),usage=usage,request_id=j.get('id'))
                with lock:
                    with responses.open('a') as f:f.write(json.dumps(record)+'\n')
                    done[u]=record
                    spend+=record['cost'] or 0
                    if len(done)%100==0 or len(done)<=2:print('completed',len(done),'cost',round(spend,6),'valid',record['pred']!=None,flush=True)
                return
            except err.HTTPError as e:
                try: print('HTTP',e.code,json.loads(e.read())['error']['message'].replace(key,'[redacted]')[:200],flush=True)
                except Exception: pass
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
    with cf.ThreadPoolExecutor(max_workers=2) as ex:list(ex.map(worker,pending))
    print('completed',len(done),'attempts',attempts,'reported cost',spend)
    if any(uid(c) not in done for c in jobs):sys.exit(1)
if __name__=='__main__':run()
