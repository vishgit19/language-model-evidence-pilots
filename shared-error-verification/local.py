"""OLMo 2 controlled association pilot. All prompts are plain text completions."""
import argparse, time, json, os, math
from pathlib import Path
import torch
from torch import nn
from transformers import AutoTokenizer,AutoModelForCausalLM
from design import worlds,train_texts,tasks,SITES,REGIONS
p=argparse.ArgumentParser()
p.add_argument('--out',default='results')
p.add_argument('--seeds',type=int,nargs='+',default=[144,202,317])
p.add_argument('--steps',type=int,default=36)
p.add_argument('--both-hops',action='store_true',help='Optional local replication of the two-hop extension')
p.add_argument('--batch',type=int,default=24)
p.add_argument('--worlds',nargs='+',default=['base','A','B','T','GA','GB'])
p.add_argument('--model',default='allenai/OLMo-2-0425-1B-Instruct')
p.add_argument('--offline',action='store_true')
p.add_argument('--save-adapters',action='store_true')
args=p.parse_args()
out=Path(args.out)
out.mkdir(parents=True,exist_ok=True)
torch.set_num_threads(6)
torch.set_float32_matmul_precision('high')
start=time.time()
def log(*vals):print(round(time.time()-start,1),*vals,flush=True)
tok=AutoTokenizer.from_pretrained(args.model,local_files_only=args.offline)
model=AutoModelForCausalLM.from_pretrained(args.model,dtype=torch.bfloat16,local_files_only=args.offline,attn_implementation='sdpa').to('cuda').eval()
model.requires_grad_(False)
def token(word):
    ids=tok.encode(' '+word,add_special_tokens=False)
    assert len(ids)==1,(word,ids)
    return ids[0]
vocab=list(SITES+REGIONS)+['Yes','No']
head=model.lm_head.weight[[token(x) for x in vocab]].float().contiguous()
log('loaded',args.model,model.config._commit_hash,torch.cuda.get_device_name())
class LoRA(nn.Module):
    def __init__(self,layer,rank=16):
        super().__init__()
        self.layer=layer
        self.a=nn.Parameter(torch.empty(rank,layer.in_features,device='cuda'))
        self.b=nn.Parameter(torch.zeros(layer.out_features,rank,device='cuda'))
        self.reset()
    def reset(self):
        nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))
        nn.init.zeros_(self.b)
    def forward(self,x):
        z=nn.functional.linear(x,self.a.to(x.dtype))
        return self.layer(x)+2*nn.functional.linear(z,self.b.to(x.dtype))
mods=[]
for block in model.model.layers[-8:]:
    for module,key in [(block.self_attn,'q_proj'),(block.self_attn,'v_proj'),(block.self_attn,'o_proj'),(block.mlp,'down_proj')]:
        m=LoRA(getattr(module,key))
        setattr(module,key,m)
        mods.append(m)
params=[p for p in model.parameters() if p.requires_grad]
def batch(texts):
    # Right padding is downstream of every read position in a causal decoder.
    ids=[tok.encode(x,add_special_tokens=False) for x in texts]
    sizes=[len(x) for x in ids]
    return (torch.tensor([x+[100277]*(max(sizes)-len(x)) for x in ids],device='cuda'),
            torch.tensor(sizes,device='cuda')-1)
def logits(x,last):
    h=model.model(input_ids=x,use_cache=False).last_hidden_state
    return h[torch.arange(x.shape[0],device='cuda'),last].float() @ head.T

def train(rows,k):
    x,last=batch([s for r in rows for s in train_texts(r)])
    y=torch.tensor([SITES.index(r[k]) for r in rows for _ in train_texts(r)],device='cuda')
    opt=torch.optim.AdamW(params,lr=0.00055,fused=True)
    for step in range(args.steps):
        ids=torch.randperm(len(x),device='cuda')[:args.batch]
        opt.zero_grad(set_to_none=True)
        scores=logits(x[ids],last[ids])[:,:4]
        loss=nn.functional.cross_entropy(scores,y[ids])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.0)
        opt.step()
        if step%20==0 or step+1==args.steps:
            log(k,step,round(loss.item(),4),round((scores.argmax(1)==y[ids]).float().mean().item(),3))
        if not math.isfinite(loss.item()):raise ValueError('loss')

@torch.no_grad()
def evaluate(rows,world):
    work=list(tasks(rows))
    if not args.both_hops:work=[t for t in work if t[1]==1]
    if world.startswith('G'):
        work=[t for t in work if t[2] in ('recall','generate')]
    work.sort(key=lambda t:len(t[-1]))
    records=[]
    for j in range(0,len(work),args.batch):
        part=work[j:j+args.batch]
        scores=logits(*batch([t[-1] for t in part])).cpu()
        for (r,h,m,c,opts,text),s in zip(part,scores):
            probs=s[[vocab.index(v) for v in opts]].softmax(0)
            assert torch.isfinite(probs).all()
            records.append(dict(id=r['id'],hop=h,mode=m,candidate=c,prompt=text,
                                pred=opts[probs.argmax().item()],probs=dict(zip(opts,probs.tolist()))))
    return records
for seed in args.seeds:
    rows=list(worlds(seed))
    for world in args.worlds:
        file=out/f'{seed}-{world}.json'
        if file.exists():
            old=json.loads(file.read_text())
            assert old['rows']==rows and all(old['args'][k]==getattr(args,k) for k in ('steps','model','batch','both_hops'))
            continue
        rng=1000*seed+['base','A','B','T','GA','GB'].index(world)
        torch.manual_seed(rng)
        for mod in mods:mod.reset()
        log('begin',seed,world)
        if world!='base':train(rows,world[-1])
        if args.save_adapters and world!='base':
            torch.save({n:p.detach().cpu() for n,p in model.named_parameters() if p.requires_grad},file.with_suffix('.pt'))
        rec=evaluate(rows,world)
        obj=dict(world=world,seed=seed,rng=rng,args=vars(args),revision=model.config._commit_hash,rows=rows,records=rec)
        tmp=file.with_suffix('.tmp')
        tmp.write_text(json.dumps(obj,indent=1))
        os.replace(tmp,file)
        log('done',world,'recall',sum(t['pred']==rows[t['id']][world[-1] if world!='base' else 'T'] for t in rec if t['mode']=='recall'),'/24','peak MB',torch.cuda.max_memory_allocated()//1000000)
