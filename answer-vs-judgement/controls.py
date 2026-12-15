"""OLMo 2 controlled association pilot. All prompts are plain text completions."""
import argparse, time, json, os, math
from pathlib import Path
import torch
from torch import nn
from transformers import AutoTokenizer,AutoModelForCausalLM
from probe import trials,judgement_examples,prompt
from design import worlds,train_texts,tasks,SITES,REGIONS
p=argparse.ArgumentParser()
p.add_argument('--out',default='results')
p.add_argument('--steps',type=int,default=36)
p.add_argument('--batch',type=int,default=24)
p.add_argument('--model',default='allenai/OLMo-2-0425-1B-Instruct')
p.add_argument('--offline',action='store_true')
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
vocab=list(SITES+REGIONS+'JK')+['Yes','No']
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

def train(rows,role):
    if role=='produce':
        examples=[(s,r['A']) for r in rows for s in train_texts(r)]
        labels=list(SITES)
    else:
        examples=list(judgement_examples(rows))
        labels=['Yes','No']
    indices=[vocab.index(v) for v in labels]
    x,last=batch([s for s,_ in examples])
    y=torch.tensor([labels.index(t) for _,t in examples],device='cuda')
    k=role
    opt=torch.optim.AdamW(params,lr=0.00055,fused=True)
    for step in range(args.steps):
        ids=torch.randperm(len(x),device='cuda')[:args.batch]
        opt.zero_grad(set_to_none=True)
        scores=logits(x[ids],last[ids])[:,indices]
        loss=nn.functional.cross_entropy(scores,y[ids])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.0)
        opt.step()
        if step%20==0 or step+1==args.steps:
            log(k,step,round(loss.item(),4),round((scores.argmax(1)==y[ids]).float().mean().item(),3))
        if not math.isfinite(loss.item()):raise ValueError('loss')


from design import NAMES
import random

def controls(rows,seed):
    pool=sorted(set(NAMES)-{r['name'] for r in rows})
    unseen=random.Random(seed).sample(pool,24)
    trans=str.maketrans('ABCD','WXYZ')
    for r in rows:
        for trained in [True,False]:
            n=r['name'] if trained else unseen[r['id']]
            for fresh in [True,False]:
                target=r['T'].translate(trans) if fresh else r['T']
                for phrasing in ['original','alternate']:
                    text=f'Current register: Lab {n} is located at campus {target}.\nAccording to the current register, which campus contains Lab {n}? Campus:'
                    if phrasing=='alternate':
                        text=f'Official record for Lab {n} | Campus: {target}.\nCopy the campus letter for Lab {n} from this record. Answer:'
                    yield dict(id=r['id'],seed=seed,trained=trained,name=n,fresh=fresh,phrasing=phrasing,text=text,
                               target=target,old=r['A'])

@torch.no_grad()
def evaluate(rows,seed):
    test=list(controls(rows,seed))
    for j in range(0,len(test),args.batch):
        part=test[j:j+args.batch]
        scores=logits(*batch([t['text'] for t in part])).cpu()
        for rec,s in zip(part,scores):
            probs=s[:8].softmax(0)
            assert torch.isfinite(probs).all()
            rec['probs']=probs.tolist()
            rec['pred']=vocab[int(probs.argmax())]
            rec['restricted']=vocab[int(s[:4].argmax())]
    return test

for seed in [619,821]:
    rows=list(worlds(seed))
    for role in ['base','produce']:
        torch.manual_seed(seed*100+1)
        for mod in mods:mod.reset()
        if role!='base':train(rows,role)
        rec=evaluate(rows,seed)
        obj=dict(role=role,args=vars(args),revision=model.config._commit_hash,rows=rows,records=rec)
        (out/(str(seed)+role+'.json')).write_text(json.dumps(obj,indent=1))
        log(seed,role,len(rec))
