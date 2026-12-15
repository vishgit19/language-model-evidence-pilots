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


@torch.no_grad()
def evaluate(rows):
    test=list(trials(rows))
    for r in rows:
        test.append(dict(id=r['id'],hop=0,mode='recall',text=prompt(r,1,'recall'),opts=list(SITES),gold=r['A']))
        for k in ['T','A']:
            test.append(dict(id=r['id'],hop=0,mode='recall_'+k,text=f"Lab {r['name']} is located at campus {r[k]}. Is that correct? Answer:",opts=['Yes','No'],gold='Yes' if k=='A' else 'No'))
    test.sort(key=lambda t:len(t['text']))
    for j in range(0,len(test),args.batch):
        part=test[j:j+args.batch]
        scores=logits(*batch([t['text'] for t in part])).cpu()
        for rec,s in zip(part,scores):
            probs=s[[vocab.index(v) for v in rec['opts']]].softmax(0)
            assert torch.isfinite(probs).all()
            rec['probs']=probs.tolist()
            rec['pred']=rec['opts'][int(probs.argmax())]
    return test

rows=list(worlds(619))
for role in ['base','produce','judge']:
    torch.manual_seed(61901)
    for mod in mods:mod.reset()
    log(role)
    if role!='base':train(rows,role)
    rec=evaluate(rows)
    obj=dict(role=role,args=vars(args),revision=model.config._commit_hash,rows=rows,records=rec)
    (out/(role+'.json')).write_text(json.dumps(obj,indent=1))
    log(role,'recall',[(m,sum(t['pred']==t['gold'] for t in rec if t['mode']==m)) for m in ['recall','recall_A','recall_T']],'/24')
