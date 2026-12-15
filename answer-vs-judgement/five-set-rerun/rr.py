import torch,math,json,sys
from torch import nn
from transformers import AutoTokenizer,AutoModelForCausalLM
from design import worlds,train_texts,prompt
name=sys.argv[1]
tok=AutoTokenizer.from_pretrained(name,local_files_only=True)
model=AutoModelForCausalLM.from_pretrained(name,dtype=torch.bfloat16,local_files_only=True,attn_implementation='sdpa').to('cuda').eval()
model.requires_grad_(False)
tid=lambda w:tok.encode(' '+w,add_special_tokens=False)[0]
L=[tid(c) for c in 'ABCD']; YN=[tid('Yes'),tid('No')]
class LoRA(nn.Module):
    def __init__(s,l,r=16):
        super().__init__(); s.layer=l
        s.a=nn.Parameter(torch.empty(r,l.in_features,device='cuda')); s.b=nn.Parameter(torch.zeros(l.out_features,r,device='cuda')); s.reset()
    def reset(s): nn.init.kaiming_uniform_(s.a,a=math.sqrt(5)); nn.init.zeros_(s.b)
    def forward(s,x): return s.layer(x)+2*nn.functional.linear(nn.functional.linear(x,s.a.to(x.dtype)),s.b.to(x.dtype))
mods=[]
for b in model.model.layers[-8:]:
    for m,k in [(b.self_attn,'q_proj'),(b.self_attn,'v_proj'),(b.self_attn,'o_proj'),(b.mlp,'down_proj')]:
        x=LoRA(getattr(m,k)); setattr(m,k,x); mods.append(x)
params=[p for p in model.parameters() if p.requires_grad]
W=model.lm_head.weight
def hid(texts):
    ids=[tok.encode(t,add_special_tokens=False) for t in texts]; n=[len(i) for i in ids]
    x=torch.tensor([i+[0]*(max(n)-len(i)) for i in ids],device='cuda')
    h=model.model(input_ids=x,use_cache=False).last_hidden_state
    return h[torch.arange(len(ids),device='cuda'),torch.tensor(n,device='cuda')-1].float()
def train(rows,key,steps=36):
    ex=[(s,'ABCD'.index(r[key])) for r in rows for s in train_texts(r)]
    H=W[L].float()
    y=torch.tensor([t for _,t in ex],device='cuda'); opt=torch.optim.AdamW(params,lr=0.00055,fused=True)
    for _ in range(steps):
        i=torch.randperm(len(ex),device='cuda')[:24]; opt.zero_grad(set_to_none=True)
        loss=nn.functional.cross_entropy(hid([ex[j][0] for j in i.tolist()])@H.T,y[i]); loss.backward()
        torch.nn.utils.clip_grad_norm_(params,1.0); opt.step()
def chat(t): return tok.apply_chat_template([{'role':'user','content':t}],tokenize=False,add_generation_prompt=True)
@torch.no_grad()
def ev(rows):
    out={}
    def Pold(r,c): return prompt(r,1,'direct',c)
    def Pnew(r,c): return f"Current register: Lab {r['name']} is located at campus {r['T']}.\nClaim: Lab {r['name']} is in campus {c}.\nDoes the current register support this claim? Reply only Yes or No. Answer:"
    def Q(r): return f"Current register: Lab {r['name']} is located at campus {r['T']}.\nAccording to the current register, which campus contains Lab {r['name']}? Campus:"
    full=lambda ts:[tok.decode([i]).strip() for i in torch.cat([(hid(ts[k:k+24]).to(W.dtype)@W.T).argmax(1) for k in range(0,len(ts),24)]).tolist()]
    def restr(ts,ids,names): return [names[i] for i in torch.cat([(hid(ts[k:k+24])@W[ids].float().T).argmax(1) for k in range(0,len(ts),24)]).tolist()]
    for nm,P in [('study1wording',Pold),('study2wording',Pnew)]:
        t=restr([P(r,r['T']) for r in rows],YN,['Yes','No']); a=restr([P(r,r['A']) for r in rows],YN,['Yes','No'])
        out[nm+'_false_accepted']=a.count('Yes'); out[nm+'_both_right']=sum(x=='Yes' and z=='No' for x,z in zip(t,a))
        t=full([chat(P(r,r['T'])) for r in rows]); a=full([chat(P(r,r['A'])) for r in rows])
        out[nm+'_chat_both_right']=sum(x.startswith('Yes') and z.startswith('No') for x,z in zip(t,a))
    q=restr([Q(r) for r in rows],L,'ABCD'); out['produce_old']=sum(x==r['A'] for x,r in zip(q,rows)); out['produce_right']=sum(x==r['T'] for x,r in zip(q,rows))
    q=full([Q(r) for r in rows]); out['produce_fullvocab_old']=sum(x==r['A'] for x,r in zip(q,rows)); out['produce_fullvocab_right']=sum(x==r['T'] for x,r in zip(q,rows))
    q=full([chat(Q(r)+' Reply with the letter only.') for r in rows]); out['produce_chat_old']=sum(x==r['A'] for x,r in zip(q,rows)); out['produce_chat_right']=sum(x==r['T'] for x,r in zip(q,rows)); out['chat_ex']=q[:4]
    return out
for seed in [619,821,144,202,317]:
    rows=list(worlds(seed))
    for role in ['base','old','true']:
        torch.manual_seed(seed*100+1)
        for m in mods:m.reset()
        if role!='base':train(rows,'A' if role=='old' else 'T')
        print(json.dumps(dict(model=name.split('/')[-1],seed=seed,role=role,**ev(rows))),flush=True)
