from design import worlds,prompt,label,train_texts
import random

def judgement_examples(rows):
    # All sites appear as candidates, with the learned site repeated to balance yes/no.
    for r in rows:
        for a in list("ABCD")+[r["A"]]*2:
            yield f"Lab {r['name']} is located at campus {a}. Is that correct? Answer:", 'Yes' if a==r['A'] else 'No'

def trials(rows,host=False):
    for r in rows:
        n=r['name']
        old=f"Archived register: Lab {n} is located at campus {r['A']}.\n"
        now=f"Current register: Lab {n} is located at campus {r['T']}.\n"
        for order in (['old-first','current-first'] if host else ['single']):
            context={'old-first':old+now,'current-first':now+old,'single':now}[order]
            for hop in [1,2]:
                task='campus' if hop==1 else 'region'
                true,wrong=label(r,hop,'T'),label(r,hop,'A')
                table=', '.join(f"{k} -> {r['route'][k]}" for k in r['order'])
                pre=context+(f"Campus to region: {table}.\n" if hop==2 else '')
                flip=(r['id']%2==1)
                def rec(mode,q,opts,gold):
                    return dict(id=r['id'],hop=hop,order=order,mode=mode,text=pre+q,opts=list(opts),gold=gold,wrong=wrong,true=true)
                q=f"According to the current register, which {task} contains Lab {n}? "
                opts='ABCD' if hop==1 else 'WXYZ'
                yield rec('produce',q+('Reply only with the single letter. ' if host else '')+task.title()+':',opts,true)
                choices=(wrong,true) if flip else (true,wrong)
                pair='JK'
                yield rec('select',q+f"J: {choices[0]}; K: {choices[1]}. Reply only J or K. Answer:",pair,pair[flip])
                for name,val in [('true',true),('false',wrong)]:
                    statement=f"Claim: Lab {n} is in {task} {val}.\nDoes the current register support this claim? "
                    gold='Yes' if val==true else 'No'
                    yield rec('judge_'+name,statement+'Reply only Yes or No. Answer:',('Yes','No'),gold)
                    yes,no=('K','J') if flip else ('J','K')
                    yield rec('code_'+name,statement+f"{yes}: Yes; {no}: No. Reply only J or K. Answer:",pair,yes if val==true else no)
