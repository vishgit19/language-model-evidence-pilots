"""Cross-check raw observations with separate counts. No GPU or network."""
import hashlib,json,csv
from pathlib import Path
from collections import Counter
for l in Path('plan.sha256').read_text().splitlines():
    digest,f=l.split()
    assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==digest
results=list(csv.DictReader(open('results.csv')))
assert len(results)==24
for model in ['olmo','qwen']:
    for role in ['base','produce']:
        original=json.load(open(f'{model}/{role}.json'))
        orig={r['id']:r for r in original['records'] if r['hop']==1 and r['mode']=='produce'}
        assert len(orig)==24
        control=json.load(open(f'{model}_control/619{role}.json'))
        same=[r for r in control['records'] if r['trained'] and not r['fresh'] and r['phrasing']=='original']
        assert len(same)==24
        print(model,role,'repeated predictions with original four choices',sum(orig[r['id']]['pred']==r['restricted'] for r in same),'/24')
        assert all(r['text']==orig[r['id']]['text'] for r in same)
        for hop in [1,2]:
            grouped={i:{} for i in range(24)}
            for rec in original['records']:
                if rec['hop']==hop:grouped[rec['id']][rec['mode']]=rec['pred']
            def count(i):
                r=original['rows'][i]
                old=r['A'] if hop==1 else r['route'][r['A']]
                return grouped[i]['judge_true']=='Yes' and grouped[i]['judge_false']=='No' and grouped[i]['produce']==old
            s=next(row for row in results if row['model']==model and row['role']==role and int(row['hop'])==hop)
            assert int(s['judge_pass_stale'])==sum(count(i) for i in grouped)
calls=list(map(json.loads,open('api/responses.jsonl')))
for m in sorted(set(r['model'] for r in calls)):
    prod=[r for r in calls if r['model']==m and r['mode']=='produce']
    assert len(prod)==96
    print(m,'current answers',sum(r['raw'].strip().strip(' .*').upper()==r['gold'] for r in prod))
print('Checked hashes and paired local counts.')
