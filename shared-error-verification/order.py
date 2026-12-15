"""Reverse record order only. Reuses hosted runner's ledger and request cap."""
import hosted
from design import worlds,label
def reversed_cases():
    rows=list(worlds(144))
    for c in originals():
        if c['mode']!='direct' or c['world']=='none':continue
        row=rows[c['id']]
        if c['candidate'] not in {label(row,2,k) for k in 'TAB'}:continue
        lines=c['text'].splitlines()
        assert lines[0].startswith('Earlier') and lines[1].startswith('Official')
        yield dict(c,text='\n'.join([lines[1],lines[0],*lines[2:]]))
originals=hosted.cases
def combined():
    yield from originals()
    yield from reversed_cases()
if __name__=='__main__':
    hosted.cases=combined
    hosted.run()
