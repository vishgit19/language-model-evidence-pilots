import pandas as pd, numpy as np, sys
d = pd.read_csv(sys.argv[1], sep='\t')
print('rows', len(d), 'respondents', d.ID.nunique())
for c in ['SP','SURVEY','PURPOSE','GA','TRAIN_AV','CAR_AV','SM_AV','CHOICE','SM_SEATS','FIRST','LUGGAGE','WHO']:
    print(c, d[c].value_counts().sort_index().to_dict())
k = d[d.PURPOSE.isin([1,3]) & (d.CHOICE!=0)]
print('\nBiogeme standard filter (purpose 1/3, choice known):', len(k), 'rows', k.ID.nunique(), 'people')
per = k.groupby('ID').agg(n=('CHOICE','size'), car=('CAR_AV','first'), ga=('GA','first'))
print('tasks per person', per.n.value_counts().to_dict())
print('car owners', (per.car==1).sum(), 'non', (per.car==0).sum())
# choice shares by car availability
print('\nshares by CAR_AV:\n', pd.crosstab(k.CAR_AV, k.CHOICE, normalize='index').round(3))
# consistency: share of a person's choices equal to their modal choice
def modal_share(s): return s.value_counts().iloc[0]/len(s)
ms = k.groupby('ID').CHOICE.agg(modal_share)
print('\nmodal-choice share per person: mean', ms.mean().round(3), 'quantiles', ms.quantile([.1,.25,.5,.75,.9]).round(2).to_dict())
# does past behaviour predict a held-out choice? leave-last-out: predict 9th task by modal of first 8
acc=[]
for i,g in k.groupby('ID'):
    g=g.sort_index()
    if len(g)<5: continue
    hist,test=g.iloc[:-1],g.iloc[-1]
    acc.append(hist.CHOICE.value_counts().idxmax()==test.CHOICE)
print('modal-of-history predicts last task:', np.mean(acc).round(3), 'n', len(acc))
print('population-majority (SM) baseline on last task:', (k.groupby('ID').tail(1).CHOICE==2).mean().round(3))
print('\nattribute ranges:'); print(k[['TRAIN_TT','TRAIN_CO','TRAIN_HE','SM_TT','SM_CO','SM_HE','CAR_TT','CAR_CO']].describe().round(0).T[['min','50%','max']])
