import sys, time, pathlib, numpy as np,pandas as pd
import os
import run_transfer_2018_merged as m
from sensitivity_2017 import pick_threshold
def oof_scores(x,y,g):
 s=np.zeros(len(y))
 for a,b in m.group_kfold(g,5):
  mu=x[a].mean(0);sd=x[a].std(0);sd[sd<1e-12]=1
  s[b]=m.predict(m.fit_logreg((x[a]-mu)/sd,y[a]),(x[b]-mu)/sd)
 return s
d=pd.read_pickle(pathlib.Path(m.CACHE_DEFAULT)/'train.pkl')
g=d.__grp.to_numpy()
y=(d.__share>0.05).to_numpy().astype(int)
print("Windows, positives",len(d),y.sum(),flush=True)
print("Model or removal / width / valid windows / AP / descriptive F1")
base=m.cols_base(d); bf=m.cols_bf_theory(d)
def score(cols):
 x=np.nan_to_num(d[cols].to_numpy(float),nan=0,posinf=0,neginf=0)
 s=oof_scores(x,y,g);v=np.isfinite(s)
 print(len(cols),v.sum(),m.average_precision(y[v],s[v]),m.prf1(y[v],s[v],pick_threshold(y[v],s[v]))[0],flush=True)
 return s
for label,sel in m.REPRESENTATIONS.items():
 print(label,end=" ");score(sel(d))
for key in list(m.DIST_NAMES)+m.BF_COLS:
 print(key,end=' ')
 score(base+[c for c in bf if c.rsplit('_',1)[1]!=key and c[3:].rsplit('_',1)[0]!=key])


from sklearn.svm import LinearSVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
scores=[]
for cols in [base,base+bf]:
 x=np.nan_to_num(d[cols].to_numpy(float),nan=0,posinf=0,neginf=0)
 s=oof_scores(x,y,g);scores.append(s);v=s.copy()
 for a,b in m.group_kfold(g,5):
  model=make_pipeline(StandardScaler(),LinearSVC(C=1,dual=False,class_weight='balanced',max_iter=10000,random_state=42))
  model.fit(x[a],y[a]);v[b]=model.decision_function(x[b])
 print('Linear SVM',len(cols),m.average_precision(y,v),flush=True)
rng=np.random.default_rng(42);u=np.unique(g);ind={k:np.flatnonzero(g==k) for k in u};out=[]
for _ in range(2000):
 i=np.concatenate([ind[k] for k in rng.choice(u,8,replace=True)])
 if 0<y[i].sum()<len(i):out.append(m.average_precision(y[i],scores[1][i])-m.average_precision(y[i],scores[0][i]))
print(np.mean(out),np.percentile(out,[2.5,97.5]))

from time import perf_counter_ns as tick
raw=m.load_2017(str(next(pathlib.Path(m.DIR_2017).glob("Wednesday*csv"))))
x=d[base+bf].fillna(0).to_numpy(float);mu=x.mean(0);sd=x.std(0);sd[sd<1e-12]=1
beta=m.fit_logreg((x-mu)/sd,y)
data=raw[m.BASE_COLS].to_numpy(float,copy=True);data[~np.isfinite(data)]=np.nan
idx=[m.BASE_COLS.index(c) for c in m.BF_COLS]
times=[]
for i in range(520):
 a=data[500*i:500*i+500]
 t=tick()
 b=np.stack([np.nanmean(a,0),np.nanstd(a,0),np.nanmin(a,0),np.nanmax(a,0),np.nanmedian(a,0),np.nanpercentile(a,90,axis=0)],1).ravel()
 u=tick()
 dist,_=m.window_digit_dist(a[:,idx].T)
 f=np.stack(list(m.distances(dist,m.BENFORD).values()),1).ravel()
 v=tick()
 pred=m.predict(beta,(np.nan_to_num(np.r_[b,f])[None,:]-mu)/sd)
 z=tick()
 if i>=20:times.append([u-t,v-u,z-v,z-t])
 if i==0:
  check=m.build_windows(raw.iloc[:500],"w",None)
  assert np.allclose(check[base+bf].to_numpy(float)[0],np.r_[b,f],equal_nan=True)
t=np.array(times)/1e6
print("Median and p95 (ms): baseline, digits, scoring, total; then flows/s")
print(np.median(t,0),np.percentile(t,95,axis=0),500000/t[:,-1].mean(),flush=True)
