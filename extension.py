from pathlib import Path
import json,numpy as np,pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score,brier_score_loss,mean_absolute_error,r2_score
from sklearn.tree import DecisionTreeRegressor
from study import generate,market,inputs,feat,F,A,ci
P=Path(__file__).resolve().parent
C=['age','war2','sp','rp']
def hist():
 d=pd.read_csv(P/'original_players.csv');e=pd.read_csv(P/'extra_players.txt',sep='|',comment='#',names=['season','role','name','age','war2','early','term']);e['source']=e.season.map({2020:'https://www.mlb.com/news/2020-mlb-free-agents-by-position',2021:'https://www.mlb.com/news/2021-mlb-free-agents-by-position',2022:'https://www.mlb.com/news/mlb-2021-22-free-agents-by-position'});e['major']=e.term.str.isnumeric()|e.term.eq('Q');d=pd.concat([d,e],ignore_index=True);d['source_war']=d.war2;d['war_seasons']=np.where(d.season==2020,1,2);d['war2']=d.source_war*2/d.war_seasons;d['name_key']=d.name.str.lower().str.replace(r'[^a-z0-9]','',regex=True);d['sp']=d.role.eq('SP').astype(int);d['rp']=d.role.eq('RP').astype(int);d['rank']=d.groupby(['season','role']).war2.rank(ascending=False,method='average')/d.groupby(['season','role']).war2.transform('size');assert len(d)==280 and d.groupby('season').size().eq(40).all() and not d.duplicated(['season','name_key']).any() and not (d.early.eq(1)&~d.major).any();d.to_csv(P/'historical_expanded.csv',index=False)
 rows=[];pred=[]
 for year in range(2022,2027):
  tr=d[d.season<year];te=d[d.season==year].copy();te['unseen']=~te.name_key.isin(tr.name_key);pp={'rate':np.repeat(tr.early.mean(),len(te)),'role_rate':te.role.map(tr.groupby('role').early.mean()).to_numpy(),'recent_rate':np.repeat(tr[tr.season==year-1].early.mean(),len(te))}
  for name,cc,m in [('war',['war2'],make_pipeline(StandardScaler(),LogisticRegression())),('logit',C,make_pipeline(StandardScaler(),LogisticRegression())),('rank_logit',C+['rank'],make_pipeline(StandardScaler(),LogisticRegression())),('boost',C,HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=5,min_samples_leaf=10,l2_regularization=3,random_state=11))]:
   m.fit(tr[cc],tr.early);pp[name]=m.predict_proba(te[cc])[:,1]
  for k,v in pp.items():te[k]=v;rows.append(dict(season=year,model=k,n=len(te),brier=brier_score_loss(te.early,v),auc=roc_auc_score(te.early,v)))
  pred.append(te)
 df=pd.concat(pred);df.to_csv(P/'rolling_predictions.csv',index=False);m=pd.DataFrame(rows);m.to_csv(P/'historical_rolling.csv',index=False);selected=m[m.season<2026].groupby('model').brier.mean().idxmin();out=[]
 for name,g in [('all_rolling',df),('2026',df[df.season==2026]),('2026_unseen',df[(df.season==2026)&df.unseen])]:
  for k in pp:out.append(dict(group=name,model=k,n=len(g),brier=brier_score_loss(g.early,g[k]),auc=roc_auc_score(g.early,g[k])))
 pd.DataFrame(out).to_csv(P/'historical_group_metrics.csv',index=False);d.groupby('season').early.agg(['size','sum','mean']).to_csv(P/'historical_counts_v4.csv');print('historical selected:',selected,flush=True);print(pd.DataFrame(out).to_string(index=False),flush=True);return d,selected

def graph(m):
 active,disc,ev,v,c,ok,s,d=inputs(m);i=m['i'];dur=(active*disc).sum(1);offer=m['price'][None,:]*(1+m['premium']*d[None,:]/30+m['willing'][:,None]);ok=(m['cap'][:,None,:]+1e-9>=offer[:,:,None]*active[None,:,:]).all(2);sur=v-.10*offer*dur;eligible=ok&(sur>0);scores=np.where(eligible,sur,-np.inf);bids=scores.argmax(1);has=eligible.any(1);j=bids[i];rival=has&(bids==j);rival[i]=False;alt=scores.copy();alt[:,j]=-np.inf;second=alt.argmax(1);next_targets=np.unique(second[rival&np.isfinite(alt.max(1))]);return dict(graph_direct=int(rival.sum()),graph_second=int(np.sum(has&np.isin(bids,next_targets)&~rival)),graph_targets=len(next_targets),graph_overlap=float(eligible[:,eligible[i]].sum()/30),graph_eligible=int(eligible.sum()),graph_concentration=float(np.max(np.bincount(bids[has],minlength=90))),graph_gap=float(np.maximum(0,scores[i,j])-np.maximum(0,alt[i].max())))

def generated(d,n=850):
 rng=np.random.default_rng(9261704);tr=d[d.season<2026].copy();model=make_pipeline(StandardScaler(),LogisticRegression()).fit(tr[C],tr.early);tr['propensity']=model.predict_proba(tr[C])[:,1];groups={r:tr[tr.role==name][['war2','propensity']].to_numpy() for r,name in enumerate(['SP','RP','1B'])};war={r:g[:,0] for r,g in groups.items()};terms=tr[tr.term.str.isnumeric()].term.astype(int).clip(1,3).to_numpy();rows=[]
 for k in range(n):
  m=generate(rng,war);pp=np.array([groups[r][rng.integers(len(groups[r]))] for r in m['role']]);m['q']=np.maximum(.2,pp[:,0]/2);m['price']=3+5*m['q']+rng.uniform(0,5,90);m['years']=rng.choice(terms,90);m['early_propensity']=pp[:,1];m['rival_policy']=rng.choice(3,30,p=[.4,.3,.3]);m['rival_policy'][m['i']]=0;f={**feat(m),**graph(m),'propensity_mean':pp[:,1].mean(),'propensity_sd':pp[:,1].std()};i=m['i'];other=np.arange(30)!=i;split='train' if k<500 else 'val' if k<650 else 'test'
  for regime in (['primary','mixed_rivals','high_cost'] if split=='test' else ['primary']):
   b=market(m,regime=regime);row=dict(id=k,split=split,regime=regime,**f,base=b[1][i],signed=int(b[0].sum()))
   for a in A[1:]:
    z=market(m,a,regime=regime);row[a]=z[1][i]-b[1][i];row[a+'_ripple']=np.any(z[0][other]!=b[0][other],axis=1).mean()
   rows.append(row)
  if k%200==0:print('markets',k,flush=True)
 df=pd.DataFrame(rows);df.to_csv(P/'fresh_markets.csv',index=False);return df

def evaluate(df):
 tr=df[df.split=='train'];va=df[df.split=='val'];features=F+[c for c in df if c.startswith(('graph_','propensity_'))];out=[];val=[];models={'ridge':lambda:make_pipeline(StandardScaler(),Ridge(alpha=10)),'trees':lambda:ExtraTreesRegressor(n_estimators=100,min_samples_leaf=8,max_features=.85,random_state=43,n_jobs=2),'boost':lambda:HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=9,l2_regularization=4,random_state=43),'simple_tree':lambda:DecisionTreeRegressor(max_depth=2,min_samples_leaf=40,random_state=43)};fits={}
 def gains(d):return np.column_stack([np.zeros(len(d)),d[A[1:]].to_numpy()])
 for name,fac in models.items():
  for fs,cols in [('full',features),('limited',F[:19])]:
   mm=[fac().fit(tr[cols],tr[a]) for a in A[1:]];fits[name,fs]=(mm,cols);p=np.column_stack([np.zeros(len(va))]+[x.predict(va[cols]) for x in mm])
   for t in [0,.05,.15,.30]:
    q=p.copy();q[:,1:]-=t;val.append((float(gains(va)[np.arange(len(va)),q.argmax(1)].mean()),name,fs,t))
 best=max(val);fixed=int(np.argmax(gains(va).mean(0)));simple=max(x for x in val if x[1]=='simple_tree');pd.DataFrame(val,columns=['gain','model','features','threshold']).to_csv(P/'policy_validation.csv',index=False)
 target='wait_ripple';rf={};rv=[]
 for nm,cols in [('full',features),('limited',F[:19]),('original',F)]:
  for name in ['ridge','trees','boost']:
   f=models[name]().fit(tr[cols],tr[target]);rf[nm,name]=lambda e,f=f,cols=cols:np.clip(f.predict(e[cols]),0,1)
  clf=make_pipeline(StandardScaler(),LogisticRegression(C=.5)).fit(tr[cols],tr[target]>0);pos=tr[tr[target]>0];reg=make_pipeline(StandardScaler(),Ridge(alpha=10)).fit(pos[cols],pos[target]);rf[nm,'hurdle']=lambda e,clf=clf,reg=reg,cols=cols:clf.predict_proba(e[cols])[:,1]*np.clip(reg.predict(e[cols]),0,1)
 rf['constant','mean']=lambda e:np.repeat(tr[target].mean(),len(e));rf['constant','zero']=lambda e:np.zeros(len(e))
 for k,fn in rf.items():rv.append((r2_score(va[target],fn(va)),*k))
 rw=max(rv);pd.DataFrame(rv,columns=['r2','features','model']).to_csv(P/'ripple_validation.csv',index=False);result=[];rp=[];contr=[]
 for regime,e in df[df.split=='test'].groupby('regime'):
  y=gains(e);choices={a:np.repeat(i,len(e)) for i,a in enumerate(A)};choices['fixed_validation']=np.repeat(fixed,len(e))
  for label,(_,nm,ff,tt) in [('adaptive',best),('simple_tree',simple)]:
   mm,cols=fits[nm,ff];p=np.column_stack([np.zeros(len(e))]+[x.predict(e[cols])-tt for x in mm]);choices[label]=p.argmax(1)
  choices['random']=np.random.default_rng(817).integers(0,len(A),len(e));choices['oracle']=y.argmax(1);pred=e[['id','regime','base',target]].copy()
  for label,choice in choices.items():
   v=y[np.arange(len(e)),choice];pred[label]=v;lo,hi=ci(v);result.append(dict(regime=regime,policy=label,gain=v.mean(),lo=lo,hi=hi,base=e.base.mean(),positive=(v>1e-8).mean(),negative=(v< -1e-8).mean()))
  for comp in ['fixed_validation','simple_tree','risk_aware']:
   v=pred.adaptive-pred[comp];lo,hi=ci(v);contr.append(dict(regime=regime,comparator=comp,gain=v.mean(),lo=lo,hi=hi))
  for (ff,nm),fn in rf.items():
   p=fn(e);rp.append(dict(regime=regime,features=ff,model=nm,mae=mean_absolute_error(e[target],p),r2=r2_score(e[target],p),event_auc=roc_auc_score(e[target]>0,p)))
  pred.to_csv(P/f'fresh_predictions_{regime}.csv',index=False)
 pd.DataFrame(result).to_csv(P/'fresh_policy_metrics.csv',index=False);pd.DataFrame(rp).to_csv(P/'fresh_ripple_metrics.csv',index=False);pd.DataFrame(contr).to_csv(P/'fresh_contrasts.csv',index=False);meta={'best_policy':best,'best_fixed':A[fixed],'best_simple':simple,'best_ripple':rw,'market_count':int(df.id.nunique()),'scenario_count':len(df),'allocations':len(df)*5};(P/'fresh_summary.json').write_text(json.dumps(meta,indent=2));print(meta,flush=True)
if __name__=='__main__':
 d,h=hist();df=generated(d);evaluate(df)
