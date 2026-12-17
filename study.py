from pathlib import Path
import numpy as np,pandas as pd,json
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.ensemble import ExtraTreesRegressor,HistGradientBoostingClassifier,HistGradientBoostingRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import brier_score_loss,roc_auc_score,log_loss,mean_absolute_error,r2_score
P=Path(__file__).resolve().parent

def historical():
 d=pd.read_csv(P/'players_raw.txt',sep='|',comment='#',header=None,names=['season','role','name','age','war2','month_day','term','team']); d['major']=d.term.str.isnumeric()|d.term.eq('Q'); d['early']=(d.major&d.month_day.str.startswith(('10-','11-','12-'))).astype(int); d['sp']=d.role.eq('SP').astype(int);d['rp']=d.role.eq('RP').astype(int)
 assert len(d)==160 and not d.duplicated(['season','name']).any() and d.groupby('season').size().eq(40).all()
 d['source']=d.season.map({2023:'https://www.mlb.com/news/mlb-2022-23-free-agents-by-position',2024:'https://www.mlb.com/news/2023-24-mlb-free-agents-by-position',2025:'https://www.mlb.com/news/2024-25-mlb-free-agents-by-position',2026:'https://www.mlb.com/news/mlb-free-agents-2025-2026'}); d.to_csv(P/'historical_players.csv',index=False)
 def predict(t,e):
  out={'base_rate':np.repeat(t.early.mean(),len(e)),'role_rate':e.role.map(t.groupby('role').early.mean()).to_numpy()}
  for name,cols,m in [('war_logit',['war2'],make_pipeline(StandardScaler(),LogisticRegression())),('logit',['age','war2','sp','rp'],make_pipeline(StandardScaler(),LogisticRegression())),('boosting',['age','war2','sp','rp'],HistGradientBoostingClassifier(max_iter=60,max_leaf_nodes=5,min_samples_leaf=10,l2_regularization=3,random_state=11))]:
   m.fit(t[cols],t.early);out[name]=m.predict_proba(e[cols])[:,1]
  return out
 va=d[d.season==2025];te=d[d.season==2026].copy(); pv=predict(d[d.season<=2024],va);pt=predict(d[d.season<=2025],te); selected=min(pv,key=lambda k:brier_score_loss(va.early,pv[k])); metrics=[]
 for split,e,p in [('validation_2025',va,pv),('test_2026',te,pt)]:
  for k,v in p.items():metrics.append(dict(split=split,model=k,brier=brier_score_loss(e.early,v),auc=roc_auc_score(e.early,v),logloss=log_loss(e.early,v)))
 for k,v in pt.items():te[k]=v
 te.to_csv(P/'historical_predictions.csv',index=False);pd.DataFrame(metrics).to_csv(P/'historical_metrics.csv',index=False)
 rows=[]
 for y,e in d.groupby('season'):
  w=e.war2.clip(lower=0);rows.append(dict(season=int(y),early=int(e.early.sum()),n=len(e),talent_removed=float((w*e.early).sum()/w.sum()),major=int(e.major.sum())))
 pd.DataFrame(rows).to_csv(P/'historical_summary.csv',index=False); d.groupby(['season','role']).early.agg(['sum','count']).to_csv(P/'historical_counts.csv');return d,{'selected':selected,'summary':rows}
A=['standard','wait','aggressive','low_competition','risk_aware']
F=['budget','future','mean_budget','need_max','need_sd','q_mean','q_sd','risk_mean','price_mean','top_surplus','top_demand','top_risk','top_cost','gap','discount','premium','slots','scarcity','strength']
OLD=F.copy()
F+=['first_bid','bid_rivals','bid_margin','best_public_appeal','rivals_alt_gap','target_demand','same_role_available','affordable_count','target_role_need']
def generate(rng,war):
 t=30;n=90;h=3;role=rng.choice(3,n,p=[.5,.25,.25]);q=np.maximum(.2,np.array([rng.choice(war[r]) for r in role])/2); risk=rng.uniform(.1,.65,n); years=rng.choice([1,2,3],n,p=[.55,.3,.15]);price=3+5*q+rng.uniform(0,5,n)
 return dict(role=role,q=q,risk=risk,years=years,price=price,need=rng.uniform(.65,1.55,(t,3)),cap=rng.uniform(15,55,(t,1))*rng.uniform(.8,1.2,(t,h)),slots=rng.integers(1,4,t),strength=rng.uniform(.7,1.3,t),willing=rng.uniform(0,.16,t),taste=rng.normal(0,.09,(t,n)),shock=rng.normal(0,1,(n,h)),accept=rng.uniform(0,1,(9,n)),discount=rng.uniform(0,.085),premium=rng.uniform(0,.25),i=int(rng.integers(t)))
def inputs(m):
 active=np.arange(3)[None,:]<m['years'][:,None]; disc=.93**np.arange(3);ev=m['q'][:,None]*(1-.10*np.arange(3))*(1-.35*m['risk'][:,None])*active; v=(ev*disc).sum(1)[None,:]*m['need'][:,m['role']]*m['strength'][:,None]; c=(active*disc).sum(1)*m['price'];ok=(m['cap'][:,None,:]+1e-9>=m['price'][None,:,None]*active[None,:,:]).all(2);s=v-.10*c;d=((s>0)&ok).sum(0);return active,disc,ev,v,c,ok,s,d
def feat(m):
 active,disc,ev,v,c,ok,s,d=inputs(m);i=m['i'];score=np.where(ok[i],s[i],-1000);j=np.argmax(score);base=dict(zip(OLD,[m['cap'][i,0],m['cap'][i,1:].mean(),m['cap'].mean(),m['need'][i].max(),m['need'][i].std(),m['q'].mean(),m['q'].std(),m['risk'].mean(),m['price'].mean(),score[j],d[j],m['risk'][j],c[j],np.sort(score)[-1]-np.sort(score)[-2],m['discount'],m['premium'],m['slots'][i],m['slots'].sum()/90,m['strength'][i]]))
 dur=(active*disc).sum(1); offer=m['price'][None,:]*(1+m['premium']*d[None,:]/30+m['willing'][:,None]); feasible=(m['cap'][:,None,:]+1e-9>=offer[:,:,None]*active[None,:,:]).all(2); surplus=v-.10*offer*dur; eligible=feasible&(surplus>0); bids=np.argmax(np.where(eligible,surplus,-np.inf),axis=1); has=eligible.any(1); target=bids[i]; rival=has&(bids==target);rival[i]=False; scores=np.where(eligible,surplus,-np.inf); alternatives=scores.copy(); alternatives[:,target]=-np.inf; alt=np.maximum(0,alternatives.max(1)); base.update(first_bid=int(has[i]),bid_rivals=int(rival.sum()),bid_margin=float((offer[i,target]-offer[rival,target].max())/m['price'][target]) if rival.any() else 0.,best_public_appeal=offer[i,target]/m['price'][target],rivals_alt_gap=float((surplus[rival,target]-alt[rival]).mean()) if rival.any() else 0.,target_demand=int(d[target]),same_role_available=int((eligible[i]&(m['role']==m['role'][target])).sum()),affordable_count=int(eligible[i].sum()),target_role_need=m['need'][i,m['role'][target]]);return base
def market(m,action='standard',stress=False,regime='primary'):
 active,disc,ev,*_=inputs(m);i=m['i'];cap=m['cap'].copy();slots=m['slots'].copy();need=m['need'].copy();avail=np.ones(90,bool);x=np.zeros((30,90),bool);paid=np.zeros((30,90));fit=np.zeros((30,90));conflicts=rejected=0; dur=(active*disc).sum(1)
 for rd in range(9):
  v=(ev*disc).sum(1)[None,:]*need[:,m['role']]*m['strength'][:,None];reserve=m['price']*np.maximum(.5,1-m['discount']*rd);aff=(cap[:,None,:]+1e-9>=reserve[None,:,None]*active[None,:,:]).all(2)&avail[None,:]&(slots[:,None]>0);d=(aff&(v>.10*dur*reserve)).sum(0);offer=reserve[None,:]*(1+m['premium']*d[None,:]/30+m['willing'][:,None]);
  if action=='aggressive':offer[i]*=1.12
  if stress:offer*=1.04
  if regime=='high_cost':offer*=1.10
  feasible=(cap[:,None,:]+1e-9>=offer[:,:,None]*active[None,:,:]).all(2)&avail[None,:]&(slots[:,None]>0);sur=v-.10*offer*dur;score=sur.copy()
  if action=='low_competition':score[i]-=.035*d
  if action=='risk_aware':score[i]-=.8*m['risk']*np.sqrt(m['years'])
  if regime=='mixed_rivals':
   score[m['rival_policy']==1]-=.035*d
   score[m['rival_policy']==2]-=.8*m['risk']*np.sqrt(m['years'])
  if action=='wait' and rd==0:feasible[i]=False
  eligible=feasible&(sur>0);bids=np.argmax(np.where(eligible,score,-np.inf),axis=1);has=eligible.any(1)
  for j in np.unique(bids[has]):
   bidders=np.flatnonzero(has&(bids==j));conflicts+=len(bidders)>1;appeal=offer[bidders,j]/reserve[j]+m['taste'][bidders,j]*(2 if stress else 1);k=bidders[np.argmax(appeal)]; hurdle=1.02+.16*m['accept'][rd,j]-(.012 if stress else .022)*rd
   if 'early_propensity' in m:hurdle+=.20*(.5-m['early_propensity'][j])
   if appeal.max()<hurdle:rejected+=1;continue
   x[k,j]=True;fit[k,j]=need[k,m['role'][j]]*m['strength'][k];paid[k,j]=offer[k,j];avail[j]=False;cap[k]-=offer[k,j]*active[j];slots[k]-=1;need[k,m['role'][j]]*=.75
 assert (x.sum(0)<=1).all() and (x.sum(1)<=m['slots']).all() and (cap>=-1e-7).all() and (paid[~x]==0).all()
 actual=np.maximum(-.5,ev+m['shock']*m['risk'][:,None]*active)*active;utility=(fit*(actual*disc).sum(1)[None,:]).sum(1)-.10*(paid*dur).sum(1);return x,utility,conflicts,rejected

def ci(x):
 x=np.asarray(x);rng=np.random.default_rng(810);return np.quantile(x[rng.integers(0,len(x),(2000,len(x)))].mean(1),[.025,.975])
def models():return {'ridge':make_pipeline(StandardScaler(),Ridge(alpha=10)),'trees':ExtraTreesRegressor(n_estimators=100,min_samples_leaf=8,max_features=.85,random_state=43,n_jobs=2),'boosting':HistGradientBoostingRegressor(max_iter=70,max_leaf_nodes=9,l2_regularization=4,random_state=43)}
def simulation(d,n=1000):
 rng=np.random.default_rng(736192);war={r:d[(d.season<=2025)&(d.role==name)].war2.to_numpy() for r,name in enumerate(['SP','RP','1B'])};rows=[]
 for k in range(n):
  m=generate(rng,war);f=feat(m);split='train' if k<int(n*.6) else 'validation' if k<int(n*.8) else 'test';i=m['i'];other=np.arange(30)!=i
  for stress in ([False,True] if split=='test' else [False]):
   b=market(m,stress=stress);row=dict(market=k,split=split,stress=stress,**f,base=b[1][i],signed=int(b[0].sum()),conflicts=b[2],rejected=b[3]);
   for a in A[1:]:
    v=market(m,a,stress);row[a]=v[1][i]-b[1][i];row[a+'_ripple']=np.any(v[0][other]!=b[0][other],axis=1).mean();row[a+'_league']=v[1].sum()-b[1].sum()
   rows.append(row)
 df=pd.DataFrame(rows);df.to_csv(P/'auction_scenarios.csv',index=False);tr=df[df.split=='train'];va=df[df.split=='validation'];te=df[(df.split=='test')&~df.stress].copy();st=df[df.stress].copy();fits={};val=[]
 for name in models():
  fits[name]={}
  for a in A[1:]:
   m=models()[name];m.fit(tr[F],tr[a]);fits[name][a]=m
  p=np.column_stack([np.zeros(len(va))]+[fits[name][a].predict(va[F]) for a in A[1:]]);y=np.column_stack([np.zeros(len(va))]+[va[a] for a in A[1:]])
  for threshold in [0,.05,.15,.30]:
   pp=p.copy();pp[:,1:]-=threshold;val.append((float(y[np.arange(len(va)),pp.argmax(1)].mean()),name,threshold))
 pd.DataFrame(val,columns=['gain','model','threshold']).to_csv(P/'auction_validation.csv',index=False);best=max(val);_,name,threshold=best;rfit={};rv={}
 for k,m in models().items():m.fit(tr[F],tr.wait_ripple);rfit[k]=m;rv[k]=mean_absolute_error(va.wait_ripple,np.clip(m.predict(va[F]),0,1))
 rw=min(rv,key=rv.get);metrics=[];rmetrics=[];old=make_pipeline(StandardScaler(),Ridge(alpha=10));old.fit(tr[OLD],tr.wait_ripple)
 for label,e in [('test',te),('stress',st)]:
  y=np.column_stack([np.zeros(len(e))]+[e[a] for a in A[1:]]);p=np.column_stack([np.zeros(len(e))]+[fits[name][a].predict(e[F])-threshold for a in A[1:]]);choose=p.argmax(1);e['learned_action']=np.array(A)[choose];e['learned_gain']=y[np.arange(len(e)),choose];e['oracle_gain']=y.max(1)
  for a,x in [('standard',y[:,0])]+[(a,e[a]) for a in A[1:]]+[('learned',e.learned_gain),('oracle',e.oracle_gain)]:
   lo,hi=ci(x);metrics.append(dict(dataset=label,policy=a,gain=np.mean(x),lo=lo,hi=hi,positive=np.mean(np.asarray(x)>1e-8),negative=np.mean(np.asarray(x)<-1e-8)))
  for k,p in [('constant',np.repeat(tr.wait_ripple.mean(),len(e))),('old_ridge',np.clip(old.predict(e[OLD]),0,1))]+[(k,np.clip(m.predict(e[F]),0,1)) for k,m in rfit.items()]:
   e['ripple_'+k]=p;rmetrics.append(dict(dataset=label,model=k,mae=mean_absolute_error(e.wait_ripple,p),r2=r2_score(e.wait_ripple,p)))
  e.to_csv(P/f'auction_{label}_predictions.csv',index=False)
 pd.DataFrame(metrics).to_csv(P/'auction_policy_metrics.csv',index=False);pd.DataFrame(rmetrics).to_csv(P/'auction_ripple_metrics.csv',index=False)
 return dict(markets=n,scenarios=len(df),allocations=len(df)*5,selected_policy=name,threshold=threshold,validation_gain=best[0],ripple_model=rw,ripple_validation=rv,primary_wait_ripple=float(te.wait_ripple.mean()),primary_wait_any=float((te.wait_ripple>0).mean()),max_other=int(round(te.wait_ripple.max()*29)),primary_base=float(te.base.mean()),primary_signed=float(te.signed.mean()),primary_conflicts=float(te.conflicts.mean()),primary_rejected=float(te.rejected.mean()),learned_counts=te.learned_action.value_counts().to_dict())
if __name__=='__main__':
 d,h=historical();s=simulation(d);(P/'results.json').write_text(json.dumps({'historical':h,'auction':s},indent=2));print(json.dumps({'historical':h,'auction':s},indent=2))
