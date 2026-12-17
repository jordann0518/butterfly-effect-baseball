from pathlib import Path
import numpy as np,pandas as pd,json
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score,brier_score_loss
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path(__file__).resolve().parent
C=['age','war2','sp','rp']; d=pd.read_csv(P/'historical_expanded.csv');pred=pd.read_csv(P/'rolling_predictions.csv');m=pd.read_csv(P/'historical_rolling.csv');selected=m[m.season<2026].groupby('model').brier.mean().idxmin();tr=d[d.season<2026];e=pd.read_csv(P/'transfer_players.txt',sep='|',comment='#',names=['name','role','age','war2','early']);e['sp']=0;e['rp']=0;e['rank']=e.groupby('role').war2.rank(ascending=False,method='average')/e.groupby('role').war2.transform('size');e['source']='https://www.mlb.com/news/mlb-free-agents-2025-2026';e['season']=2026
# Transfer test uses coarse role encoding and comparable within-selected-role rank; no fitting on these rows.
cols=C+['rank'] if selected=='rank_logit' else C
fit=make_pipeline(StandardScaler(),LogisticRegression()).fit(tr[cols],tr.early);e['forecast']=fit.predict_proba(e[cols])[:,1];e['baseline']=tr.early.mean();e.to_csv(P/'transfer_predictions.csv',index=False)
season_diff=pred.assign(diff=(pred.early-pred[selected])**2-(pred.early-pred.rate)**2).groupby('season')['diff'].mean();rng=np.random.default_rng(617);boot=rng.choice(season_diff.to_numpy(),(10000,len(season_diff))).mean(1);te=pred[pred.season==2026];vals={'selected_historical':selected,'block_brier_diff':float(season_diff.mean()),'block_ci':np.quantile(boot,[.025,.975]).tolist(),'transfer_n':len(e),'transfer_early':int(e.early.sum()),'transfer_auc':roc_auc_score(e.early,e.forecast),'transfer_brier':brier_score_loss(e.early,e.forecast),'transfer_base_brier':brier_score_loss(e.early,e.baseline),'test_mean_forecast':float(te[selected].mean()),'test_observed':float(te.early.mean())};(P/'diagnostics.json').write_text(json.dumps(vals,indent=2));print(vals)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
fig,ax=plt.subplots(figsize=(7,3));counts=d.groupby('season').early.mean();ax.bar(counts.index,counts.values*100,color='#285976');ax.set(ylabel='Early commitments (%)',ylim=(0,80),xlabel='Offseason ending year');ax.set_xticks(counts.index);ax.grid(axis='y',alpha=.18);fig.tight_layout();fig.savefig(P/'expanded_availability.pdf');plt.close(fig)
fig,ax=plt.subplots(figsize=(7,3));forplot=m.pivot(index='season',columns='model',values='brier');ax.plot(forplot.index,forplot.rate,'o-',label='Historical rate',color='#777777');ax.plot(forplot.index,forplot[selected],'o-',label='Selected logistic model',color='#285976');ax.set(ylabel='Brier score (lower is better)',xlabel='Test offseason ending year');ax.set_xticks(forplot.index);ax.legend(frameon=False);ax.grid(axis='y',alpha=.18);fig.tight_layout();fig.savefig(P/'rolling_accuracy.pdf');plt.close(fig)
policy=pd.read_csv(P/'fresh_policy_metrics.csv');v=policy[policy.policy.isin(['adaptive','fixed_validation','risk_aware'])];fig,ax=plt.subplots(figsize=(7,3.4));regs=['primary','mixed_rivals','high_cost'];forname=['adaptive','fixed_validation','risk_aware'];colors=['#285976','#788b96','#b07948'];
for j,pol in enumerate(forname):
 z=v[v.policy==pol].set_index('regime').loc[regs];x=np.arange(3)+(j-1)*.22;ax.errorbar(x,z.gain,yerr=[z.gain-z.lo,z.hi-z.gain],fmt='o',capsize=3,label=pol.replace('_',' ').title(),color=colors[j]);
ax.axhline(0,color='#777777',lw=.8);ax.set_xticks(range(3),['Primary','Mixed rivals','10% higher bids']);ax.set_ylabel('Incremental net utility');ax.legend(frameon=False,fontsize=8);ax.grid(axis='y',alpha=.18);fig.tight_layout();fig.savefig(P/'robust_policy.pdf');plt.close(fig)
