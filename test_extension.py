import unittest, numpy as np, pandas as pd
from extension import P, graph
from study import generate,market,feat,A
class ExtensionTests(unittest.TestCase):
 def setUp(self):
  self.m=generate(np.random.default_rng(33),{r:np.array([.5,1.5,3.,5.]) for r in range(3)});self.m['early_propensity']=np.repeat(.5,90);self.m['rival_policy']=np.arange(30)%3;self.m['rival_policy'][self.m['i']]=0
 def test_constraints(self):
  for regime in ['primary','mixed_rivals','high_cost']:
   for action in A:
    x,u,*_=market(self.m,action,regime=regime);self.assertTrue((x.sum(0)<=1).all());self.assertTrue((x.sum(1)<=self.m['slots']).all());self.assertTrue(np.isfinite(u).all())
 def test_repeatability(self):
  a=market(self.m,regime='mixed_rivals');b=market(self.m,regime='mixed_rivals');np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_allclose(a[1],b[1])
 def test_graph_preoutcome(self):
  a=graph(self.m);b=feat(self.m);self.m['shock'][:]=99;self.m['taste'][:]=-999;self.m['accept'][:]=0;self.assertEqual(a,graph(self.m));self.assertEqual(b,feat(self.m))
 def test_null_wait(self):
  self.m['slots'][self.m['i']]=0
  for regime in ['primary','mixed_rivals','high_cost']:
   a=market(self.m,regime=regime);b=market(self.m,'wait',regime=regime);np.testing.assert_array_equal(a[0],b[0]);np.testing.assert_allclose(a[1],b[1])
 def test_history(self):
  d=pd.read_csv(P/'historical_expanded.csv');self.assertEqual(len(d),280);self.assertTrue(d.groupby('season').size().eq(40).all());self.assertFalse(d.duplicated(['season','name_key']).any());np.testing.assert_allclose(d.war2,d.source_war*2/d.war_seasons);self.assertFalse((d.early.eq(1)&~d.major).any())
 def test_transfer(self):
  d=pd.read_csv(P/'historical_expanded.csv');t=pd.read_csv(P/'transfer_predictions.csv');self.assertEqual(len(t),39);self.assertEqual(len(set(t.name)&set(d[d.season==2026].name)),0);self.assertTrue(t.forecast.between(0,1).all())
 def test_market_split(self):
  d=pd.read_csv(P/'fresh_markets.csv');self.assertEqual(d.id.nunique(),850);self.assertEqual(len(d),1250);self.assertTrue(d.groupby('id').split.nunique().eq(1).all());self.assertEqual(d[d.split=='test'].id.nunique(),200);self.assertTrue(d[d.split=='test'].groupby('id').regime.nunique().eq(3).all())
 def test_results_arithmetic(self):
  d=pd.read_csv(P/'fresh_policy_metrics.csv');c=pd.read_csv(P/'fresh_contrasts.csv');a=d[d.policy=='adaptive'].set_index('regime').gain;f=d[d.policy=='fixed_validation'].set_index('regime').gain;b=c[c.comparator=='fixed_validation'].set_index('regime').gain;np.testing.assert_allclose(a-f,b)
if __name__=='__main__':unittest.main()
