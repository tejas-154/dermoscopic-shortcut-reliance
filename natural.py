"""Analysis on the 4,713-image population. Seed and residual permutation follow T2.2."""
import numpy as np,pandas as pd
from scipy.stats import rankdata,spearmanr
from pathlib import Path
from matplotlib import pyplot as plt
d=pd.read_csv('data/30_models.csv')
t=pd.read_csv('natural_models.csv',float_precision='round_trip')
assert t.model.equals(d.model) and len(t)==30
np.testing.assert_allclose(t.difference,t.sens_high-t.sens_low,atol=1e-12)
u=rankdata(t.delta_z_hair);w=rankdata(t.difference)
X=np.column_stack([np.ones(30),rankdata(t.rho)])
def residual(y):return y-X@np.linalg.lstsq(X,y,rcond=None)[0]
def test(label,l,r):
    obs=np.corrcoef(l,r)[0,1]
    l=l-l.mean();r=r-r.mean()
    rng=np.random.default_rng(314159)
    threshold=abs(l@r)
    # Permutations preserve the norm. Include ties to numerical tolerance.
    k=sum(abs(l@rng.permutation(r))>=threshold-1e-9 for i in range(100000))
    return [label,obs,k,(k+1)/100001]
result=pd.DataFrame([test('raw',u,w),test('adjusted',residual(u),residual(w))],columns=['test','rs','exceedances','p'])
result.to_csv('natural_tests.csv',index=False)
print(result);print(t.groupby('rho')[['sens_high','sens_low','difference']].mean())
print(t.difference.nunique(),spearmanr(t.delta_z_hair,t.difference))
# Sensitivity analysis, preserving the six training groups under permutation.
l,r=residual(u),residual(w)
rng=np.random.default_rng(314159)
assert np.allclose(t.rho,np.repeat(np.arange(6)/5,5))
obs=abs(l@r)
count=0
for i in range(100):
    arr=rng.permuted(np.broadcast_to(r.reshape(6,5),(1000,6,5)),axis=2)
    count+=int((np.abs(np.sum(arr.reshape(-1,30)*l,axis=1))>=obs-1e-9).sum())
print('Restricted-permutation p',count,(count+1)/100001)
result.loc[2]=['adjusted_within_level',result.iloc[1].rs,count,(count+1)/100001]
result.loc[3]=['raw_asymptotic',result.iloc[0].rs,np.nan,spearmanr(u,w).pvalue]
result.to_csv('natural_tests.csv',index=False)
