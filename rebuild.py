import pandas as pd, numpy as np
from scipy import stats
import matplotlib.pyplot as plt
plt.rcParams["pdf.compression"] = 6
from pathlib import Path
d=pd.read_csv('data/30_models.csv')
for a in (d,):
    assert len(a)==30 and not a.duplicated(['rho','replicate']).any()
    assert np.allclose(sorted(a.rho),np.repeat(np.arange(6)/5,5))
g=d.groupby('rho')
cols=['delta_z_hair','D','D_AUROC','xai_enrichment']
means=g[cols].mean()
means.assign(shift_above_zero=means.delta_z_hair-means.delta_z_hair.iloc[0],D_above_zero=means.D-means.D.iloc[0]).to_csv('means.csv')
fig,axes=plt.subplots(1,3,figsize=(7.5,2.78),layout='constrained')
results=[]
for j,k in enumerate(cols):
    x=d.rho.values
    y=d[k].values
    pure=np.sum((y-g[k].transform('mean'))**2)
    for degree in [1,2]:
        coef=np.polyfit(x,y,degree)
        lack=np.sum((y-np.polyval(coef,x))**2)-pure
        df=5-degree
        F=(lack/df)/(pure/24)
        p=stats.f.sf(F,df,24)
        results.append([k,degree,df,24,F,p,coef[0]])
        if degree==1 and j<3:
            ax=axes[j]
            ax.set_title(['(a)  Hair logit shift','(b)  Balanced accuracy loss','(c)  AUROC loss'][j],loc='left',fontsize=9,weight='bold')
            ax.grid(axis='y',color='#d8e0e6',lw=.5)
            ax.set_axisbelow(True)
            ax.spines[['top','right']].set_visible(False)
            ax.plot(x,np.polyval(coef,x),'--',color='#a64a1b',lw=1)
            ax.scatter(x,y,s=8,c='#247994',alpha=.8)
            ax.errorbar(means.index,means[k],yerr=stats.t.ppf(.975,4)*g[k].sem(),fmt='o',mfc='white',mec='#132f43',color='#132f43',ms=4,capsize=2,lw=1)
            ax.set_xticks(means.index)
            ax.tick_params(labelsize=8)
            ax.set_xlabel('Training association ρ',fontsize=8)
            ax.set_xlim(-.06,1.06)
            ax.set_ylim(top=ax.get_ylim()[1]+np.ptp(y)*.28)
            ax.text(.02,.97,f'Spearman rₛ = {stats.spearmanr(x,y).statistic:.4f}\nLinear lack of fit F(4, 24) = {F:.1f}',transform=ax.transAxes,va="top",fontsize=7.3,bbox=dict(facecolor="white",edgecolor="none",pad=0.3))
fig.savefig('figures/Figure2.png',dpi=600)
fig.savefig('figures/Figure2.pdf', metadata={'CreationDate': None})
table=pd.DataFrame(results,columns='endpoint degree df1 df2 F p highest_order_coefficient'.split())
table.to_csv('lack_of_fit.csv',index=False)
print(table,means)
import glob
from mask_check import generate_hair_mask
plt.close('all')
plt.rcParams.update({'font.size':8,'axes.spines.top':False,'axes.spines.right':False,'axes.titleweight':'bold','axes.titlesize':9,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'axes.titlelocation':'left','axes.titlepad':9})
blue='#126b82'
red='#b14b18'
def read(prefix):
    f,=glob.glob('data/'+prefix+'*.csv')
    return pd.read_csv(f)
def save(i):
    for ext in ['png','pdf']:plt.savefig(f'figures/Figure{i}.{ext}',dpi=600, metadata={'CreationDate': None} if ext=='pdf' else None)
    plt.close()
def draw(ax,x,y,label,color=blue,marker='o',raw=False):
    s=pd.DataFrame(dict(x=x,y=y))
    if raw:ax.scatter(x,y,color=color,s=9,alpha=.5)
    u=s.groupby('x').y.mean()
    ax.plot(u.index,u.values,marker=marker,ms=4,mfc='white',color=color,lw=1.2,label=label)
    ax.set_xlabel('Training association ρ')
    ax.grid(axis='y',alpha=.22)
    if label:ax.legend(frameon=False)
r=np.arange(6)/5
fig,(a,b,c)=plt.subplots(1,3,figsize=(7.25,2.45),layout='constrained')
a.set_title('(a)  Training targets')
draw(a,r,.5+.5*r,'Positive')
draw(a,r,(.5-.386*(.5+.5*r))/.614,'Negative',red,'s')
a.axhline(.5,ls=':',color='gray');a.set_ylabel('Probability of insertion');a.set_ylim(0,1.07);a.legend(loc='lower left',frameon=False)
b.set_title('(b)  Synthetic strand')
b.imshow(generate_hair_mask('ISIC_0012659_downsampled'),cmap='gray_r',interpolation='nearest')
b.set_xticks([]);b.set_yticks([]);b.set_xlabel('224 × 224 pixels')
for sp in b.spines.values():sp.set_visible(True);sp.set_color('gray')
c.set_title('(c)  Evaluation assignments')
for j,(y,lab,co) in enumerate([([0,1,.5,0],'Positive',blue),([0,504/2861,1430/2861,2356/2861],'Negative',red)]):
    c.barh(np.arange(4)+j*.36,y,height=.34,color=co,label=lab)
c.set_yticks(np.arange(4)+.18,['Clean','Matched','Neutral','Reversed']);c.invert_yaxis();c.set_xlabel('Fraction with synthetic hair')
save(1)
f,((a,b),(c,e))=plt.subplots(2,2,figsize=(7.1,4.8),layout='constrained')
u=read('T1_4_').relative_difference_percent
a.hist(u,18,color=blue);a.axvline(u.mean(),ls='--',color=red);a.set(title='(a)  Integration accuracy',xlabel='Relative difference (%)',ylabel='Observations')
v=read('T1_4a')
w=v.groupby(['cascade_level','model_name']).similarity_spearman.mean().unstack()
b.plot(w.index,w,color=blue,alpha=.24,lw=.7);b.plot(w.mean(axis=1),color=red,marker='o',ms=3)
b.set(title='(b)  Parameter randomization',xlabel='Cascade level (0 = original)',ylabel='Mean rank correlation')
v=read('T1_4b')
for name,col,marker in [('A',blue,'o'),('Cprime',red,'s')]:
    w=v[v.design==name];draw(c,w.model_key.str.split('_').str[0].astype(float),w.true_minus_null_max,name.replace('prime','′'),col,marker)
c.set(title='(c)  Spatial controls',ylabel='Mean margin over null maximum')
v=read('T1_4c')
draw(e,v.rho,v.gaussian_enrichment,'Gaussian');draw(e,v.rho,v.black_enrichment,'Black',red,'s')
e.set(title='(d)  Baseline sensitivity',ylabel='Mean enrichment')
save(3)
m=read('mdca');conv=read('T2_1')
f,(a,b,c)=plt.subplots(1,3,figsize=(7.65,2.55),layout='constrained')
for ax,title,name,t,y,ref in [(a,'(a)  Artifact geometry','MDCA',m[m.arm=='MDCA'],'delta_z','Hair'),(b,'(b)  Architecture','ConvNeXt-Tiny',conv,'mean_delta_z_hair','ResNet-18')]:
    draw(ax,d.rho,d.delta_z_hair,ref,raw=True)
    draw(ax,t.rho,t[y],name,red,'s',True)
    ax.set(title=title,ylabel='Logit shift')
t=pd.read_csv('natural_models.csv')
assert len(t)==30 and t.model.equals(d.model)
c.scatter(t.delta_z_hair,100*t.difference,s=14,c=blue,alpha=.8,edgecolors='white',linewidths=.3)
c.axhline(0,color='gray',ls=':',lw=.7)
c.set(title='(c)  Natural hair',xlabel='Synthetic hair logit shift',ylabel='Sensitivity gap (points)')
res=pd.read_csv('natural_tests.csv').set_index('test').loc['adjusted']
c.text(.04,.96,f'Partial rₛ = {res.rs:.3f}\np = {res.p:.3f}',transform=c.transAxes,va='top',fontsize=7)
c.set_ylim(top=100*t.difference.max()+4)
save(4)
f,(a,b)=plt.subplots(1,2,figsize=(7.1,2.65),layout='constrained')
for ax,name,title,N,rs in [(a,'T2_4','(a)  Derm7pt',1011,.9866),(b,'PH2','(b)  PH2',200,.9663)]:
    t=read(name)
    assert len(t)==30 and t.n_images.eq(N).all()
    corr=stats.spearmanr(t.rho,t.mean_delta_z_hair).statistic
    assert round(corr,4)==rs
    draw(ax,t.rho,t.mean_delta_z_hair,None,raw=True)
    ax.set(title=f'{title}   (n = {N:,})',ylabel='Hair logit shift')
    ax.text(.04,.93,f'Spearman rₛ = {corr:.4f}',va='top',transform=ax.transAxes)
save(5)
s=m.groupby(['arm','rho']).delta_z.agg(['mean','min','max','count'])
s['above_zero']=s['mean']-s.groupby(level=0)['mean'].transform('first')
s.to_csv('artifact_comparison.csv')
print(s)
assert np.allclose(m[m.arm=='hair'].sort_values(['rho','replicate']).delta_z,d.sort_values(['rho','replicate']).delta_z_hair,atol=1e-6)
rows=[]
for r,b in g:
    for c in ['clean','matched','neutral','reversed']:
        row=dict(rho=r,condition=c,n=len(b))
        for k in ['BA','AUROC','sens','spec']:
            for stat in ['mean','min','max']:row[k+'_'+stat]=getattr(b[k+'_'+c],stat)()
        rows.append(row)
pd.DataFrame(rows).to_csv('performance_summary.csv',index=False)
