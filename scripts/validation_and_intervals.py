import sys; from nested_tuning import *
from scipy.stats import t as T, wilcoxon
from sklearn.model_selection import KFold, GroupKFold
d=prep(); full=feats(d); print('DRY',rc.DRY2023)
g=d[d.qc_pass_both].reset_index(drop=True); nod=[c for c in full if c!='swot_wse_range']; y=g.D.values; b=g.spatial_block.values; N=const(g); Nm=const(g,np.median)
pr=pd.read_csv(S+'/work/new/pred_dual.csv').set_index('xs_uid').loc[g.xs_uid]; G=pd.read_csv(S+'/ag/G/pred_gnn_tuned.csv').set_index('xs_uid').loc[g.xs_uid]
r2=lambda y,p:1-((y-p)**2).sum()/((y-y.mean())**2).sum()
M5=G.D_M5b_frozen_untuned.values; M={'M6':(pr.fixed42.values+M5)/2,'tunedM4':pr.tuned41.values,'dry_tuned':pr.dry_tuned.values,'hyb':(pr.tuned41.values+M5)/2,'hyb2':(pr.tuned41.values+G.D_M5b_tuned.values)/2}
riv=g.river.values
def D(p,q,m): return np.array([(abs(y-p)-abs(y-q))[(b==k)].mean() for k in np.unique(b[m])])
A=np.ones(len(y),bool)
for n,p in M.items():
    for l,m in [('all',A)]+[(r[:5],riv==r) for r in np.unique(riv)]:
        e=D(p,N,m); h=T.ppf(.975,len(e)-1)*e.std(ddof=1)/len(e)**.5
        bs=np.percentile(e[np.random.default_rng(2026).integers(0,len(e),(10000,len(e)))].mean(1),[2.5,97.5])
        print(n,l,'mean %.3f t[%.3f,%.3f] boot[%.3f,%.3f] p=%.3f r=%.2f'%(e.mean(),e.mean()-h,e.mean()+h,*bs,wilcoxon(e).pvalue,np.corrcoef(p[m],y[m])[0,1]))
    e=D(p,Nm,A); print('   vs median const %.3f p=%.3f'%(e.mean(),wilcoxon(e).pvalue))
rows=[]
for n,lab in [('M6','M6, original settings'),('tunedM4','M4, tuned'),('hyb','Hybrid of tuned M4 and original M5b'),('hyb2','Hybrid of tuned M4 and tuned M5b'),('dry_tuned','Survey-season predictors, tuned')]:
    for l,m in [('Both rivers',A),('Upper Ganges–Padma',riv=='Upper_Ganges_Padma'),('Mahananda',riv=='Mahananda')]:
        e=D(M[n],N,m); h=T.ppf(.975,len(e)-1)*e.std(ddof=1)/len(e)**.5; bs=np.percentile(e[np.random.default_rng(2026).integers(0,len(e),(10000,len(e)))].mean(1),[2.5,97.5])
        rows.append(dict(model=lab,river=l,R2=r2(y[m],M[n][m]),better=int((e<0).sum()),n=len(e),mean=e.mean(),blo=bs[0],bhi=bs[1],tlo=e.mean()-h,thi=e.mean()+h,p=wilcoxon(e).pvalue))
R=pd.DataFrame(rows); R.to_csv(S+'/work/new/rivers.csv',index=False); print(R.round(3).to_string())
def cv(X,sp):
    o=np.zeros(len(y)); 
    for a,c in sp: o[c]=fitp({},X[a],y[a],X[c],(220,))[0]
    return o
def cn(sp):
    o=np.zeros(len(y))
    for a,c in sp:o[c]=y[a].mean()
    return o
X=g[full].values; nd=g.node_id.values; u=np.unique(nd); out=[]
def add(l,L): 
    for nm,F in(('M4, original settings',lambda s:cv(X,s)),('N0 constant depth',cn)):
        q=np.array([[r2(y,o),abs(y-o).mean()] for o in (F(s) for s in L)]); out.append(dict(scheme=l,model=nm,R2=q[:,0].mean(),R2lo=q[:,0].min(),R2hi=q[:,0].max(),MAE=q[:,1].mean()))
add('Random sections, 10 folds',[list(KFold(10,shuffle=True,random_state=s).split(X)) for s in range(10)])
L=[]
for s in range(10):
    f=np.empty(len(u),int); f[np.random.default_rng(s).permutation(len(u))]=np.arange(len(u))%10; ff=pd.Series(f,u).loc[nd].values; L.append([(np.where(ff!=k)[0],np.where(ff==k)[0]) for k in range(10)])
add('Random SWOT nodes, 10 folds',L)
bl=[(np.where(b!=k)[0],np.where(b==k)[0]) for k in np.unique(b)]; add('Spatial blocks (this study)',[bl])
o=cv(np.c_[X,g.sv_width_m.values],bl); out.append(dict(scheme='Spatial blocks (this study)',model='M4 plus surveyed width',R2=r2(y,o),R2lo=r2(y,o),R2hi=r2(y,o),MAE=abs(y-o).mean())); e=D(o,N,A); print('svw',e.mean(),wilcoxon(e).pvalue)
O=pd.DataFrame(out); O.to_csv(S+'/work/new/schemes.csv',index=False); print(O.round(3).to_string())
# offset
h=G.swot_wse_p10_clean.values; hs=G.z_bed_survey_m.values+y; off=hs-h; co=np.zeros(len(y))
for k in np.unique(b): rr=riv[b==k][0]; m=(riv==rr)&(b!=k); co[b==k]=np.mean([off[m&(b==q)].mean() for q in np.unique(b[m])])
for l,p in [('M5b+off',M5+co),('M6+off',(pr.fixed42.values+M5+co)/2),('hyb+off',(pr.tuned41.values+M5+co)/2),('M5btuned+off',G.D_M5b_tuned.values+co),('M5b oracle level',M5+off),('hyb oracle',(pr.tuned41.values+M5+off)/2)]:
    e=D(p,N,A); print(l,'R2 %.3f MAE %.3f diff %.3f p %.3f'%(r2(y,p),abs(y-p).mean(),e.mean(),wilcoxon(e).pvalue))
for l,p in [('M6+off',(pr.fixed42.values+M5+co)/2),('hyb+off',(pr.tuned41.values+M5+co)/2)]:
    e=D(p,N,A); q=T.ppf(.975,9)*e.std(ddof=1)/10**.5; bs=np.percentile(e[np.random.default_rng(2026).integers(0,10,(10000,10))].mean(1),2.5); print('BOUND',l,e.mean()-q,bs)
