import os; os.environ['OMP_NUM_THREADS']='1'
import sys; S=sys.argv[1]; sys.path[:0]=[S,S+'/work/chkscript']
from sec import *; import revision_checks as rc, lightgbm as lgb, itertools, json, time
from joblib import Parallel,delayed
P=rc.load_module_parts(S+'/bundle/05_consolidated_baseline/scripts/cons_paperB_01_bathymetry_limits_cv.py')
NT=(60,220,500); CF=[dict(num_leaves=l,min_child_samples=m,reg_lambda=r) for l,m,r in itertools.product((4,15,31),(10,40),(2.,20.))]
def fitp(cf,X,y,Xt,n):
    m=lgb.LGBMRegressor(**dict(rc.DEFAULT,**cf,n_estimators=max(n)),random_state=rc.SEED,verbose=-1,n_jobs=1).fit(X,y)
    return [np.maximum(.25,m.predict(Xt,num_iteration=k)) for k in n]
def fixed(d,fe):
    X,y,b=d[fe].values,d.D.values,d.spatial_block.values; B=np.unique(b); o=np.zeros(len(d))
    for k,r in zip(B,Parallel(2)(delayed(fitp)({},X[b!=k],y[b!=k],X[b==k],(220,)) for k in B)): o[b==k]=r[0]
    return o
def tuned(d,fe):
    X,y,b=d[fe].values,d.D.values,d.spatial_block.values; B=np.unique(b); pr=list(itertools.combinations(range(len(B)),2))
    J=[(i,j,c) for i,j in pr for c in range(len(CF))]
    def one(i,j,c):
        tr=(b!=B[i])&(b!=B[j]); a=fitp(CF[c],X[tr],y[tr],X[~tr],NT); yy=y[~tr]; bb=b[~tr]
        return [[np.abs(yy-q)[bb==B[z]].mean() for z in(i,j)] for q in a]
    E=np.zeros((len(B),len(B),len(CF),3))*np.nan  # [held, inner, cfg, nt]
    for (i,j,c),r in zip(J,Parallel(2)(delayed(one)(*q) for q in J)):
        for n in range(3): E[j,i,c,n]=r[n][0]; E[i,j,c,n]=r[n][1]   # held j -> error on i
    M=np.nanmean(E,1); o=np.zeros(len(d)); ch={}
    pick=[np.unravel_index(np.argmin(M[h]),M[h].shape) for h in range(len(B))]
    for h,(c,n) in enumerate(pick):
        k=b==B[h]; o[k]=fitp(CF[c],X[~k],y[~k],X[k],(NT[n],))[0]; ch[B[h]]=dict(CF[c],n_estimators=NT[n])
    return o,ch
def const(d,f=np.mean):
    b=d.spatial_block.values; return np.array([f(d.D.values[b!=k]) for k in b])
def prep():
    t=pd.read_parquet(S+'/ag/A/v2_ug_mh_multisensor_leakfree.parquet')
    d=P['add_derived_features'](P['apply_survey_independent_geoid'](t,P['DELTA_SOB_FROM_EGM2008_M'])); d['D']=d.sv_d_mean_m.astype(float)
    d,_=P['apply_monotonic_wse_qc'](d,tol_m=P['WSE_QC_TOL_M']); return d
def feats(d):
    l=P['add_derived_features'](P['apply_survey_independent_geoid'](pd.read_parquet(S+'/ag/A/v2_lg_multisensor_leakfree.parquet'),P['DELTA_SOB_FROM_EGM2008_M']))
    print('dropped:',[c for c in P['SHIFT_INV_FEATS'] if c in d and c not in l]); return [c for c in P['SHIFT_INV_FEATS'] if c in d and c in l]
if __name__=='__main__':
    d=prep(); full=feats(d); nod=[c for c in full if c!='swot_wse_range']; dry=[c for c in rc.DRY2023 if c in d]; print(len(full),len(nod),len(dry))
    rows=[];pk={}
    for r,g in (('dual',d[d.qc_pass_both]),('swot',d[d.qc_pass_swot]),('all',d)):
        g=g.reset_index(drop=True); N=const(g); sv=g[['xs_uid','river','spatial_block','D']].copy()
        for l,fe,tu in(('fixed42',full,0),('fixed41',nod,0),('tuned41',nod,1),('dry_fixed',dry,0),('dry_tuned',dry,1)):
            t0=time.time(); p,c=tuned(g,fe) if tu else (fixed(g,fe),{}); rows.append(rc.compare(g,p,N,l,r)); pk[r+'|'+l]=c; sv[l]=p
            print({k:(round(float(v),3) if not isinstance(v,str) else v) for k,v in rows[-1].items()},round(time.time()-t0),'s',flush=True)
        sv.to_csv(S+f'/work/new/pred_{r}.csv',index=False)
    pd.DataFrame(rows).to_csv(S+'/work/new/tuning.csv',index=False); json.dump(pk,open(S+'/work/new/picks.json','w'),default=str,indent=1)
