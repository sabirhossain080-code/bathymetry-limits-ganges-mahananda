import sys; S=sys.argv[1]; sys.path.insert(0,S)
from nested_tuning import *
from sklearn.isotonic import IsotonicRegression
from sklearn.neighbors import KDTree
from pyproj import Transformer
p,t,G=load(S); d=prep(); full=[c for c in feats(d) if c!='swot_wse_range']; dry=[c for c in rc.DRY2023 if c in d]
d=d[d.qc_pass_both].reset_index(drop=True); o=pd.read_csv(S+'/ag/A/paperB_oof_noncircular_predictions.csv').set_index('xs_uid').loc[d.xs_uid]
h_iso=o.iso_wse_sv.values; ug=d.river.str.startswith('U').values
r=p.Remarks.fillna('').str.lower(); w=p[r.str.contains(r'\bwl\b|wl_')&~r.str.contains('can|chan')]
X,Y=Transformer.from_crs(4326,32645,always_xy=True).transform(d.lon_center.values,d.lat_center.values)
dd,ii=KDTree(np.c_[X[ug],Y[ug]]).query(w[['x','y']],k=1); near=dd[:,0]<1500; w=w[near]; ii=ii[near,0]; xm=d.node_dist_out.values[ug][ii]; zm=w.RL_mMSL.values.copy(); keep=np.ones(len(w),bool)
for _ in range(3):
    f=IsotonicRegression(out_of_bounds='clip').fit(xm[keep],zm[keep]); keep=abs(zm-f.predict(xm))<1
f=IsotonicRegression(out_of_bounds='clip').fit(xm[keep],zm[keep]); wk=w[keep]
print('marks',len(w),'kept',keep.sum(),wk.Date.min(),wk.Date.median(),wk.Date.max(),'sections nearest',len(set(ii[keep])))
q=pd.DataFrame({'blk':d.spatial_block.values[ug][ii[keep]],'sec':ii[keep],'wl':zm[keep]}); q['est']=d.wse_survey_est_m.values[ug][q.sec]; q['h10']=o.swot_wse_p10_clean.values[ug][q.sec]; q['iso']=h_iso[ug][q.sec]
s=q.groupby('sec').agg(blk=('blk','first'),wl=('wl','median'),est=('est','first'),h10=('h10','first'),iso=('iso','first'))
for a in('est','iso','h10'): z=s[a]-s.wl; print(a,'- mark: n',len(z),'median %.2f mean %.2f sd %.2f IQR %.2f..%.2f'%(z.median(),z.mean(),z.std(),*z.quantile([.25,.75])))
print(s.assign(e=s.est-s.wl,h=s.h10-s.wl).groupby('blk')[['e','h']].agg(['median','count']).round(2))
h_m=h_iso.copy(); h_m[ug]=f.predict(d.node_dist_out.values[ug])
dep=lambda h:np.array([(lambda A,W:A/W if W>0 else np.nan)(*geom(G[u],v)) for u,v in zip(d.xs_uid,h)])
R=[]
for l,h in(('smooth',h_iso),('marks',h_m)):
    g=d.copy(); g['D']=dep(h); g=g[np.isfinite(g.D)&(g.D>0)].reset_index(drop=True); N=const(g); Nm=const(g,np.median)
    print('==',l,len(g),'mean %.2f sd %.2f corr w orig %.2f'%(g.D.mean(),g.D.std(),g.D.corr(d.set_index('xs_uid').D.loc[g.xs_uid].reset_index(drop=True))))
    for r_,z in g.groupby('river'):
        n=z.node_id.nunique(); wi=np.sqrt(((z.D-z.groupby('node_id').D.transform('mean'))**2).sum()/(len(z)-n)); print('  ',r_,'sd %.2f within %.2f ceil %.2f'%(z.D.std(),wi,1-wi**2/z.D.var()))
    print('  median const MAE %.3f'%abs(g.D-Nm).mean())
    for m,fe,tu in(('fixed41',full,0),('tuned41',full,1),('dry_tuned',dry,1)):
        pr=tuned(g,fe)[0] if tu else fixed(g,fe); c=rc.compare(g,pr,N,m,l); R.append(c); print('  ',{k:(round(float(v),3) if not isinstance(v,str) else v) for k,v in c.items() if k!='regime'},flush=True)
pd.DataFrame(R).to_csv(S+'/work/new/alt_target.csv',index=False)
