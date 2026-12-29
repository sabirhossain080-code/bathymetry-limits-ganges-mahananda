import pandas as pd, numpy as np
from scipy.stats import wilcoxon
g=pd.read_csv('ag/G/pred_gnn_tuned.csv').set_index('xs_uid'); t=pd.read_csv('work/new/pred_dual.csv').set_index('xs_uid').loc[g.index]
D=g.D_survey_m.values; z=g.z_bed_survey_m.values; h=g.swot_wse_p10_clean.values; b=g.spatial_block.values
def r2(y,p): return 1-((y-p)**2).sum()/((y-y.mean())**2).sum()
def cmp(y,p,q):
    d=np.array([np.abs(y-p)[b==k].mean()-np.abs(y-q)[b==k].mean() for k in np.unique(b)])
    rng=np.random.default_rng(2026); lo,hi=np.percentile(d[rng.integers(0,len(d),(10000,len(d)))].mean(1),[2.5,97.5])
    return dict(blocks_better=int((d<0).sum()),mean_diff_m=d.mean(),CI_lo_m=lo,CI_hi_m=hi,p=wilcoxon(d).pvalue)
M=[("M5a, original settings",g.D_M5a_frozen_untuned.values,g.z_M5a_frozen_untuned.values),("M5a, tuned",g.D_M5a_tuned.values,g.z_M5a_tuned.values),
("M5b, original settings",g.D_M5b_frozen_untuned.values,g.z_M5b_frozen_untuned.values),("M5b, tuned",g.D_M5b_tuned.values,g.z_M5b_tuned.values)]
for n,a in [("original",g.D_M5b_frozen_untuned.values),("tuned",g.D_M5b_tuned.values)]:
    p=(t.tuned41.values+a)/2; M.append((f"Hybrid of tuned M4 and {n} M5b",p,h-p))
out=[]
for tg,y,base,i in [("Depth",D,g.D_N0_ConstDepth_Pooled.values,1),("Bed",z,g.z_N0_ConstDepth_Pooled.values,2),("Bed",z,g.z_N0_Anchored_Convex.values,2)]:
    bn="N0-Anchored" if base is g.z_N0_Anchored_Convex.values else None
    for m in M:
        out.append(dict(target=tg,model=m[0],R2=r2(y,m[i]),MAE_m=np.abs(y-m[i]).mean(),baseline_MAE=np.abs(y-base).mean(),**cmp(y,m[i],base)))
o=pd.DataFrame(out); o['baseline']=['N0']*12+['N0-Anchored']*6; o.to_csv('work/new/gnn.csv',index=False); print(o.round(3).to_string())
