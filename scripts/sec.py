import pandas as pd,numpy as np
def load(S):
    p=pd.read_parquet(S+'/ag/B/All_XS_points.parquet'); t=pd.read_parquet(S+'/ag/A/v2_ug_mh_multisensor_leakfree.parquet').set_index('xs_uid')
    num=p.River_Name.str.isnumeric(); a={i:g for i,g in p[p.River_Name=='Padma'].groupby('ID')}; b={i:g for i,g in p[p.River_Name=='Padma River'].groupby('ID')}; m={int(n):g for n,g in p[num].groupby('River_Name')}
    G={}
    for u,r in t.iterrows():
        i=int(r.xs_num); C=[]
        if u[0]=='M': C=[m[i]] if i in m else []
        else:
            if i in a: C.append(a[i])
            if i in b: C.append(b[i])
            if i in a and i in b: C.append(pd.concat([a[i],b[i]]))
        if C: G[u]=min(C,key=lambda g:abs(len(g)-r.n_pts))
    return p,t,G
def geom(g,h):
    x=g.Distance_m.values.astype(float); z=g.RL_mMSL.values; k=np.argsort(x,kind='stable'); x,z=x[k],z[k]
    d=h-z; a,b=d[:-1],d[1:]; dx=np.diff(x); w=np.where((a>0)&(b>0),dx,0.); A=np.where((a>0)&(b>0),(a+b)/2*dx,0.)
    c=(a>0)!=(b>0); f=np.where(c,np.maximum(a,b)/np.where(c,np.abs(a-b),1),0); w=w+f*dx*c; A=A+c*f*dx*np.maximum(a,b)/2
    return A.sum(),w.sum()
