# Figures 1, 3 and 5 drawn from the data files (replaces the relabelled plots)
import sys,json,pathlib,numpy as np,pandas as pd,matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.dates as md, pyogrio
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, Polygon as MP
S=pathlib.Path(sys.argv[1]); A=S/"ag/A"; O=S/"work/fig"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.5,"axes.spines.top":False,"axes.spines.right":False,"axes.titlesize":9.5,"axes.titleweight":"bold","axes.titlelocation":"left","savefig.dpi":300,"legend.frameon":False})
BL,OR,GR,RD,PU,NV,SL="#0072B2","#D55E00","#009E73","#C62828","#7E57C2","#0b1530","#64748b"
def save(f,n): f.savefig(O/f"{n}.png",dpi=300,facecolor="white",bbox_inches="tight",pad_inches=.05); plt.close(f)
oof=pd.read_csv(A/"paperB_oof_noncircular_predictions.csv"); lg=pd.read_csv(A/"paperB_lg_transfer_predictions.csv")
t=pd.read_parquet(A/"v2_ug_mh_multisensor_leakfree.parquet"); r=pyogrio.read_dataframe(S/"ag/B/sword_v17b_matched_reaches.gpkg"); nd=pyogrio.read_dataframe(S/"ag/B/sword_v17b_matched_nodes.gpkg").set_index("node_id")
# Fig 1
fig,ax=plt.subplots(figsize=(6.6,5.0)); z=r.survey_zone
main=(r.river_name=="Ganges")&(r.main_side==0); mh=z.str.startswith("Mah"); low=main&z.str.startswith("Low"); up=main&z.str.startswith("Upp"); side=~main&~mh
def dr(m,**k):
    for g in r[m].geometry:
        for l in (g.geoms if g.geom_type.startswith("Multi") else [g]): ax.plot(*l.xy,solid_capstyle="round",**k)
dr(side,color="#E69F00",lw=1.4,zorder=2); dr(up,color=RD,lw=1.6,zorder=3); dr(low,color=PU,lw=1.6,zorder=3); dr(mh,color=BL,lw=1.6,zorder=3)
ax.scatter(t.lon_center,t.lat_center,s=5,color=NV,lw=0,zorder=5)
q=nd.loc[lg.node_id]; ax.scatter(q.x,q.y,s=5,marker="s",color="#8a8f98",lw=0,zorder=5)
for x,y,l,tx,ty in [(88.3189,24.8236,"SW238 Rohanpur",88.42,24.86),(88.5704,24.3610,"SW88 Rajshahi",88.60,24.47),(89.0336,24.0794,"SW90 Hardinge Bridge",89.10,24.18),(89.7788,23.7679,"SW91.9 Aricha",89.50,23.66)]:
    ax.annotate(l,(x,y),(tx,ty),fontsize=7.5,arrowprops=dict(arrowstyle="-",lw=.6,color="#444"),va="center",zorder=7); ax.plot(x,y,"^",color="white",mec="k",ms=6.5,zorder=6)
ax.text(88.33,24.68,"Mahananda",color=BL,fontweight="bold",fontsize=8); ax.text(88.76,24.33,"Upper Ganges–Padma",color=RD,fontweight="bold",fontsize=8); ax.text(89.3,23.98,"Lower Ganges–Padma",color=PU,fontweight="bold",fontsize=8)
ax.set_xlim(87.92,89.95); ax.set_ylim(23.56,24.97); ax.set_aspect(1/np.cos(np.radians(24.3))); ax.set_xlabel("Longitude (°E)"); ax.set_ylabel("Latitude (°N)")
km=50/(111.32*np.cos(np.radians(23.95))); ax.plot([88.0,88.0+km],[24.0,24.0],color="k",lw=2.5); ax.text(88.0+km/2,24.02,"50 km",ha="center",fontsize=8); ax.annotate("",(88.05,24.23),(88.05,24.12),arrowprops=dict(arrowstyle="-|>",color="k",lw=1.3)); ax.text(88.05,24.08,"N",ha="center",va="center",fontsize=9,fontweight="bold")
ax.legend(handles=[Line2D([],[],color=RD,lw=2,label="Upper Ganges–Padma, main channel (10 reaches)"),Line2D([],[],color=PU,lw=2,label="Lower Ganges–Padma, main channel (10 reaches)"),Line2D([],[],color="#E69F00",lw=1.8,label="Side channels and distributaries (11 reaches)"),Line2D([],[],color=BL,lw=2,label="Mahananda and Punarbhaba (8 reaches)"),Line2D([],[],marker="o",ls="",color=NV,ms=3,label="Surveyed cross-sections (911)"),Line2D([],[],marker="s",ls="",color="#8a8f98",ms=3,label="Archival-grid transects (218)"),Line2D([],[],marker="^",ls="",mfc="white",mec="k",ms=6,label="BWDB gauging station")],fontsize=6.8,loc="lower left",handlelength=1.6,labelspacing=.35)
g=json.load(open(S/"ne.geojson")); ia=ax.inset_axes([.765,.62,.25,.38])
for f in g["features"]:
    c=f["properties"].get("ADM0_A3")
    if c in("BGD","IND","MMR","NPL","BTN"):
        geo=f["geometry"]
        for p in (geo["coordinates"] if geo["type"]=="MultiPolygon" else [geo["coordinates"]]): ia.add_patch(MP(np.array(p[0]),fc="#cbd5e1" if c=="BGD" else "#f3f4f6",ec="#475569",lw=.5))
ia.add_patch(Rectangle((87.92,23.56),2.03,1.41,fc="none",ec=RD,lw=1.3)); ia.set_xlim(87,93.2); ia.set_ylim(20.4,27); ia.set_aspect(1/np.cos(np.radians(24))); ia.text(90.4,22.95,"Bangladesh",fontsize=5.4,ha="center"); ia.text(89.7,21.0,"Bay of Bengal",fontsize=5.2,color="#475569",ha="center",style="italic"); ia.set_xticks([]); ia.set_yticks([]); ia.set_facecolor("#e8f1f8")
for s in ia.spines.values(): s.set_visible(True); s.set_lw(.6)
save(fig,"Figure_1")
def seg(k,v,w,mp,gap=5):
    v=v.rolling(w,center=True,min_periods=mp).median().values; k=k.values; b=np.where(np.diff(k)>gap)[0]+1; return np.insert(k.astype(float),b,np.nan),np.insert(v.astype(float),b,np.nan)
# Fig 3
u=oof[oof.river.str.startswith("Upp")].copy(); u["km"]=(u.node_dist_out.max()-u.node_dist_out)/1000; u=u.sort_values("km").reset_index(drop=True)
fig,(a,b)=plt.subplots(2,1,figsize=(7.2,6.6),gridspec_kw=dict(height_ratios=[1.75,1],hspace=.62))
x,lo=seg(u.km,u.swot_wse_p10_clean-u.D_cqr_hi,5,1); _,hi=seg(u.km,u.swot_wse_p10_clean-u.D_cqr_lo,5,1); a.fill_between(x,lo,hi,color=OR,alpha=.16,lw=0,label="80% prediction interval")
a.scatter(u.km,u.z_bed_survey_m,s=11,fc="#b9bcc3",ec="#7d8290",lw=.6,zorder=3,label="Surveyed bed (n = 238)")
for c,co,ls,lw,l in [("swot_wse_p10_clean","#56B4E9","-",1.4,"SWOT low-water level"),("z_bed_survey_m",NV,"-",1.8,"Surveyed bed, running median"),("z_N0_ConstDepth_Pooled",SL,":",1.5,"N0 constant depth"),("z_N0_Anchored_Convex",GR,"-.",1.4,"N0-Anchored"),("z_M6_Hybrid_50_50",OR,"--",1.7,"M6 (held-out)")]: a.plot(*seg(u.km,u[c],5,1),color=co,ls=ls,lw=lw,label=l,zorder=4)
top=16.2
for bl,q in u.groupby("spatial_block"):
    a.plot([q.km.min(),q.km.max()],[top,top],color="#999",lw=3,solid_capstyle="butt"); a.text((q.km.min()+q.km.max())/2,top+.35,"UG"+bl[-1],ha="center",fontsize=7,color="#444")
a.set_ylim(-10.5,17.8); a.set_xlabel("Distance downstream (km)"); a.set_ylabel("Elevation (m, SOB)"); a.set_title("(a) Upper Ganges–Padma bed profile"); a.grid(ls=":",alpha=.5); a.legend(ncol=4,fontsize=7,loc="upper center",bbox_to_anchor=(.5,-.17),columnspacing=1.2)
cv=json.load(open(S/"bundle/05_consolidated_baseline/results/paperB_part1_bathymetry_frozen.json"))["mondrian_cqr_in_basin"]["per_block_picp_pct"]; v=list(cv.values()); lab=[k.replace("Mahananda_B","MH").replace("Upper_Ganges_Padma_B","UG") for k in cv]
b.bar(range(10),v,color=[BL]*5+[GR]*5,width=.62); b.axhline(80,color="k",ls="--",lw=1); b.text(9.45,99,"dashed line: nominal 80%",fontsize=7,ha="right")
for i,k in enumerate(v): b.text(i,k-8,f"{k:.0f}",ha="center",color="white",fontsize=7.5,fontweight="bold")
b.set_xticks(range(10)); b.set_xticklabels(lab); b.set_ylabel("Coverage (%)"); b.set_ylim(0,106); b.set_title("(b) Interval coverage in each held-out block"); save(fig,"Figure_3")
# Fig 5
lg["km"]=(lg.node_dist_out.max()-lg.node_dist_out)/1000; lg=lg.sort_values("km").reset_index(drop=True)
fig=plt.figure(figsize=(7.4,7.0)); gs=fig.add_gridspec(2,2,height_ratios=[1.1,1],hspace=.52,wspace=.27); a=fig.add_subplot(gs[0,:]); b=fig.add_subplot(gs[1,0]); c=fig.add_subplot(gs[1,1])
a.scatter(lg.km,lg.z_bed_survey_m,s=10,fc="#c6c9cf",ec="#8b909c",lw=.5,zorder=2,label="Archival grid (n = 218)")
for k,co,ls,lw,l in [("z_bed_survey_m",NV,"-",1.8,"Archival grid, running median"),("z_N0_Naive_UG_Depth",SL,":",1.5,"N0 constant depth"),("z_N0_Anchored_Convex",GR,"-.",1.4,"N0-Anchored"),("z_M4_ShiftInv_PI_LGB",BL,"--",1.5,"M4 all-sensor trees"),("z_M5b_PI_RiverGNN",OR,"-",1.4,"M5b anchored graph net"),("z_M3_RawElev_LGB_Control",RD,"-",1.1,"M3 raw-elevation trees")]: a.plot(*seg(lg.km,lg[k],7,2,3),color=co,ls=ls,lw=lw,label=l,zorder=3)
a.set_xlabel("Distance downstream (km)"); a.set_ylabel("Bed elevation (m, SOB)"); a.set_title("(a) Bed profile, Lower Ganges–Padma"); a.grid(ls=":",alpha=.5); a.legend(ncol=4,fontsize=7,loc="upper center",bbox_to_anchor=(.5,-.17),columnspacing=1.2)
q=pd.read_csv(A/"paperB_discharge_sensitivity_timeseries.csv",parse_dates=["date"]); k=q.Q_sw90_hist_rating.notna(); print("dates",len(q),"rating",k.sum())
b.fill_between(q.date,q.Q_M6_n030/1e3,q.Q_M6_n016/1e3,color=OR,alpha=.18,lw=0,label="M6, n = 0.016–0.030"); b.plot(q.date[k],q.Q_sw90_hist_rating[k]/1e3,color=PU,ls=":",lw=1.1,label="1990–2006 rating"); b.plot(q.date,q.Q_archival_alluv/1e3,color=NV,lw=1.5,label="Archival bathymetry"); b.plot(q.date,q.Q_M6_alluv/1e3,color=OR,ls="--",lw=1.4,label="M6")
b.xaxis.set_major_locator(md.YearLocator()); b.xaxis.set_major_formatter(md.DateFormatter("%Y")); b.xaxis.set_minor_locator(md.MonthLocator((4,7,10))); b.set_ylabel("Discharge (10³ m³ s⁻¹)"); b.set_ylim(0,58); b.set_title("(b) Reconstructed discharge"); b.legend(fontsize=6.4,ncol=2,loc="upper right",columnspacing=.8,handlelength=1.6,borderaxespad=0); b.grid(ls=":",alpha=.5)
l=np.array([150,6e4]); c.fill_between(l,l*.65,l*1.35,color="#e5e7eb",lw=0,label="±35%"); c.plot(l,l,color="k",lw=1,label="1:1"); c.loglog(q.Q_sw90_hist_rating[k],q.Q_M6_alluv[k],"s",color=PU,ms=3.4,alpha=.8,mew=0,label="against 1990–2006 rating"); c.loglog(q.Q_archival_alluv,q.Q_M6_alluv,"o",color=NV,ms=3.4,alpha=.8,mew=0,label="against archival bathymetry")
c.set_xlim(q.Q_sw90_hist_rating.min()*.85,6e4); c.set_ylim(700,6e4); c.set_xlabel("Reference discharge (m³ s⁻¹)"); c.set_ylabel("M6 discharge (m³ s⁻¹)"); c.set_title("(c) M6 against references"); c.legend(fontsize=6.8,loc="upper left"); c.grid(ls=":",alpha=.4); save(fig,"Figure_5")
