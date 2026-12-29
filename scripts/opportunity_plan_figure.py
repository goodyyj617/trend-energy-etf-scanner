"""Reached against kept, drawn from the stored public table of C-09 A only (no prices). Run at the repository root."""
import sys; sys.path.insert(0,'.')
import pandas as pd, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from lab import bigmove_study as bm
bm.use_fonts()
print(plt.rcParams["font.family"]); plt.rcParams["axes.unicode_minus"]=False
r=pd.read_csv('docs/research/lab/2026-12-24_trend_01/A/room.csv').iloc[0]
plt.rcParams["axes.grid"]=False; INK="#333333"
f,(a,b)=plt.subplots(1,2,figsize=(11,3.9),gridspec_kw={"width_ratios":[1.15,1],"wspace":.5})
for y,p,n in ((1,"","강세 (60일 +50% 이상)"),(0,"peer_","같은 날 · 비슷한 변동성")):
    up,end=100*r[p+"up50"],100*r[p+"end_up50"]
    a.barh(y,end,.5,color="#2a78d6",label="60일째에도 +50% 이상" if y else None)
    a.barh(y,up-end,.5,left=end+.06,color="#eda100",label="도달했으나 60일째에는 아래" if y else None)
    a.text(end/2,y,f"{end:.2f}%",ha="center",va="center",color="white",fontsize=10)
    a.text((end+up)/2,y,f"{up-end:.2f}%",ha="center",va="center",color=INK,fontsize=10)
    a.text(up+.2,y,f"도달 {up:.2f}%\n되밀림 {100*(1-end/up):.1f}%",va="center",fontsize=9.5,color=INK)
a.set_yticks([1,0],["강세\n(60일 +50% 이상)","같은 날,\n비슷한 변동성"]); a.set_xlim(0,18.5); a.set_ylim(-.5,1.5); a.set_xlabel("관찰 행의 %")
a.set_title("+50% 도달과 60일째 결과",loc="left",fontsize=11,pad=30); a.legend(frameon=False,fontsize=9,ncols=2,loc="lower left",bbox_to_anchor=(-.02,1.0))
v=[("+50% 도달",r.up50/r.peer_up50),("60일째 +50% 이상",r.end_up50/r.peer_end_up50),("+30% 도달",r.up30/r.peer_up30),("-30% 도달",r.fell30/r.peer_fell30)]
print(v)
for i,(n,x) in enumerate(v):
    y=3-i; b.plot([1,x],[y,y],color="#bbbbbb",lw=2,zorder=1); b.plot(x,y,"o",ms=9,color="#e34948" if n.startswith("-") else "#2a78d6"); b.text(x+.015,y,f"{x:.2f}배",va="center",fontsize=10,color=INK)
b.axvline(1,color="#888888",lw=1); b.set_yticks([3,2,1,0],[n for n,_ in v]); b.set_xlim(.95,1.35); b.set_ylim(-.6,3.6); b.set_xlabel("강세 종목 ÷ 비교 종목 (1 = 차이 없음)")
b.set_title("강세 종목에서 몇 배 더 잦았나",loc="left",fontsize=11,pad=30)
for x in (a,b):
    x.spines[["top","right","left"]].set_visible(False); x.tick_params(length=0,labelsize=9.5)
f.savefig('docs/research/lab/figures/opportunity_plan/reach_end.png',dpi=170,bbox_inches="tight",facecolor="white")
