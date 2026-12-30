"""C-08의 '가설 후보' 읽는 법이 기억이 없는 가상 가격 30년에서 몇 번 나오는지 셉니다 (우연의 기준).

    python -m scripts.asym_null SEED OUT_DIR        # seed 1–20 = docs/research/lab/2026-12-23_asym_01_definition.md

Same code as lab/asym_study.py; only the three periods the rule needs, and no table of cuts.
"""
import sys
import time

import numpy as np
import pandas as pd

from lab import asym_study as a, bigmove_study as bm

seed, t0 = int(sys.argv[1]), time.time()
rng=np.random.default_rng(1000+seed); n,T=110,7900
dates=pd.bdate_range("1993-06-01",periods=T)
dates=dates[dates<="2023-12-31"]; T=len(dates)
vol=rng.uniform(.012,.045,n)
mkt=rng.standard_t(4,(T,1))/np.sqrt(2)*.010
c=20*np.exp(np.cumsum(rng.standard_t(4,(T,n))*vol/np.sqrt(2)+mkt,axis=0))
o=np.vstack([c[:1],c[:-1]])*np.exp(rng.normal(0,.003,(T,n)))
el=np.arange(T)[:,None]>130
el=np.broadcast_to(el,c.shape).copy()
p=bm.Prices(dates,np.array([f"S{i:03d}" for i in range(n)]),o.astype("float32"),c.astype("float32"),np.full((T,n),1e6,"float32"),el,bm.top_lines(lambda x,y:c[:,x:y],el,n),np.ones(T)*100)
full=a.looks
a.looks=lambda r,i:{k:v for k,v in full(r,i).items() if k in("전체","2014–2023","1999·2000·2009·2020년 제외")}
a.CUTS=()
a.LEAST=100
none=np.full(c.shape,np.nan,"float32")
b=a.Board(p,none,none,*bm.volatility(p))
r=a.Rows(b)
mv=a.moves(b)
ev,_=a.events(b,r,mv)
d=a.after_entry(r,ev,mv,log=lambda *_:None)["reading"]; d["seed"]=seed
d.to_csv(f"{sys.argv[2]}/null_{seed}.csv",index=False)
print(seed,len(r.t),ev.event.value_counts().to_dict(),round(time.time()-t0),"s",d.lead.value_counts().to_dict())
