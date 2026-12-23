"""C-09 연구 B의 '역할' 읽는 법이 기억이 없는 가상 가격 30년에서 몇 번 나오는지 셉니다 (우연의 기준). 연구 A의 판정도 같이 셉니다.

    python -m scripts.trend_null SEED OUT_DIR
"""
import sys
import time

import numpy as np
import pandas as pd

from lab import bigmove_study as bm
from lab import trend_study as ts

seed, n, began = int(sys.argv[1]), 200, time.time()
rng = np.random.default_rng(2000 + seed)
dates = pd.bdate_range("1993-06-01", "2023-12-31")
T = len(dates)
vol = rng.uniform(.012, .045, n)
market = rng.standard_t(4, (T, 1)) / np.sqrt(2) * .010
c = 20 * np.exp(np.cumsum(rng.standard_t(4, (T, n)) * vol / np.sqrt(2) + market - vol ** 2 / 2, axis=0))
o = np.vstack([c[:1], c[:-1]]) * np.exp(rng.normal(0, .003, (T, n)))
el = np.broadcast_to(np.arange(T)[:, None] > 130, c.shape).copy()
p = bm.Prices(dates, np.array([f"S{i:03d}" for i in range(n)]), o.astype("float32"), c.astype("float32"), np.full((T, n), 1e6, "float32"), el, {}, np.ones(T) * 100)
b, r, mv = ts.rows_of(p)
look = ts.Look(r, mv)
pairs = ts.table_pairs(look)
roles = ts.judge_b(pairs).assign(seed=seed)
d, _, _ = ts.collect(b, r, mv, 0)
main = ts.line_a(d[d["strong"]].assign(name=lambda x: x["col"]).reset_index(drop=True), ts.MAIN)
roles["a_diff"], roles["a_low"] = main["diff_mean"], main["diff_mean_low"]
roles.to_csv(f"{sys.argv[2]}/roles_{seed}.csv", index=False)
print(seed, round(time.time() - began), "초", roles["role"].value_counts().to_dict(), round(main["diff_mean"], 4), round(main["diff_mean_low"], 4), flush=True)
