"""C-10의 비교가 기억이 없는 가상 가격 30년에서 얼마나 벌어지는지 잽니다 (우연의 크기). 가격의 기대수익은 0입니다.

    python -m scripts.exit_null SEED OUT_DIR
"""
import sys
import time

import numpy as np
import pandas as pd

from lab import bigmove_study as bm
from lab import exit_study as ex

seed, n, began = int(sys.argv[1]), 150, time.time()
rng = np.random.default_rng(3000 + seed)
dates = pd.bdate_range("1993-06-01", "2023-12-31")
T = len(dates)
vol = rng.uniform(.015, .055, n)
# fat tails from two normals (every 20th day three times as wide), so that E[exp(step)] = 1 holds exactly, not only in the sample
WIDE, SHARE = 3, .05
unit = 1 / np.sqrt(1 - SHARE + SHARE * WIDE ** 2)


def steps(sd, shape):
    a = np.broadcast_to(sd * unit, (1, shape[1]))
    x = rng.standard_normal(shape) * a * np.where(rng.random(shape) < SHARE, WIDE, 1)
    return x - np.log((1 - SHARE) * np.exp(a ** 2 / 2) + SHARE * np.exp((WIDE * a) ** 2 / 2))


c = 20 * np.exp(np.cumsum(steps(vol, (T, n)) + steps(.010, (T, 1)), axis=0))
o = np.vstack([c[:1], c[:-1]]) * np.exp(rng.normal(0, .003, (T, n)))
el = np.broadcast_to(np.arange(T)[:, None] > 130, c.shape).copy()
p = bm.Prices(dates, np.array([f"S{i:03d}" for i in range(n)]), o.astype("float32"), c.astype("float32"), np.full((T, n), 1e6, "float32"), el, {}, np.ones(T) * 100)
book, _ = ex.prepare(p)
t = ex.tables(book)
for k in ("methods", "between"):
    t[k].assign(seed=seed).to_csv(f"{sys.argv[2]}/{k}_{seed}.csv", index=False)
m = t["methods"].query("look == '전체' and method in @ex.RULES")
out = (m["vs_placebo_mean_low"] > 0) | (m["vs_placebo_mean_high"] < 0)
print(seed, round(time.time() - began), "초", t["sample"]["n"].tolist(), int(out.sum()), "/", len(m), flush=True)
