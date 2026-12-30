"""C-12의 계좌를 기대수익이 0이고 기억이 없는 가상 가격 30년에서 돌립니다: 장부가 맞는지, 우연만으로 차이가 얼마나 나는지.

    python -m scripts.capital_null SEED OUT_DIR        # seed 1–20

Prices as in scripts/sell_null.py (E[exp(step)] = 1 exactly), plus halts, delistings and series that just stop. Bills pay 0, so the
mean daily arithmetic return of every account must be about 0 without costs; log growth is below 0 by half the variance.
"""
import sys
import time

import numpy as np
import pandas as pd

from lab import bigmove_study as bm
from lab import capital_study as cs

seed, folder, n, began = int(sys.argv[1]), sys.argv[2], 150, time.time()
rng = np.random.default_rng(5000 + seed)
dates = pd.bdate_range("1993-06-01", "2023-12-31")
T = len(dates)
WIDE, SHARE = 3, .05
unit = 1 / np.sqrt(1 - SHARE + SHARE * WIDE ** 2)


def steps(sd, shape):
    a = np.broadcast_to(sd * unit, (1, shape[1]))
    x = rng.standard_normal(shape) * a * np.where(rng.random(shape) < SHARE, WIDE, 1)
    return x - np.log((1 - SHARE) * np.exp(a ** 2 / 2) + SHARE * np.exp((WIDE * a) ** 2 / 2))


vol = rng.uniform(.015, .055, n)
gap = steps(np.full(n, .003), (T, n))                                      # close to open: part of the way, no drift either
c = 20 * np.exp(np.cumsum(steps(vol, (T, n)) + steps(np.full(1, .010), (T, 1)) + gap, axis=0))
o = np.vstack([c[:1], c[:-1]]) * np.exp(gap)
v = np.where(rng.random((T, n)) < .003, 0, 1e6)                            # quotes without trades
event = np.full(n, cs.NEVER)
for j in range(0, n, 3):                                                   # every third name is delisted, the return of that day has mean 0
    at = rng.integers(400, T - 5)
    last = c[at, j] * rng.choice([.4, 1.6])
    v[at, j] = 1e6
    c[at + 1:, j], o[at + 1:, j], v[at + 1:, j] = np.nan, np.nan, 0
    c[at + 1, j] = o[at + 1, j] = last
    event[j] = at + 1
el = (np.arange(T)[:, None] > 130) & np.isfinite(c) & (v > 0)
c, o = c.astype("float32"), o.astype("float32")
p = bm.Prices(dates, np.array([f"S{i:03d}" for i in range(n)]), o, c, v.astype("float32"), el, {}, np.ones(T) * 100)
b = cs.board_of(p)
s0, s1 = int(np.searchsorted(dates, pd.Timestamp(bm.START))), int(np.searchsorted(dates, pd.Timestamp(cs.END), side="right")) - 1
m = cs.Market(dates, o, b.c, p.volume, np.isfinite(c), b.normal, event, np.zeros(T), np.full((T, n), .0055, "float32"), s0, s1, b.c, np.full((T, n), 1e8, "float32"))
w = cs.World(m, b, log=lambda *_: None)
rows, com = [], []
for label, s in (("비용 0", cs.replace(cs.BASE, cost=0.0)), ("비용 편도 0.55%", cs.BASE)):
    res = w.basic(s)
    for (kind, k), a in res.items():
        r = a.equity[:, 1:] / a.equity[:, :-1] - 1
        d = cs.describe(a.equity, w.mo, 1.0)
        rows.append({"seed": seed, "cost": label, "kind": kind, "method": k, "arithmetic": r.mean() * 252, "variance_drag": -(r.var(axis=1) / 2).mean() * 252, "growth": d["growth"].mean(), "mdd": np.median(d["mdd"]), "slots": a.use["slots"].mean(), "turnover": a.use["turnover"].mean(), "costs": a.use["costs"].mean()})
    com.append(cs.compared(w.differences(res, 1.0), w.mo, cs.FIRST).assign(seed=seed, cost=label))
for name in ("세금", "소액 계좌 (15,000달러, 온주)", "일반 진입", "σ에 반비례한 금액"):         # the other settings: only that the books balance
    w.account("T 8σ", cs.VARIANTS[name])
pd.DataFrame(rows).to_csv(f"{folder}/accounts_{seed}.csv", index=False)
pd.concat(com).to_csv(f"{folder}/compare_{seed}.csv", index=False)
pd.DataFrame(w.checks).assign(seed=seed).to_csv(f"{folder}/checks_{seed}.csv", index=False)
print(seed, round(time.time() - began), "초, 신호", len(w.sig), "체결", int(w.exits.filled.sum()), "장부 차이 최대", max(x["end_gap"] for x in w.checks), flush=True)
