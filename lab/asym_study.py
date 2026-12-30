"""문턱 없는 반응 곡선 · 최초 도달 순서 · 산 뒤의 갈림 (C-08, group 0의 탐색). Not a strategy: no exit rule, no pass mark for a system.

    python -m lab.asym_study --panel DIR --eligible FILE --out DIR      # CRSP, group 0, one loading of the panel
    python -m lab.asym_study --dry --out DIR                            # synthetic prices, checks the plumbing

Definitions fixed before the run: docs/research/lab/2026-12-23_asym_01_definition.md.

A row is one eligible name on one day t whose next session opened normally and has 60 sessions left before 2024 (G134).
Session 1 is the entry day t+1, bought at its open; "k sessions held" is the close of day t+k. Every return ends at a day
fixed beforehand. A series that ends keeps its last close, which holds the delisting return.

H1  curves: what followed moves of every size, in % and in units of the volatility before the move began (Z).
H2  touches: which close-based mark was reached first, after how long, and how deep the close went before.
H3  after the entry: the state at the close of session k, and what was left from the next open to the ORIGINAL last session.

`peers` = 20 draws per event among the eligible names of the same day and volatility fifth (the event itself can be drawn),
bought at the same open. `alike` = the 5 names closest in past return on the day of the decision, without the event.

out/public = tables without symbols. out/private = one row per event (licensed: stays on the user's drive).
"""
from __future__ import annotations

import argparse
import json
import time
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd

from . import bigmove_study as bm
from . import edge_confirm as ec
from . import edge_study as es
from .edge_study import STEP, Board, lag, roll, spaced_mask
from .payoff_saved import payoff

SEED = 20261223
N = 60                                               # sessions followed
RET = (1, 2, 3, 5, 10, 20, 40, 60)
UPS, DOWNS = (0.05, 0.10, 0.20, 0.30, 0.50), (0.05, 0.10, 0.15, 0.20, 0.30)
SIGMAS = ((5, 1), (20, 1), (60, 1), (60, 2))         # (window, multiple): a mark at m x vol60 x sqrt(window)
STAGES = ((5, 1), (5, 2), (5, 3), (60, 5), (60, 10), (60, 20))          # (last session, k)
BIG = {5: (0.10, 0.10), 60: (0.30, 0.20)}            # the big rise / big fall of C-05 and C-06
DRAWS, ALIKE, LEAST, BOOT = 20, 5, 100, 1000
EVENTS = {"하루 +10%": "A", "하루 3σ": "A", "저점 대비 첫 +20%": "B", "20일 2σ": "B", "+30% 뒤 첫 -10%": "B", "전고점 회복": "B"}
LAST = {"A": 5, "B": 60}
PAIRS = {5: ((0.05, 0.05), (0.10, 0.05), (0.10, 0.10), "1σ"), 20: ((0.10, 0.10), (0.20, 0.10), (0.20, 0.20), "1σ"),
         60: ((0.10, 0.10), (0.20, 0.20), (0.30, 0.15), (0.30, 0.30), (0.50, 0.20), "1σ", "2σ")}
FEATURES = {"cum": "산 뒤 누적 수익 (σ)", "mae": "산 뒤 최저 종가 (σ)", "dd": "산 뒤 고점 대비 낙폭 (σ)", "rs": "비교 종목 대비 누적 수익 (σ)", "er": "ER20 (부호 있음)", "keep": "신호가 만든 움직임의 유지율",
            "cum_pct": "산 뒤 누적 수익 (%)"}
CUTS = tuple(round(0.1 * i, 1) for i in range(1, 10))
THIRD = 1 / 3
FLAT = (0.0020, 0.0050, 0.0100)                      # round trip
REBOUND = (1999, 2000, 2009, 2020)
inf = np.inf
EDGES = {"r1": (-inf, -.20, -.12, -.08, -.05, -.03, 0, .03, .05, .08, .10, .12, .20, inf), "r5": (-inf, -.30, -.20, -.15, -.10, -.05, 0, .05, .10, .15, .20, .30, inf),
         "r20": (-inf, -.50, -.30, -.20, -.10, 0, .10, .20, .30, .50, .90, inf), "r60": (-inf, -.50, -.30, -.20, -.10, 0, .10, .20, .30, .50, .90, inf),
         "z": (-inf, -4, -3, -2, -1, 0, 1, 2, 3, 4, inf), "rank": (0, .001, .01, .05, .10, .20, .30, .40, .50, .60, .70, .80, .90, .95, .99, .999, 1)}
PRIOR = (0, .10, .20, .30, .50, .90, inf)
DEPTH = (-1.01, -.30, -.20, -.12, -.07, -.03, 1)
DEPTH_Z = (-inf, -3, -2, -1.5, -1, -.5, inf)
MARKS = {"r1": (.05, .10, .20, -.10), "z1": (1, 2, 3, 4, -2, -3), "r5": (.10, .15, .20, -.10), "z5": (1, 2, 3, -2), "r20": (.10, .20, .30, -.10), "z20": (1, 2, 3, -2), "r60": (.20, .30, .50, .90, -.20), "z60": (1, 2, 3, -2)}


# --------------------------------------------------------------------------- rows

class Rows:
    """One entry per eligible name and day: identity, outcomes, first touches and the state after k sessions (float32)."""

    stages = STAGES                                  # lab/trend_study.py reads the same rows without them

    def __init__(self, b: Board, money: np.ndarray | None = None, chunk: int = 60_000):
        self.b = b
        t, col = np.nonzero(b.live)
        self.t, self.col, n = t.astype("int32"), col.astype("int32"), len(t)
        self.fifth, self.y, self.q = b.fifth[t, col], b.year[t].astype("int16"), b.quarter[t].astype("int32")
        cell = t.astype("int64") * 6 + self.fifth
        self.cells, self.cell = np.unique(cell, return_inverse=True)
        self.count = np.bincount(self.cell)
        self.order, self.first = np.argsort(self.cell, kind="stable"), np.r_[0, np.cumsum(self.count)][:-1]
        self.vol = b.vol[t, col]
        m = money if money is not None else roll(b.p.close * b.p.volume, 20, "mean", 10)
        self.money = m[t, col]
        cap = b.p.cap_rank[t, col] if b.p.cap_rank is not None else np.full(n, np.nan)
        self.cost = (2 * ec.one_way(pd.DataFrame({"cap": cap, "y": self.y}))).astype("float32")      # round trip
        self.left = np.minimum(b.last[col] - t, 255).astype("int16")                               # sessions until the series ends
        self.x = {}
        new = lambda k, kind="float32": self.x.setdefault(k, np.empty(n, kind))
        for a in range(0, n, chunk):
            s = slice(a, min(a + chunk, n))
            for k, v in self.follow(t[s], col[s]).items():
                new(k, v.dtype)[s] = v
        for h, k in self.stages:                          # against the mean of the same names bought at the same open
            c = self.x[f"cum_pct{h}_{k}"]
            mean = np.bincount(self.cell, c) / self.count
            self.x[f"rs{h}_{k}"] = ((c - mean[self.cell]) / (self.vol * np.sqrt(k))).astype("float32")

    def follow(self, t: np.ndarray, col: np.ndarray) -> dict:
        b, out = self.b, {}
        entry = b.entry[t, col].astype("float64")
        P = (b.c[t[:, None] + np.arange(1, N + 1), col[:, None]] / entry[:, None] - 1).astype("float32")
        M, m = np.maximum.accumulate(P, axis=1), np.minimum.accumulate(P, axis=1)
        vol = b.vol[t, col]
        for h in RET:
            out[f"ret{h}"] = P[:, h - 1]
        for h in (5, 20, 60):
            out[f"up{h}"], out[f"dn{h}"] = M[:, h - 1], m[:, h - 1]
        day = lambda hit: ((~hit).sum(axis=1) + 1).astype("uint8")             # hits stay hit in M and m; N + 1 = never
        for u in UPS:
            out[f"u{u:g}"] = day(M >= u - 1e-6)
        for d in DOWNS:
            out[f"d{d:g}"] = day(m <= -d + 1e-6)
        for h, k in SIGMAS:
            s = (k * vol * np.sqrt(h))[:, None]
            out[f"u{k}σ{h}"], out[f"d{k}σ{h}"] = day(M >= np.expm1(s)), day(m <= np.expm1(-s))
        for h, (up, _) in BIG.items():                                         # lowest close before the first close at the mark
            f = out[f"u{up:g}"].astype(int)
            low = np.where(f > 1, m[np.arange(len(f)), np.maximum(f - 2, 0)], 0)
            out[f"before{h}"] = np.where(f <= h, np.minimum(low, 0), np.nan).astype("float32")
        er = self.er() if self.stages else None
        for h, k in self.stages:
            now, top = P[:, k - 1], np.maximum(M[:, k - 1], 0)
            unit = vol * np.sqrt(k)
            nxt = b.entry[t + k, col].astype("float64")
            with np.errstate(all="ignore"):
                dd = (1 + now) / (1 + top) - 1
                log = lambda x: np.log1p(np.maximum(x, -0.999)) / unit
                key = f"{h}_{k}"
                out |= {f"cum{key}": log(now), f"mae{key}": log(m[:, k - 1]), f"dd{key}": log(dd), f"cum_pct{key}": now, f"dd_pct{key}": dd, f"mae_pct{key}": m[:, k - 1], f"top_pct{key}": top}
                scale = entry / nxt
                out[f"new{key}"] = (1 + P[:, h - 1]) * scale - 1
                out[f"upafter{key}"], out[f"dnafter{key}"] = (1 + P[:, k:h].max(axis=1)) * scale - 1, (1 + P[:, k:h].min(axis=1)) * scale - 1
                out[f"hold{key}"] = np.where(now > -1, (1 + P[:, h - 1]) / (1 + now) - 1, 0)
                out[f"er{key}"] = er[t + k, col]
        return {k: v if v.dtype == "uint8" else v.astype("float32") for k, v in out.items()}

    def er(self) -> np.ndarray:
        if not hasattr(self, "_er"):
            c = self.b.c
            with np.errstate(all="ignore"):
                self._er = (c - lag(c, 20)) / roll(np.abs(c - lag(c, 1)), 20, "sum")
        return self._er

    def find(self, t: np.ndarray, col: np.ndarray) -> np.ndarray:
        """Row numbers of (day, name) pairs that are rows."""
        key, want = self.t.astype("int64") * self.b.c.shape[1] + self.col, np.asarray(t, "int64") * self.b.c.shape[1] + np.asarray(col)
        i = np.searchsorted(key, want)
        assert (key[np.minimum(i, len(key) - 1)] == want).all()
        return i

    def peers(self, i: np.ndarray) -> np.ndarray:
        """DRAWS rows per event from its own day and fifth."""
        c = self.cell[i]
        u = np.random.default_rng(SEED).random((len(i), DRAWS))
        return self.order[self.first[c][:, None] + (u * self.count[c][:, None]).astype(int)]

    def block(self, i: np.ndarray, h: int) -> np.ndarray:
        return (self.y if h >= 40 else self.q)[i]


def moves(b: Board) -> dict:
    """Past moves in % and in units of the 60-session volatility that ended before the move began."""
    out = {}
    for n in (1, 5, 20, 60):
        with np.errstate(all="ignore"):
            g = b.c / lag(b.c, n)
            out[f"r{n}"] = np.where(np.isfinite(g), g - 1, np.nan).astype("float32")
            z = np.log(g) / (lag(b.vol, n) * np.sqrt(n))
            out[f"z{n}"] = np.where(np.isfinite(z), z, np.nan).astype("float32")
    return out


def slump(b: Board) -> dict:
    """Highest close of the last 60 sessions, the rise that led to it (from the lowest close of the 60 sessions before that
    day) and today's distance from it. The rise is not today's 60-session return."""
    c, T = b.c, b.T
    today = np.broadcast_to(np.arange(T, dtype="int32")[:, None], c.shape)
    best, at = c.copy(), today.copy()
    for i in range(1, 60):
        x = lag(c, i)
        with np.errstate(invalid="ignore"):
            higher = x > best
        best[higher] = x[higher]
        at[higher] = today[higher] - i
    low = roll(c, 60, "min", 60)
    j = np.arange(c.shape[1])[None, :]
    with np.errstate(all="ignore"):
        depth = c / best - 1
        out = {"depth": depth, "prior": best / low[at, j] - 1, "days": today - at,
               "depth_z": np.log(c / best) / (b.vol[at, j] * np.sqrt(np.maximum(today - at, 1)))}
    return {k: v.astype("float32") for k, v in out.items()}


def events(b: Board, r: Rows, mv: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per event with an outcome, what happened to every signal)."""
    ev = bm.states(b.p, least=bm.LOW_WINDOW)
    ev = ev[b.signal[ev["t"], ev["col"]]]
    pull = es.pullbacks(b)
    pull = pull[pull["state"] == "조정"]
    first = lambda hit: np.nonzero(spaced_mask(hit & b.signal))
    with np.errstate(invalid="ignore"):
        burst = mv["z1"] >= 3
        strong = (mv["z20"] >= 2) & ~(lag(mv["z20"], 1) >= 2)
    c = b.c
    first20, back = ev[ev["state"] == "초기"], ev[ev["state"] == "회복"]
    day10, day3, move20 = es.first_days(b, signals=True), first(burst), first(strong)
    grab = lambda t, col, lo, hi: (np.asarray(t, int), np.asarray(col, int), lo, hi)
    found = {"하루 +10%": grab(*day10, c[day10[0] - 1, day10[1]], c[day10]), "하루 3σ": grab(*day3, c[day3[0] - 1, day3[1]], c[day3]),
             "저점 대비 첫 +20%": grab(first20["t"], first20["col"], first20["base"].to_numpy(), c[first20["t"], first20["col"]]), "20일 2σ": grab(*move20, c[move20[0] - 20, move20[1]], c[move20]),
             "+30% 뒤 첫 -10%": grab(pull["t"], pull["col"], c[pull["t"].to_numpy(int), pull["col"].to_numpy(int)], pull["high"].to_numpy()),
             "전고점 회복": grab(back["t"], back["col"], back["base"].to_numpy(), c[back["t"], back["col"]])}
    rows, funnel = [], []
    for name, (t, col, lo, hi) in found.items():
        why, n = np.unique(b.why_not(t, col), return_counts=True)
        funnel += [{"event": name, "what": w or "평가 가능", "n": int(v)} for w, v in zip(why, n)]
        ok = b.live[t, col]
        d = pd.DataFrame({"event": name, "t": t[ok], "col": col[ok], "lo": np.asarray(lo, float)[ok], "hi": np.asarray(hi, float)[ok]})
        d["i"] = r.find(d["t"], d["col"])
        with np.errstate(all="ignore"):              # 0 = the move of the signal is gone, 1 = kept in full (a pullback: 0 = still at its close, 1 = back at the high)
            for h, k in STAGES:
                if h == LAST[EVENTS[name]]:
                    d[f"keep{h}_{k}"] = np.log(c[d["t"] + k, d["col"]] / d["lo"]) / np.log(d["hi"] / d["lo"])
        rows.append(d.replace([inf, -inf], np.nan))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(funnel)


def looks(r: Rows, i: np.ndarray) -> dict:
    y, m = r.y[i], r.money[i]
    return {"전체": np.ones(len(i), bool), "1994–2013": y <= 2013, "2014–2023": y >= 2014, "1999년 제외": y != 1999, "2020년 제외": y != 2020, "1999·2000·2009·2020년 제외": ~np.isin(y, REBOUND),
            "거래대금 500만 달러 이상": m >= 5e6, "거래대금 2,000만 달러 이상": m >= 2e7, "2014–2023, 500만 달러 이상": (y >= 2014) & (m >= 5e6)}


# --------------------------------------------------------------------------- statistics

def parts(x: np.ndarray, w: np.ndarray | None = None) -> np.ndarray:
    """(number, gains counted, sum of gains, sum of losses) per value: all of win, payoff, factor and mean are ratios of their sums."""
    up = x > 0
    a = np.stack([np.ones(len(x)), up, np.where(up, x, 0), np.where(up, 0, -x)], axis=1).astype("float64")
    return a if w is None else a * w[:, None]


def by_block(a: np.ndarray, block: np.ndarray, size: int) -> np.ndarray:
    return np.stack([np.bincount(block, a[:, j], size) for j in range(a.shape[1])], axis=1)


def ratios(s: np.ndarray) -> np.ndarray:
    """mean, win, payoff, factor from sums over the last axis."""
    n, u, g, l = np.moveaxis(s, -1, 0)
    with np.errstate(all="ignore"):
        return np.stack([(g - l) / n, u / n, (g / u) / (l / (n - u)), g / l], axis=-1)


NAMES = ("mean", "win", "payoff", "factor")


def against(x: np.ndarray, xb: np.ndarray, y: np.ndarray, yb: np.ndarray) -> dict:
    """The four numbers of x and of its comparison y, their difference, 95% from resampling the same blocks of time for both."""
    _, all_ = np.unique(np.r_[xb, yb], return_inverse=True)
    size = all_.max() + 1
    a, z = by_block(parts(x), all_[:len(x)], size), by_block(parts(y), all_[len(x):], size)
    pick = np.random.default_rng(SEED).multinomial(size, np.full(size, 1 / size), BOOT).astype(float)
    va, vz, da, dz = ratios(a.sum(axis=0)), ratios(z.sum(axis=0)), ratios(pick @ a), ratios(pick @ z)
    out = {}
    for j, k in enumerate(NAMES):
        lo, hi = np.nanquantile(da[:, j], [.025, .975])
        dl, dh = np.nanquantile(da[:, j] - dz[:, j], [.025, .975])
        out |= {f"{k}_low": lo, f"{k}_high": hi, f"peer_{k}": vz[j], f"diff_{k}": va[j] - vz[j], f"diff_{k}_low": dl, f"diff_{k}_high": dh}
    return out


def describe(r: Rows, i: np.ndarray, x: np.ndarray) -> dict:
    """Distribution, payoff, tail share, cost and concentration of the returns x of rows i."""
    v = payoff(x)
    net = v["mean"] * len(x)
    d = {"n": len(x), "names": len(np.unique(r.col[i])), "days": len(np.unique(r.t[i])), "zero": (x == 0).mean(), **v, "net_over_gross": net / x[x > 0].sum() if (x > 0).any() else np.nan}
    d |= {f"p{int(100 * q)}": np.quantile(x, q) for q in (.05, .10, .25, .75, .90, .95)}
    c = r.cost[i]
    d["cost"] = c.mean()
    for tag, y in [("net", x - c)] + [(f"net{int(1e4 * f)}bp", x - f) for f in FLAT]:
        s = ratios(parts(y).sum(axis=0))
        d |= {f"{tag}_{k}": s[j] for j, k in enumerate(NAMES)}
    best = i[np.argsort(x, kind="stable")[-max(int(round(len(x) * .05)), 1):]]
    years, names = pd.Series(r.y[best]).value_counts(normalize=True), pd.Series(r.col[best]).value_counts(normalize=True)
    d |= {"top5_names": len(names), "top5_busiest_name": names.iloc[0], "top5_year": int(years.index[0]), "top5_year_share": years.iloc[0]} | {f"top5_{y}": years.get(y, 0.0) for y in REBOUND}
    return d


def short(r: Rows, i: np.ndarray, x: np.ndarray, names: int | None = None) -> dict:
    s = ratios(parts(x).sum(axis=0))
    g = x[x > 0]
    return {"n": len(x), "names": len(np.unique(r.col[i])) if names is None else names, **dict(zip(NAMES, s)), "gain": g.mean() if len(g) else np.nan, "loss": x[x <= 0].mean() if (x <= 0).any() else np.nan, "median": np.median(x),
            "p5": np.quantile(x, .05), "p95": np.quantile(x, .95), "top5_gross": np.sort(x)[-max(int(round(len(x) * .05)), 1):].sum() / g.sum() if len(g) else np.nan, "net_mean": (x - r.cost[i]).mean()}


# --------------------------------------------------------------------------- H1. curves without a threshold

class Cells:
    """Peer sums of one outcome per day and fifth, so that a bin is compared with every eligible name of its own days."""

    def __init__(self, r: Rows, key: str):
        self.r, self.x = r, r.x[key]
        self.s = by_block(parts(self.x), r.cell, len(r.cells)) / r.count[:, None]

    def compare(self, i: np.ndarray, h: int) -> dict:
        r = self.r
        block = r.block(i, h)
        u, b = np.unique(block, return_inverse=True)
        a, z = by_block(parts(self.x[i]), b, len(u)), by_block(self.s[r.cell[i]], b, len(u))
        pick = np.random.default_rng(SEED).multinomial(len(u), np.full(len(u), 1 / len(u)), BOOT).astype(float)
        va, vz, da, dz = ratios(a.sum(axis=0)), ratios(z.sum(axis=0)), ratios(pick @ a), ratios(pick @ z)
        out = {}
        for j, k in enumerate(NAMES):
            lo, hi = np.nanquantile(da[:, j] - dz[:, j], [.025, .975])
            out |= {f"peer_{k}": vz[j], f"diff_{k}": va[j] - vz[j], f"diff_{k}_low": lo, f"diff_{k}_high": hi}
        out["mean_low"], out["mean_high"] = np.nanquantile(da[:, 0], [.025, .975])
        return out


def bins(x: np.ndarray, edges) -> np.ndarray:
    return np.searchsorted(np.asarray(edges, float)[1:-1], x, side="right")


def table_curves(r: Rows, mv: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows, marks, kinds = [], [], []
    step = (r.t - r.b.start) % STEP == 0
    cells = {h: Cells(r, f"ret{h}") for h in RET}
    for track, ns, hs, base in (("A", (1, 5), (1, 2, 3, 5, 10), np.ones(len(r.t), bool)), ("B", (20, 60), (10, 20, 40, 60), step)):
        v = {f"{a}{n}": mv[f"{a}{n}"][r.t, r.col] for n in ns for a in "rz"}
        same = base & np.all([np.isfinite(x) for x in v.values()], axis=0)          # one set of rows for % and for units of volatility
        i = np.flatnonzero(same)
        look = {k: m for k, m in looks(r, i).items() if k in ("전체", "2014–2023", "1999·2000·2009·2020년 제외", "거래대금 500만 달러 이상")}
        for axis, x in v.items():
            x = x[i]
            rank = (pd.Series(x).rank(method="average").to_numpy() - 0.5) / len(x)
            for m in MARKS[axis]:
                marks.append({"track": track, "axis": axis, "mark": m, "n": len(x), "beyond": (x >= m).mean() if m > 0 else (x <= m).mean(), "beyond_n": int((x >= m).sum() if m > 0 else (x <= m).sum())})
            for how, value, edges in (("고정 간격", x, EDGES.get(axis, EDGES["z"])), ("백분위", rank, EDGES["rank"])):
                part = bins(value, edges)
                for name, keep in look.items():
                    for j in range(len(edges) - 1):
                        k = np.flatnonzero((part == j) & keep)
                        if len(k) < LEAST:
                            continue
                        e = i[k]
                        who = len(np.unique(r.col[e]))
                        for h in hs:
                            rows.append({"track": track, "axis": axis, "how": how, "bin": j, "from": edges[j], "to": edges[j + 1], "look": name, "h": h, "value_low": x[k].min(), "value_mid": np.median(x[k]), "value_high": x[k].max(),
                                         "vol": np.median(r.vol[e]), "q5": (r.fifth[e] == 5).mean(), **short(r, e, r.x[f"ret{h}"][e], who), **cells[h].compare(e, h)})
        if track == "A":                             # large in %, in units of its own volatility, or in both
            a, z = v["r1"][i] >= .10, v["z1"][i] >= 3
            for name, k in (("둘 다", a & z), ("%만 (원래 크게 움직이던 종목)", a & ~z), ("σ만 (조용하던 종목)", ~a & z)):
                e = i[k]
                if len(e) >= LEAST:
                    for h in RET:
                        kinds.append({"kind": name, "h": h, "vol": np.median(r.vol[e]), "q5": (r.fifth[e] == 5).mean(), "size": np.median(v["r1"][e]), **short(r, e, r.x[f"ret{h}"][e]), **cells[h].compare(e, h)})
    return pd.DataFrame(rows), pd.DataFrame(marks), pd.DataFrame(kinds)


def table_slump(r: Rows, s: dict) -> pd.DataFrame:
    """Rise before the high x today's distance from it, every fifth session."""
    i = np.flatnonzero((r.t - r.b.start) % STEP == 0)
    v = {k: x[r.t[i], r.col[i]] for k, x in s.items()}
    ok = np.isfinite(v["prior"]) & np.isfinite(v["depth"])
    i, v = i[ok], {k: x[ok] for k, x in v.items()}
    prior, rows = bins(v["prior"], PRIOR), []
    cells = {h: Cells(r, f"ret{h}") for h in (10, 20, 60)}
    look = {k: m for k, m in looks(r, i).items() if k in ("전체", "2014–2023", "1999·2000·2009·2020년 제외")}
    for unit, edges in (("depth", DEPTH), ("depth_z", DEPTH_Z)):
        part = np.where(np.isfinite(v[unit]), bins(v[unit], edges), -1)
        for name, keep in look.items():
            for a in range(-1, len(PRIOR) - 1):
                for j in range(len(edges) - 1):
                    k = np.flatnonzero((part == j) & keep & ((prior == a) | (a < 0)))
                    if len(k) < LEAST:
                        continue
                    for h in cells:
                        rows.append({"unit": unit, "prior_from": PRIOR[a] if a >= 0 else -1, "prior_to": PRIOR[a + 1] if a >= 0 else inf, "from": edges[j], "to": edges[j + 1], "look": name, "h": h, "days": np.median(v["days"][k]),
                                     "depth_mid": np.median(v["depth"][k]), "vol": np.median(r.vol[i[k]]), **short(r, i[k], r.x[f"ret{h}"][i[k]]), **cells[h].compare(i[k], h)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- H2. what was reached first

def table_payoffs(r: Rows, ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, e in ev.groupby("event", sort=False):
        whole = e["i"].to_numpy()
        peers = r.peers(whole)
        for look, keep in looks(r, whole).items():
            i, p = whole[keep], peers[keep]
            if len(i) < LEAST:
                continue
            for h in RET if EVENTS[name] == "A" else (5, 10, 20, 40, 60):
                x, y = r.x[f"ret{h}"][i], r.x[f"ret{h}"][p].ravel()
                rows.append({"event": name, "look": look, "h": h, **describe(r, i, x), **against(x, r.block(i, h), y, np.repeat(r.block(i, h), DRAWS)),
                             "peer_median": np.median(y), "peer_p5": np.quantile(y, .05), "peer_p95": np.quantile(y, .95), "peer_top5_gross": payoff(y)["top5_gross"], "peer_top5_net": payoff(y)["top5_net"], "peer_trim5": payoff(y)["trim5"]})
    return pd.DataFrame(rows)


def touch_days(r: Rows, i: np.ndarray, pair, h: int) -> tuple[np.ndarray, np.ndarray]:
    a, z = (f"u{pair[0]}σ{h}", f"d{pair[0]}σ{h}") if isinstance(pair, str) else (f"u{pair[0]:g}", f"d{pair[1]:g}")
    return r.x[a][i].astype(int), r.x[z][i].astype(int)


def first_touch(r: Rows, i: np.ndarray, pair, h: int) -> dict:
    u, d = touch_days(r, i, pair, h)
    up, dn = u <= h, d <= h
    a, z = up & (u < d), dn & (d < u)
    ended = ~up & ~dn & (r.left[i] < h)
    med = lambda x, k: float(np.median(x[k])) if k.any() else np.nan
    return {"up_first": a.mean(), "down_first": z.mean(), "neither": (~up & ~dn & ~ended).mean(), "ended": ended.mean(), "both": (up & dn).mean(), "up_then_down": (a & dn).mean(), "down_then_up": (z & up).mean(),
            "days_up": med(u, a), "days_down": med(d, z), "share_up": a.sum() / max((a | z).sum(), 1)}


def table_touch(r: Rows, ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, e in ev.groupby("event", sort=False):
        whole = e["i"].to_numpy()
        peers = r.peers(whole)
        for look, keep in looks(r, whole).items():
            i, p = whole[keep], peers[keep].ravel()
            if len(i) < LEAST:
                continue
            for h, pairs in PAIRS.items():
                blk = r.block(i, h)
                _, b = np.unique(blk, return_inverse=True)
                size = b.max() + 1
                pick = np.random.default_rng(SEED).multinomial(size, np.full(size, 1 / size), BOOT).astype(float)
                for pair in pairs:
                    label = pair if isinstance(pair, str) else f"+{100 * pair[0]:g}% / -{100 * pair[1]:g}%"
                    s = []
                    for j, bb in ((i, b), (p, np.repeat(b, DRAWS))):
                        u, d = touch_days(r, j, pair, h)
                        a, z = (u <= h) & (u < d), (d <= h) & (d < u)
                        s.append(pick @ by_block(np.stack([a, a | z], axis=1).astype(float), bb, size))
                    with np.errstate(all="ignore"):
                        lo, hi = np.nanquantile(s[0][:, 0] / s[0][:, 1] - s[1][:, 0] / s[1][:, 1], [.025, .975])
                    mine, other = first_touch(r, i, pair, h), first_touch(r, p, pair, h)
                    rows.append({"event": name, "look": look, "h": h, "pair": label, "n": len(i), **mine, **{f"peer_{k}": v for k, v in other.items()}, "diff_share_up": mine["share_up"] - other["share_up"], "diff_low": lo, "diff_high": hi})
    return pd.DataFrame(rows)


def table_room(r: Rows, ev: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(best and worst close, how deep the close went before the big rise, how often a name that fell x still made it)."""
    room, adverse, still = [], [], []
    for name, e in ev.groupby("event", sort=False):
        whole = e["i"].to_numpy()
        peers = r.peers(whole)
        for look, keep in looks(r, whole).items():
            if keep.sum() < LEAST:
                continue
            for who, i in (("사건", whole[keep]), ("같은 날·같은 변동성", peers[keep].ravel())):
                for h in (5, 20, 60):
                    u, d = r.x[f"up{h}"][i], r.x[f"dn{h}"][i]
                    s = r.vol[i] * np.sqrt(h)
                    room.append({"event": name, "look": look, "who": who, "h": h, "n": int(keep.sum()), "names": len(np.unique(r.col[i])), "mfe": np.median(u), "mfe75": np.quantile(u, .75), "mfe95": np.quantile(u, .95), "mae": np.median(d),
                                 "mae25": np.quantile(d, .25), "mae5": np.quantile(d, .05), "mfe_sigma": np.median(np.log1p(u) / s), "mae_sigma": np.median(np.log1p(np.maximum(d, -.999)) / s)}
                                | {f"up{int(100 * k)}": (r.x[f"u{k:g}"][i] <= h).mean() for k in UPS} | {f"dn{int(100 * k)}": (r.x[f"d{k:g}"][i] <= h).mean() for k in DOWNS} | {"ended": (r.left[i] < h).mean()})
                for h, (up, _) in BIG.items():
                    x = r.x[f"before{h}"][i]
                    ok = np.isfinite(x)
                    if ok.sum() >= 30:
                        x = x[ok]
                        adverse.append({"event": name, "look": look, "who": who, "h": h, "target": up, "n": len(i), "reached": ok.mean(), "days": np.median(r.x[f"u{up:g}"][i][ok])}
                                       | {f"p{q}": np.quantile(x, 1 - q / 100) for q in (25, 50, 75, 90, 95)} | {f"beyond{int(100 * k)}": (x <= -k + 1e-6).mean() for k in DOWNS})
                    first = r.x[f"u{up:g}"][i].astype(int)
                    for k in DOWNS:
                        fell = r.x[f"d{k:g}"][i].astype(int)
                        g = (fell <= h) & (first > fell)
                        if g.sum() >= 30:
                            still.append({"event": name, "look": look, "who": who, "h": h, "target": up, "depth": -k, "n": int(g.sum()), "fell": g.mean(), "still": (first[g] <= h).mean(), "day": np.median(fell[g])})
    return pd.DataFrame(room), pd.DataFrame(adverse), pd.DataFrame(still)


# --------------------------------------------------------------------------- H3. the state after k sessions and what was left

def alike(r: Rows, e: pd.DataFrame, h: int, k: int, mv: dict) -> tuple[np.ndarray, np.ndarray]:
    """Remaining return of the ALIKE names whose past looked the same on the day of the decision: same day and volatility
    fifth, no such event in the last h sessions, nearest in the return of k and of 20 sessions (units of volatility)."""
    b = r.b
    s, col = e["t"].to_numpy() + k, e["col"].to_numpy()
    if f"r{k}" not in mv:
        with np.errstate(all="ignore"):
            mv[f"r{k}"] = (b.c / lag(b.c, k) - 1).astype("float32")
    had = np.zeros(b.c.shape, bool)
    for a, j in zip(e["t"], e["col"]):
        had[a:a + h + 1, j] = True
    out, gap = np.full((len(e), ALIKE), np.nan, "float32"), np.full((len(e), 2), np.nan, "float32")
    with np.errstate(all="ignore"):
        ln = {n: np.log1p(np.maximum(mv[f"r{n}"], -.999)) / np.sqrt(n) for n in {k, 20}}
        ok = b.signal & np.isfinite(b.entry) & ~had & np.isfinite(ln[k]) & np.isfinite(ln[20])
        for m, (a, j) in enumerate(zip(s, col)):
            f = b.fifth[a, j]
            if not f:
                continue
            c = np.flatnonzero(ok[a] & (b.fifth[a] == f))
            if len(c) < ALIKE:
                continue
            v = b.vol[a, j]
            g = np.abs(ln[k][a, c] - ln[k][a, j]) + np.abs(ln[20][a, c] - ln[20][a, j])
            near = c[np.argpartition(g, ALIKE - 1)[:ALIKE]]
            out[m] = b.c[a + h - k, near] / b.entry[a, near] - 1
            gap[m] = np.mean(ln[k][a, near] - ln[k][a, j]) / v, np.mean(ln[20][a, near] - ln[20][a, j]) / v
    return out, gap


def lowest(state: np.ndarray, cut: float) -> np.ndarray:
    """The lowest `cut` of the values. Equal values stay together, so the share can differ (names standing at their high all
    have a distance of 0); never everyone."""
    line = np.quantile(state, cut)
    return state <= line if line < state.max() else state < line


def exchange(state: np.ndarray, left: np.ndarray, cut: float, up: np.ndarray, dn: np.ndarray, big: tuple) -> tuple[dict, np.ndarray]:
    """Leaving out the lowest `cut` of the state: which part of the falls and of the rises goes with it."""
    out = lowest(state, cut)
    lo, hi = left <= np.quantile(left, .05), left >= np.quantile(left, .95)
    loss, gain = np.where(left > 0, 0, -left), np.where(left > 0, left, 0)
    share = lambda m: out[m].mean() if m.any() else np.nan
    d = {"removed": out.mean(), "falls_removed": share(lo), "rises_removed": share(hi), "loss_removed": loss[out].sum() / loss.sum(), "gain_removed": gain[out].sum() / gain.sum(),
         "touch_dn_removed": share(dn <= -big[1]), "touch_up_removed": share(up >= big[0])}
    d |= {"balance": d["falls_removed"] - d["rises_removed"], "balance_sum": d["loss_removed"] - d["gain_removed"]}
    return d, np.stack([out & lo, lo, out & hi, hi, np.where(out, loss, 0), loss, np.where(out, gain, 0), gain], axis=1).astype("float64")


def balance(s: np.ndarray) -> np.ndarray:
    with np.errstate(all="ignore"):
        return np.stack([s[..., 0] / s[..., 1] - s[..., 2] / s[..., 3], s[..., 4] / s[..., 5] - s[..., 6] / s[..., 7]], axis=-1)


def after_entry(r: Rows, ev: pd.DataFrame, mv: dict, log=print) -> dict:
    stage, states, trade, reading, overall, private = [], [], [], [], [], []
    for name, e in ev.groupby("event", sort=False):
        h = LAST[EVENTS[name]]
        big, whole = BIG[h], e["i"].to_numpy()
        peers = r.peers(whole)
        for k in (k for a, k in STAGES if a == h):
            key = f"{h}_{k}"
            new = r.x[f"new{key}"]
            left, gap = alike(r, e, h, k, mv)
            fin = np.isfinite(new[whole])
            top, low, gone = r.x[f"top_pct{key}"][whole], r.x[f"mae_pct{key}"][whole], r.left[whole]
            stage.append({"event": name, "k": k, "last": h, "bought": len(whole), "ended_before": (gone < k).mean(), "big_up_already": (top >= big[0]).mean(), "big_down_already": (low <= -big[1]).mean(), "no_next_open": (~fin & (gone >= k)).mean(),
                          "n": int(fin.sum()), "names": e.loc[fin, "col"].nunique(), "alike_found": np.isfinite(left[:, 0]).mean(), "alike_gap_k": np.nanmedian(gap[:, 0]), "alike_gap_20": np.nanmedian(gap[:, 1]),
                          "of_rises_already": (top[r.x[f"up{h}"][whole] >= big[0]] >= big[0]).mean(), "of_falls_already": (low[r.x[f"dn{h}"][whole] <= -big[1]] <= -big[1]).mean()})
            d = {f: e[f"keep{key}"].to_numpy() if f == "keep" else r.x[f"{f}{key}"][whole] for f in FEATURES}
            private.append(pd.DataFrame({"event": name, "k": k, "i": whole, "new": new[whole], "hold": r.x[f"hold{key}"][whole], "alike": np.nanmean(np.where(np.isfinite(left).any(axis=1, keepdims=True), left, 0), axis=1), **{f: v.astype("float32") for f, v in d.items()}}))
            for look, keep in looks(r, whole).items():
                base = keep & fin
                if base.sum() < LEAST:
                    continue
                i, p = whole[base], peers[base].ravel()
                pok = np.isfinite(new[p])
                blk = r.block(i, h)
                pb = np.repeat(blk, DRAWS)
                for what in ("new", "hold"):
                    x, y = r.x[f"{what}{key}"][i], r.x[f"{what}{key}"][p[pok]]
                    overall.append({"event": name, "k": k, "look": look, "what": what, **describe(r, i, x), **against(x, blk, y, pb[pok])})
                full = look in ("전체", "2014–2023", "1999·2000·2009·2020년 제외")
                for f in FEATURES:
                    s = d[f][base]
                    use = np.isfinite(s)
                    if use.sum() < LEAST:
                        continue
                    ii, ss, bb, x = i[use], s[use], blk[use], new[i[use]]
                    up, dn = r.x[f"upafter{key}"][ii], r.x[f"dnafter{key}"][ii]
                    control = f != "keep"
                    if control:
                        ps = r.x[f"{f}{key}"][p]
                        good = pok & np.isfinite(ps)
                        pp, ps, pbb = p[good], ps[good], pb[good]
                        py, pu, pd_ = new[pp], r.x[f"upafter{key}"][pp], r.x[f"dnafter{key}"][pp]
                    if full:
                        edges = np.quantile(ss, [0, .2, .4, .6, .8, 1])
                        part = np.minimum(np.searchsorted(edges[1:-1], ss, side="right"), 4)
                        al = left[base][use]
                        if control:
                            pe = np.quantile(ps, [.2, .4, .6, .8])
                            ppart = np.searchsorted(pe, ps, side="right")
                        for j in range(5):
                            m = part == j
                            if m.sum() < LEAST:
                                continue
                            row = {"event": name, "k": k, "look": look, "feature": f, "part": j + 1, "from": edges[j], "to": edges[j + 1], "cum_mid": np.median(r.x[f"cum_pct{key}"][ii[m]]), "dd_mid": np.median(r.x[f"dd_pct{key}"][ii[m]]), "vol": np.median(r.vol[ii[m]]),
                                   **short(r, ii[m], x[m]), "up_after": (up[m] >= big[0]).mean(), "dn_after": (dn[m] <= -big[1]).mean(), "mfe_after": np.median(up[m]), "mae_after": np.median(dn[m]), "hold_mean": r.x[f"hold{key}"][ii[m]].mean(),
                                   "hold_payoff": ratios(parts(r.x[f"hold{key}"][ii[m]]).sum(axis=0))[2]}
                            a, ab = al[m], np.isfinite(al[m][:, 0])
                            if ab.sum() >= LEAST:             # the same events, only where such names exist
                                v = against(x[m][ab], bb[m][ab], a[ab].ravel(), np.repeat(bb[m][ab], ALIKE))
                                row |= {f"alike_{q.replace('peer_', '')}": z for q, z in v.items() if q.startswith(("peer_", "diff_"))} | {"alike_n": int(ab.sum()), "alike_event_mean": x[m][ab].mean()}
                            if control:
                                c = ppart == j
                                row |= {f"peer_{q}": z for q, z in short(r, pp[c], py[c]).items()} | {"peer_up_after": (pu[c] >= big[0]).mean(), "peer_dn_after": (pd_[c] <= -big[1]).mean()}
                            states.append(row)
                        for cut in CUTS:
                            kept = ~lowest(ss, cut)
                            if abs(kept.mean() - 1 + cut) > 0.05:       # ties: this share cannot be cut
                                continue
                            v, _ = exchange(ss, x, cut, up, dn, big)
                            row = {"event": name, "k": k, "look": look, "feature": f, "cut": cut, **v, "per_year": kept.sum() / len(np.unique(r.y[ii])), **{f"kept_{q}": z for q, z in short(r, ii[kept], x[kept]).items()},
                                   "kept_up_after": (up[kept] >= big[0]).mean(), "kept_dn_after": (dn[kept] <= -big[1]).mean()}
                            if control:
                                row |= {f"peer_{q}": z for q, z in exchange(ps, py, cut, pu, pd_, big)[0].items()}
                            trade.append(row)
                    v, a = exchange(ss, x, THIRD, up, dn, big)
                    _, code = np.unique(np.r_[bb, pbb] if control else bb, return_inverse=True)
                    size = code.max() + 1
                    pick = np.random.default_rng(SEED).multinomial(size, np.full(size, 1 / size), BOOT).astype(float)
                    da = balance(pick @ by_block(a, code[:len(bb)], size))
                    kept = ~lowest(ss, THIRD)
                    lo, hi = np.nanquantile(da, [.025, .975], axis=0)
                    row = {"event": name, "k": k, "look": look, "feature": f, "n": len(ss), "names": len(np.unique(r.col[ii])), "line": np.quantile(ss, THIRD), **v, "balance_low": lo[0], "balance_high": hi[0], "balance_sum_low": lo[1], "balance_sum_high": hi[1],
                           "mean_all": x.mean(), "mean_kept": x[kept].mean(), "mean_removed": x[~kept].mean(), "net_all": (x - r.cost[ii]).mean(), "net_kept": (x - r.cost[ii])[kept].mean(), "payoff_all": ratios(parts(x).sum(axis=0))[2],
                           "payoff_kept": ratios(parts(x[kept]).sum(axis=0))[2], "factor_all": ratios(parts(x).sum(axis=0))[3], "factor_kept": ratios(parts(x[kept]).sum(axis=0))[3]}
                    if control:
                        w, z = exchange(ps, py, THIRD, pu, pd_, big)
                        dz = balance(pick @ by_block(z, code[len(bb):], size))
                        lo, hi = np.nanquantile(da - dz, [.025, .975], axis=0)
                        row |= {f"peer_{q}": u for q, u in w.items()} | {"diff": v["balance"] - w["balance"], "diff_low": lo[0], "diff_high": hi[0], "diff_sum": v["balance_sum"] - w["balance_sum"], "diff_sum_low": lo[1], "diff_sum_high": hi[1]}
                    reading.append(row)
        log(f"  산 뒤의 상태: {name} ({len(whole):,}건)")
    return {"stages": pd.DataFrame(stage), "left": pd.DataFrame(overall), "states": pd.DataFrame(states), "exchange": pd.DataFrame(trade), "reading": judge(pd.DataFrame(reading)), "private": pd.concat(private, ignore_index=True)}


def judge(d: pd.DataFrame) -> pd.DataFrame:
    """The way of reading that was written down before the run. A lead is a hypothesis, not a finding."""
    d = d.copy()
    d["lead"] = ""
    for (_, k, f), g in d.groupby(["event", "k", "feature"]):
        a = g.set_index("look")
        need = ("전체", "2014–2023", "1999·2000·2009·2020년 제외")
        if f in ("keep", "cum_pct") or "diff" not in d or not set(need) <= set(a.index):
            continue
        ok = a.loc["전체", "balance_low"] > 0 and a.loc["전체", "diff_low"] > 0
        steady = all(a.loc[x, "balance"] > 0 and a.loc[x, "diff"] > 0 for x in need[1:])
        d.loc[g.index[g["look"] == "전체"], "lead"] = "가설 후보" if ok and steady else "기간에 따라 뒤집힘" if ok else "근거 부족"
    return d


# --------------------------------------------------------------------------- run

def peak_mb() -> float | None:
    """Largest memory this process has held so far (MB); None where it cannot be read."""
    try:
        import resource
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    except ImportError:
        pass
    try:                                             # Windows: GetProcessMemoryInfo, PeakWorkingSetSize
        import ctypes
        from ctypes import wintypes
        size = ctypes.c_size_t

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD), ("peak", size), ("now", size), *((f"x{i}", size) for i in range(6))]

        c, k = Counters(), ctypes.windll.kernel32
        c.cb = ctypes.sizeof(c)
        k.GetCurrentProcess.restype = wintypes.HANDLE
        k.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD]
        return round(c.peak / 2 ** 20) if k.K32GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(c), c.cb) else None
    except (ImportError, AttributeError, OSError):
        return None


def run(p: bm.Prices, out: Path, label: dict, money: np.ndarray | None = None, log=print, began: float | None = None) -> None:
    began = began or time.time()
    public, private = Path(out) / "public", Path(out) / "private"
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    clock, spent = time.time(), {"자료 읽기": round(time.time() - began, 1)}

    def done(what):
        nonlocal clock
        spent[what] = round(time.time() - clock, 1)
        log(f"[{time.time() - began:5.0f}초] {what} ({peak_mb() or 0:,.0f} MB)")
        clock = time.time()

    save = lambda d, n: d.to_csv(public / f"{n}.csv", index=False, float_format="%.6g")
    none = np.full(p.close.shape, np.nan, "float32")
    b = Board(p, none, none, *bm.volatility(p))
    r, mv = Rows(b, money), moves(b)
    done(f"행 {len(r.t):,}개")
    ev, funnel = events(b, r, mv)
    save(funnel, "funnel")
    done("사건 찾기")
    curves, marks, kinds = table_curves(r, mv)
    for n, d in (("curves", curves), ("marks", marks), ("kinds", kinds), ("slump", table_slump(r, slump(b)))):
        save(d, n)
    done("H1 반응 곡선")
    save(table_payoffs(r, ev), "payoffs")
    save(table_touch(r, ev), "touch")
    for n, d in zip(("room", "adverse", "still"), table_room(r, ev)):
        save(d, n)
    done("H2 최초 도달과 역행")
    t = after_entry(r, ev, mv, log)
    rows = t.pop("private")
    for n, d in t.items():
        save(d, n)
    years = pd.DataFrame([{"event": n, "year": int(y), "n": len(g), **{f"ret{h}": r.x[f"ret{h}"][g["i"]].mean() for h in (5, 60)}} for n, e in ev.groupby("event", sort=False) for y, g in e.groupby(r.y[e["i"]])])
    save(years, "years")
    done("H3 산 뒤의 갈림")
    ev = ev.assign(symbol=p.symbols[ev["col"]], date=p.dates[ev["t"]])
    ev.to_parquet(private / "events.parquet")
    rows.to_parquet(private / "after.parquet")
    (public / "meta.json").write_text(json.dumps({"task": "C-08", "version": "v1", **label, "symbols": len(p.symbols), "symbols_in_rows": int(len(np.unique(r.col))), "rows": len(r.t), "sessions": int((p.dates >= bm.START).sum()), "from": bm.START, "to": bm.END,
                                                  "events": {k: int(v) for k, v in ev["event"].value_counts(sort=False).items()}, "seconds": round(time.time() - began, 1), "seconds_by_part": spent, "peak_memory_mb": peak_mb(), "seed": SEED, "draws": DRAWS, "alike": ALIKE,
                                                  "bootstrap": BOOT, "smallest_group": LEAST, "holdout_2024_used": False, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, ensure_ascii=False, indent=2), encoding="utf-8")
    if find_spec("matplotlib") and find_spec("lab.asym_figures"):
        from .asym_figures import write_figures
        write_figures(public, public / "figures")
    done("저장과 그림")
    log(f"끝: {public}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="문턱 없는 반응 곡선 · 최초 도달 순서 · 산 뒤의 갈림 (group 0의 탐색)")
    ap.add_argument("--panel", type=Path)
    ap.add_argument("--eligible", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry", action="store_true", help="가상 가격으로 계산 과정만 확인")
    ap.add_argument("--code", default="", help="실행한 커밋 (기록용)")
    a = ap.parse_args(argv)
    if a.dry:
        return run(bm.dry_prices(260, 3200), a.out, {"source": "synthetic"})
    if not a.panel or not a.eligible:
        ap.error("--panel 과 --eligible 이 필요합니다 (또는 --dry)")
    began = time.time()
    p = es.load_group(a.panel, a.eligible, 0)
    run(p, a.out, {"source": "CRSP panel_daily3000", "sample": "group 0 of 10", "code": a.code}, ec.money_of(a.panel, p), began=began)


if __name__ == "__main__":
    main()
