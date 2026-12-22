"""두 시간축에서 수익 기회가 남아 있는 곳 관찰 (C-05). Observation only: no strategy, no exit rule, no cost, no pass mark.

    python -m lab.edge_study --panel DIR --eligible FILE --out DIR      # CRSP, the common sample (group 0)
    python -m lab.edge_study --etf | --dry --out DIR

Same sample as lab/bigmove_study.py. Four readings:

A0 before a jump   What did a name look like before a move of 20% within five sessions, up or down? Up and down are
                   always counted side by side: a sign that raises both says "large move", not "up".
A1 the first day   Buying while the move is happening: the price touches a level fixed the evening before (previous
                   close plus k usual days, or the highest high of 20/60 sessions). Fill = the level, or the open when
                   the open is already above it. Split into fill -> close of that day -> next open -> five sessions, so
                   that what an order at the next open gives up is visible. Without drift, fill -> close averages zero.
A2 after the day   First day of +10% or more: does it go on for days or end there, by what the day itself looked like.
B  inside a trend  Names by their return from 60 to 5 sessions ago and by the last five sessions; pullbacks inside a
                   trend by how much of the fall the market explains, and the first turn up after them.
N  one-day share   G131: rises made mostly in one day against the others, directly, inside the same bin of rise,
                   volatility and speed; and what leaving them out removes (losers and winners).

One clock: entry = the normal open (volume above zero) of the next session, closes only, 5/20/60 sessions. A series
that ends keeps its last close (delisting return included). `rel` = minus the mean of all eligible names of the same
day and the same fifth of 60-day volatility on the same clock.

`--confirm` asks three pre-written questions (`questions`) of the other nine groups. It is the single confirmation
described in docs/research/lab/2026-12-22_edge_01.md and needs the user's approval first. `--rehearse` = group 0.

Output: out/public = counts, means, intervals (no symbol). Nothing per stock is written.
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
from . import path_study as ps
from .bigmove_study import SEED, Prices

H = (5, 20, 60)
STEP = 5                         # sessions between two looks at every name (A0, B)
JUMP = 0.20                      # A0: a move of this size within five sessions
DAY = 0.10                       # A2 and the profile: a day of this size
GAP = 20                         # sessions between two events of one name
ONE_DAY = 0.5                    # N: a rise is "one-day" when its largest day is at least this share of it
RISE_EDGES = {"초기": (0.225, 0.25, 0.30, 0.40), "5일": (0.17, 0.20, 0.25, 0.35), "60일": (0.325, 0.35, 0.40, 0.50)}
SPEED_EDGES = (5, 10, 20, 40)
PULL_SHARE = 0.25                # B: the same question inside a trend; half of the rises before a pullback are below it
GONE = 120                       # the series ends within this many sessions (known only later)
BASE = {"초기": 0.20, "5일": 0.15, "60일": 0.30}


# --------------------------------------------------------------------------- matrices

def roll(x: np.ndarray, n: int, how: str, least: int | None = None) -> np.ndarray:
    return getattr(pd.DataFrame(x).rolling(n, min_periods=least or n), how)().to_numpy("float32")


def lag(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full_like(x, np.nan, dtype="float32")
    if n >= 0:
        out[n:] = x[:len(x) - n]
    else:
        out[:n] = x[-n:]
    return out


class Board:
    """Everything that is needed as sessions x symbols, float32."""

    def __init__(self, p: Prices, high: np.ndarray, low: np.ndarray, vol: np.ndarray, fifth: np.ndarray):
        self.p, self.high, self.low, self.vol, self.fifth = p, high, low, vol, fifth
        T = len(p.dates)
        self.T = T
        self.c = pd.DataFrame(p.close).ffill().to_numpy("float32")
        self.normal = np.isfinite(p.open) & (p.open > 0) & (p.volume > 0)
        self.last = ps.last_rows(p)
        with np.errstate(all="ignore"):
            self.g = np.log(self.c / lag(self.c, 1))
        self.g[~np.isfinite(self.g)] = np.nan
        entry = lag(np.where(self.normal, p.open, np.nan), -1)
        self.entry = entry
        self.fwd, self.up, self.dn = {}, {}, {}
        for h in H:
            with np.errstate(all="ignore"):
                self.fwd[h] = lag(self.c, -h) / entry - 1
                self.up[h] = lag(roll(self.c, h, "max"), -h) / entry - 1
                self.dn[h] = lag(roll(self.c, h, "min"), -h) / entry - 1
        self.start = int(np.searchsorted(p.dates, pd.Timestamp(bm.START)))
        self.live = p.eligible & (fifth > 0) & np.isfinite(self.fwd[60])     # one common sample for the three windows
        self.live[:self.start] = False
        self.mean = {h: self.cell_mean(self.fwd[h]) for h in H}
        d = p.dates
        self.quarter, self.year = np.asarray(d.year * 4 + d.quarter), np.asarray(d.year)

    def cell_mean(self, x: np.ndarray) -> np.ndarray:
        """Mean over the eligible names of a day and volatility fifth: T x 6 (column = fifth)."""
        out = np.full((self.T, 6), np.nan)
        for q in range(1, 6):
            m = self.live & (self.fifth == q) & np.isfinite(x)
            n = m.sum(axis=1)
            out[:, q] = np.where(n >= 5, np.where(m, x, 0.0).sum(axis=1, dtype="float64") / np.maximum(n, 1), np.nan)
        return out

    def rel(self, h: int, t: np.ndarray, col: np.ndarray, fifth: np.ndarray | None = None) -> np.ndarray:
        return self.fwd[h][t, col] - self.mean[h][t, self.fifth[t, col] if fifth is None else fifth]

    def outcome(self, t: np.ndarray, col: np.ndarray) -> pd.DataFrame:
        d = {"t": t, "col": col, "q": self.quarter[t], "y": self.year[t], "fifth": self.fifth[t, col]}
        for h in H:
            d |= {f"ret{h}": self.fwd[h][t, col], f"rel{h}": self.rel(h, t, col), f"up{h}": self.up[h][t, col], f"dn{h}": self.dn[h][t, col]}
        d["gone"] = (self.last[col] < self.T - 1) & (self.last[col] - t <= GONE)
        return pd.DataFrame(d)


def spaced_mask(hit: np.ndarray, gap: int = GAP) -> np.ndarray:
    out = np.zeros_like(hit)
    for j in np.flatnonzero(hit.any(axis=0)):
        out[bm.spaced(np.flatnonzero(hit[:, j]), gap), j] = True
    return out


# --------------------------------------------------------------------------- statistics

def interval(x: np.ndarray, block: np.ndarray, boot: int = 1000, level: float = 0.95) -> tuple[float, float, float]:
    """(mean, low, high): 95% from resampling whole blocks of time."""
    x, ok = np.asarray(x, "float64"), np.isfinite(x)
    if ok.sum() < 30:
        return (float(x[ok].mean()) if ok.any() else np.nan), np.nan, np.nan
    g = pd.DataFrame({"x": x[ok], "b": np.asarray(block)[ok]}).groupby("b")["x"].agg(["sum", "count"]).to_numpy()
    s = g[np.random.default_rng(SEED).integers(0, len(g), (boot, len(g)))].sum(axis=1)
    lo, hi = np.quantile(s[:, 0] / s[:, 1], [(1 - level) / 2, (1 + level) / 2])
    return float(g[:, 0].sum() / g[:, 1].sum()), float(lo), float(hi)


def block_of(d: pd.DataFrame, h: int) -> np.ndarray:
    return d["y" if h == 60 else "q"].to_numpy()       # 60 sessions reach into the next quarter


def line(d: pd.DataFrame, **key) -> dict:
    """Size, frequency, room and adverse move of one group."""
    r = {**key, "n": len(d), "per_year": len(d) / max(d["y"].nunique(), 1) if len(d) else 0}
    for h in H:
        r[f"ret{h}"], r[f"median{h}"] = d[f"ret{h}"].mean(), d[f"ret{h}"].median()
        r[f"rel{h}"], r[f"rel{h}_low"], r[f"rel{h}_high"] = interval(d[f"rel{h}"], block_of(d, h))
        r[f"up{h}"], r[f"dn{h}"] = d[f"up{h}"].median(), d[f"dn{h}"].median()
    r |= {"up5_10": (d["up5"] >= 0.10).mean(), "dn5_10": (d["dn5"] <= -0.10).mean(), "up60_30": (d["up60"] >= 0.30).mean(), "dn60_20": (d["dn60"] <= -0.20).mean(),
          "gone": d["gone"].mean()}
    return r


def thirds_in(x: np.ndarray, cell: np.ndarray, k: int = 3) -> np.ndarray:
    """1..k by rank of x inside its cell, 0 where x is missing."""
    r = pd.Series(np.where(np.isfinite(x), x, np.nan)).groupby(cell).rank(pct=True, method="average").to_numpy()
    return np.where(np.isfinite(r), np.minimum(np.ceil(r * k), k), 0).astype(int)


# --------------------------------------------------------------------------- A0. before a jump

BEFORE = {"contraction": "변동성 수축 (10일 / 60일)", "narrow": "하루 폭 수축 (5일 / 60일)", "volume": "거래량 (5일 / 50일)", "updown": "오른 날 거래량의 몫 (20일)",
          "r5": "5일 수익률", "r20": "20일 수익률", "r60": "60일 수익률", "er20": "ER20 (부호 있음)", "te20": "TE20 (부호 있음)", "high": "52주 고가까지 거리",
          "past_day": "최근 60일 최대 하루 상승", "clv": "종가 위치 (5일 평균)", "size": "시총 순위 (클수록 작은 회사)"}


def before(b: Board) -> dict:
    """What was visible at the close of each day."""
    p, c, g = b.p, b.c, b.g
    with np.errstate(all="ignore"):
        r = {n: c / lag(c, n) - 1 for n in (5, 20, 60)}
        width = (b.high - b.low) / c
        v = np.where(p.volume > 0, p.volume, np.nan).astype("float32")
        moves = np.abs(c - lag(c, 1))
        er = (c - lag(c, 20)) / roll(moves, 20, "sum")       # with its sign: the usual max(., 0) ties every falling name
        x = {"contraction": roll(g, 10, "std", 8) / b.vol, "narrow": roll(width, 5, "mean", 4) / roll(width, 60, "mean", 40),
             "volume": roll(v, 5, "mean", 4) / roll(v, 50, "mean", 40), "updown": roll(np.where(g > 0, v, 0), 20, "sum", 20) / roll(v, 20, "sum", 15),
             "r5": r[5], "r20": r[20], "r60": r[60], "er20": er, "te20": r[20] * np.abs(er), "high": distance(b),
             "past_day": roll(g, 60, "max", 40), "clv": roll(np.where(b.high > b.low, (p.close - b.low) / (b.high - b.low), np.nan), 5, "mean", 3)}
    if p.cap_rank is not None:
        x["size"] = p.cap_rank
    return x


def table_before(b: Board, x: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    on = np.zeros(b.T, bool)
    on[b.start::STEP] = True
    t, col = np.nonzero(b.live & on[:, None])
    d = b.outcome(t, col)
    d["jump"], d["crash"] = d["up5"] >= JUMP, d["dn5"] <= -JUMP
    base = pd.DataFrame([{"fifth": int(q), "n": len(g), "jump": g["jump"].mean(), "crash": g["crash"].mean(), "ret5": g["ret5"].mean(), "vol": float(np.median(b.vol[t[g.index], col[g.index]]))}
                         for q, g in d.groupby("fifth")])
    cell = t.astype("int64") * 10 + d["fifth"].to_numpy()
    rows = []
    for k, label in BEFORE.items():
        if k not in x:
            continue
        part = thirds_in(x[k][t, col], cell)
        whole = d[part > 0]
        for i, name in ((1, "낮음"), (2, "가운데"), (3, "높음")):
            g = d[part == i]
            row = {"feature": k, "label": label, "third": name, "n": len(g), "jump": g["jump"].mean(), "crash": g["crash"].mean(),
                   "jump_lift": g["jump"].mean() / whole["jump"].mean(), "crash_lift": g["crash"].mean() / whole["crash"].mean()}
            for h in H:
                row[f"rel{h}"], row[f"rel{h}_low"], row[f"rel{h}_high"] = interval(g[f"rel{h}"], block_of(g, h))
            # balance: up share among the large moves, against the same share of all names
            y = np.where(g["jump"] & ~g["crash"], 1.0, np.where(g["crash"] & ~g["jump"], 0.0, np.nan))
            row["up_share"], row["up_share_low"], row["up_share_high"] = interval(y, g["q"])
            rows.append(row)
    return base, pd.DataFrame(rows)


def table_profile(b: Board) -> pd.DataFrame:
    """The 20 sessions before and after the first day of +10% / -10% in 60 sessions, against eligible names of the same day and volatility fifth."""
    g = np.where(b.normal, b.g, np.nan)
    move, v = np.abs(g), np.where(b.p.volume > 0, b.p.volume, np.nan).astype("float32")
    usual = {"거래량": lag(roll(v, 50, "mean", 30), 21), "하루 움직임": lag(roll(move, 50, "mean", 30), 21)}
    rows = []
    ok = np.r_[np.zeros((1, b.live.shape[1]), bool), b.live[:-1]]        # visible universe and fifth of the evening before
    f = np.r_[np.zeros((1, b.fifth.shape[1]), "uint8"), b.fifth[:-1]]
    for side, hit in (("급등", g >= np.log(1 + DAY)), ("급락", g <= np.log(1 - DAY))):
        t, col = np.nonzero(spaced_mask(hit & ok, 60))
        keep = (t > 80) & (t < b.T - 25)
        t, col = t[keep], col[keep]
        q = f[t, col]
        rng = np.random.default_rng(SEED)
        mate = np.full(len(t), -1)
        for (day, z), i in pd.Series(np.arange(len(t))).groupby([t, q]):
            pool = np.flatnonzero(ok[day] & (f[day] == z))
            pool = pool[~np.isin(pool, col[i])]
            if len(pool):
                mate[i] = rng.choice(pool, len(i))
        t, col, mate = t[mate >= 0], col[mate >= 0], mate[mate >= 0]
        for k in range(-20, 21):
            row = {"side": side, "day": k, "n": len(t)}
            for name, raw in (("거래량", v), ("하루 움직임", move)):
                for tag, cc in (("", col), ("_random", mate)):
                    with np.errstate(all="ignore"):
                        row[name + tag] = float(np.nanmedian(raw[t + k, cc] / usual[name][t, cc]))
            for tag, cc in (("", col), ("_random", mate)):
                with np.errstate(all="ignore"):
                    a = b.c[t + k, cc] / b.c[t - 21, cc] - 1 if k < 0 else b.c[t + k, cc] / b.c[t, cc] - 1
                row["누적" + tag] = float(np.nanmean(a))
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- A1. buying while it happens

def levels(b: Board) -> dict:
    """Price levels known at the previous close; a name must have closed below the level."""
    c1, s = lag(b.p.close, 1), lag(b.vol, 1)
    out = {"평소 하루의 1배": c1 * np.exp(s), "평소 하루의 2배": c1 * np.exp(2 * s), "평소 하루의 3배": c1 * np.exp(3 * s), "+5%": c1 * 1.05, "+10%": c1 * 1.10}
    for n in (20, 60):
        top = lag(roll(b.high, n, "max", n), 1)
        out[f"{n}일 최고가"] = np.where(c1 < top, top, np.nan)
    return out


def table_touch(b: Board, x: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(one row per level x way of filling, by what was visible the evening before, room inside later 5-day rises)."""
    p = b.p
    ready = np.r_[np.zeros((1, b.live.shape[1]), bool), (p.eligible & (b.fifth > 0))[:-1]] & b.normal
    ready[:b.start] = False
    ready[-6:] = False
    rows, sub, kept = [], [], {}
    traded = np.isfinite(b.high) & np.isfinite(p.close)
    evening = {k: lag(x[k], 1) for k in ("contraction", "r60", "high", "volume")}
    for name, L in levels(b).items():
        with np.errstate(invalid="ignore"):
            hit = ready & traded & (b.high >= L)
        t, col = np.nonzero(spaced_mask(hit))
        fill = np.maximum(p.open[t, col], L[t, col]).astype("float64")
        f0 = b.fifth[t - 1, col]
        d = pd.DataFrame({"t": t, "col": col, "q": b.quarter[t], "y": b.year[t], "gap": p.open[t, col] >= L[t, col], "size": fill / b.c[t - 1, col] - 1,
                          "day": p.close[t, col] / fill - 1, "night": b.entry[t, col] / b.c[t, col] - 1, "c1": b.c[t + 1, col] / fill - 1, "c5": b.c[t + 5, col] / fill - 1,
                          "after": b.c[t + 5, col] / b.entry[t, col] - 1})
        path = np.stack([b.c[t + i, col] for i in range(6)]) / fill - 1
        d["best"], d["worst"], d["low"] = path.max(axis=0), path.min(axis=0), np.minimum(path.min(axis=0), 0)
        with np.errstate(all="ignore"):
            d["place"] = (p.close[t, col] - b.low[t, col]) / (b.high[t, col] - b.low[t, col])
        ref = np.full((b.T, 6), np.nan)                          # the same five closes, everyone in the fifth of the evening before
        with np.errstate(all="ignore"):
            r = lag(b.c, -5) / b.c - 1
        for q in range(1, 6):
            m = ready & (np.r_[np.zeros((1, b.fifth.shape[1]), "uint8"), b.fifth[:-1]] == q) & np.isfinite(r)
            n = m.sum(axis=1)
            ref[:, q] = np.where(n >= 5, np.where(m, r, 0).sum(axis=1, dtype="float64") / np.maximum(n, 1), np.nan)
        d["later"] = b.c[t + 5, col] / b.c[t, col] - 1 - ref[t, f0]
        kept[name] = d
        for way, g in (("전체", d), ("장중 통과", d[~d["gap"]]), ("시가가 이미 위", d[d["gap"]])):
            row = {"level": name, "way": way, "n": len(g), "per_year": len(g) / max(d["y"].nunique(), 1), "size": g["size"].median()}
            for k in ("day", "night", "c1", "c5", "after", "later"):
                row[k], row[f"{k}_low"], row[f"{k}_high"] = interval(g[k], g["q"])
            row |= {"day_median": g["day"].median(), "c5_median": g["c5"].median(), "day_up": (g["day"] > 0).mean(), "best": g["best"].median(), "worst": g["worst"].median(),
                    "best10": (g["best"] >= 0.10).mean(), "worst10": (g["worst"] <= -0.10).mean(), "best20": (g["best"] >= 0.20).mean(), "worst20": (g["worst"] <= -0.20).mean()}
            rows.append(row)
        if name in ("평소 하루의 2배", "+5%", "60일 최고가"):
            cell = np.asarray(d["y"]) * 10 + f0
            for k, e in evening.items():
                part = thirds_in(e[t, col], cell)
                for i, third in ((1, "낮음"), (3, "높음")):
                    g = d[part == i]
                    row = {"level": name, "feature": k, "label": BEFORE[k], "third": third, "n": len(g)}
                    for m in ("day", "c5", "later"):
                        row[m], row[f"{m}_low"], row[f"{m}_high"] = interval(g[m], g["q"])
                    sub.append(row | {"best10": (g["best"] >= 0.10).mean(), "worst10": (g["worst"] <= -0.10).mean()})
    # outcome known: of the later five-day rises, how much was still ahead at each point of the first day
    w = bm.waves(p, b.vol, 5)
    room = []
    L = levels(b)
    for name in ("평소 하루의 2배", "+5%", "+10%"):
        r = []
        for col, s, k in w[["col", "start", "peak"]].itertuples(index=False):
            z = np.flatnonzero(b.high[s + 1:k + 1, col] >= L[name][s + 1:k + 1, col])
            if not len(z) or not np.isfinite(p.open[s + 1 + z[0], col]):
                continue
            i = s + 1 + int(z[0])
            fill, top = max(p.open[i, col], L[name][i, col]), b.c[k, col]
            e = p.open[i + 1, col] if i + 1 <= k and b.normal[i + 1, col] else np.nan
            r.append((np.log(top / b.c[s, col]), np.log(top / fill), np.log(top / e) if np.isfinite(e) else 0.0, i == k))
        r = np.array(r, float)
        if len(r):
            room.append({"level": name, "waves": len(w), "touched": len(r), "whole": np.median(np.expm1(r[:, 0])), "at_touch": np.median(np.expm1(r[:, 1])),
                         "at_next_open": np.median(np.expm1(r[:, 2])), "peak_same_day": r[:, 3].mean(), "share_touch": np.median(r[:, 1] / r[:, 0]), "share_next": np.median(r[:, 2] / r[:, 0])})
    return pd.DataFrame(rows), pd.DataFrame(sub), pd.DataFrame(room)


# --------------------------------------------------------------------------- a stricter baseline

def beside(b: Board, x: np.ndarray, t: np.ndarray, col: np.ndarray, k: int = 3) -> dict:
    """Return minus the mean of the eligible names of the same day, volatility fifth and third of `x`: what an event adds
    to the position it is in."""
    tt, cc = np.nonzero(b.live)
    cell = tt.astype("int64") * 10 + b.fifth[tt, cc]
    part = np.zeros(b.live.shape, "int8")
    part[tt, cc] = thirds_in(x[tt, cc], cell, k)
    out, mine = {}, part[t, col]
    key = cell * 10 + part[tt, cc]
    want = (t.astype("int64") * 10 + b.fifth[t, col]) * 10 + mine
    for h in H:
        g = pd.Series(b.fwd[h][tt, cc].astype("float64")).groupby(key).agg(["mean", "count"])
        m = g["mean"].where(g["count"] >= 5).reindex(want).to_numpy()
        out[h] = np.where(mine > 0, b.fwd[h][t, col] - m, np.nan)
    return out


def add_looks(b: Board, d: pd.DataFrame, x: np.ndarray, t: np.ndarray, col: np.ndarray) -> pd.DataFrame:
    """beside{h}: against names in the same position; late{h}: entry one session later on the same clock."""
    for h, v in beside(b, x, t, col).items():
        d[f"beside{h}"] = v
    nxt = np.minimum(t + 1, b.T - 1)
    for h in H:
        d[f"late{h}"] = np.where(b.live[nxt, col], b.rel(h, nxt, col), np.nan)
    return d


def looks_line(d: pd.DataFrame, **key) -> dict:
    r = line(d, **key)
    for k in ("beside", "late"):
        for h in H:
            r[f"{k}{h}"], r[f"{k}{h}_low"], r[f"{k}{h}_high"] = interval(d[f"{k}{h}"], block_of(d, h))
    return r


# --------------------------------------------------------------------------- A2. one day, or several

DAY_FEATURES = {"size": "그날 상승폭 / 평소 변동성", "clv": "종가 위치 (고가 근처 = 1)", "gap": "밤사이 갭의 몫", "volume": "거래량 / 이전 50일", "r60": "직전 60일 수익률", "contraction": "직전 변동성 수축",
                "high": "종가의 52주 고가까지 거리", "market": "그날 SPY 수익률"}


def first_days(b: Board) -> tuple[np.ndarray, np.ndarray]:
    """First day of +10% in 20 sessions."""
    with np.errstate(invalid="ignore"):
        hit = (b.g >= np.log(1 + DAY)) & b.normal & b.live
    t, col = np.nonzero(spaced_mask(hit))
    return t[t > 0], col[t > 0]


def distance(b: Board) -> np.ndarray:
    """Close against the highest close of 252 sessions."""
    return b.c / roll(b.c, 252, "max", 120) - 1


def table_day(b: Board, x: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """The first +10% day: what followed, and by what the day looked like."""
    p = b.p
    t, col = first_days(b)
    d = b.outcome(t, col)
    close = b.c[t, col]
    path = np.stack([b.c[np.minimum(t + i, b.T - 1), col] for i in range(1, 6)]) / close - 1
    back = b.c[t - 1, col] / close - 1
    more = (path >= DAY).any(axis=0)
    undone = (path <= back + 1e-9).any(axis=0)
    first = lambda z: np.where(z.any(axis=0), z.argmax(axis=0), 9)
    d["kind"] = np.where(first(path >= DAY) < first(path <= back + 1e-9), "이어짐", np.where(undone, "되돌림", "멈춤"))
    d["more"] = more
    v = np.where(p.volume > 0, p.volume, np.nan)
    spy = np.r_[np.nan, p.spy[1:] / p.spy[:-1] - 1]
    with np.errstate(all="ignore"):
        usual = lag(roll(v, 50, "mean", 30), 1)
        f = {"size": b.g[t, col] / b.vol[t - 1, col], "clv": (p.close[t, col] - b.low[t, col]) / (b.high[t, col] - b.low[t, col]),
             "gap": np.log(p.open[t, col] / b.c[t - 1, col]) / b.g[t, col], "volume": v[t, col] / usual[t, col], "r60": x["r60"][t - 1, col],
             "contraction": x["contraction"][t - 1, col], "high": x["high"][t, col], "market": spy[t]}
    kinds = pd.DataFrame([line(g, kind=k, share=len(g) / len(d)) for k, g in d.groupby("kind")] + [line(d, kind="전체", share=1.0)])
    rows = []
    cell = d["y"].to_numpy() * 10 + b.fifth[t - 1, col]
    for k, label in DAY_FEATURES.items():
        part = thirds_in(np.asarray(f[k], float), cell)
        for i, third in ((1, "낮음"), (2, "가운데"), (3, "높음")):
            g = d[part == i]
            rows.append(line(g, feature=k, label=label, third=third, median_value=float(np.nanmedian(np.asarray(f[k], float)[part == i])) if (part == i).any() else np.nan)
                        | {"goes_on": (g["kind"] == "이어짐").mean(), "undone": (g["kind"] == "되돌림").mean()})
    d = add_looks(b, d, x["high"], t, col)
    d["high"], d["heavy"] = f["high"], f["volume"] >= 3
    return kinds, pd.DataFrame(rows), table_near(d)


def table_near(d: pd.DataFrame) -> pd.DataFrame:
    """The first +10% day by its distance to the 52-week high."""
    near = []
    for lo, hi, name in ((-0.02, 1, "52주 고가에서 2% 안"), (-0.10, -0.02, "2–10% 아래"), (-0.30, -0.10, "10–30% 아래"), (-1, -0.30, "30% 넘게 아래")):
        e = d[(d["high"] >= lo) & (d["high"] < hi)]
        heavy = {"거래량 3배 이상": e[e["heavy"]], "거래량 3배 미만": e[~e["heavy"]]} if "heavy" in e else {}
        looks = {"전체": e, **heavy, "1994–2003": e[e["y"] <= 2003],
                 "2004–2013": e[(e["y"] > 2003) & (e["y"] <= 2013)], "2014–2023": e[e["y"] > 2013], "120일 안에 사라진 종목 제외 (사후)": e[~e["gone"]]}
        near += [looks_line(g, place=name, look=k) for k, g in looks.items() if len(g) >= 30]
    return pd.DataFrame(near)


# --------------------------------------------------------------------------- B. inside a trend

def table_trend(b: Board) -> pd.DataFrame:
    """Five by five: the return from 60 to 5 sessions ago (rows) and of the last five sessions (columns), ranked inside the day."""
    on = np.zeros(b.T, bool)
    on[b.start::STEP] = True
    with np.errstate(all="ignore"):
        m, r5 = lag(b.c, 5) / lag(b.c, 60) - 1, b.c / lag(b.c, 5) - 1
    t, col = np.nonzero(b.live & on[:, None] & np.isfinite(m) & np.isfinite(r5))
    d = b.outcome(t, col)
    cell = t.astype("int64")
    d["trend"] = thirds_in(m[t, col], cell, 5)
    d["short"] = thirds_in(r5[t, col], cell * 10 + d["trend"].to_numpy(), 5)
    d["m"], d["r5"] = m[t, col], r5[t, col]
    rows = []
    for (i, j), g in d.groupby(["trend", "short"]):
        rows.append(line(g, trend=int(i), short=int(j), m=g["m"].median(), r5=g["r5"].median()))
    for i, g in d.groupby("trend"):
        rows.append(line(g, trend=int(i), short=0, m=g["m"].median(), r5=g["r5"].median()))
    return pd.DataFrame(rows)


def pullbacks(b: Board, rise: float = 0.30, depth: float = 0.10, wait: int = 20) -> pd.DataFrame:
    """In a name whose 60-session high stood `rise` above the lowest close of the 60 sessions before it: the first close
    10% below that high (state 조정), and the first later close above the highs of the last five sessions while the low
    before the rise still holds (state 돌아섬, at most `wait` sessions later)."""
    p, c = b.p, b.c
    rows = []
    for j in range(c.shape[1]):
        ok = np.flatnonzero(b.live[:, j])
        if not len(ok):
            continue
        x = c[:, j].astype("float64")
        top = pd.Series(x).rolling(60, min_periods=60).max().to_numpy()
        five = pd.Series(b.high[:, j].astype("float64")).rolling(5, min_periods=4).max().shift(1).to_numpy()
        with np.errstate(invalid="ignore"):
            deep = x <= (1 - depth) * top
        cross = np.flatnonzero(deep & ~np.r_[True, deep[:-1]] & b.live[:, j])
        seen = -1
        for t in cross:
            a = t - 59 + int(np.nanargmax(x[t - 59:t + 1])) if t >= 120 else -1
            if a < 60 or a <= seen:
                continue
            lo = a - 60 + int(np.nanargmin(x[a - 60:a + 1]))
            if not x[a] / x[lo] - 1 >= rise:
                continue
            seen = a
            rows.append(("조정", j, t, a, lo, x[a], x[lo], t))
            for k in range(t + 1, min(t + wait, b.T - 1) + 1):
                if x[k] <= x[lo] or x[k] > x[a]:
                    break
                if x[k] > five[k]:
                    if b.live[k, j]:
                        rows.append(("돌아섬", j, k, a, lo, x[a], x[lo], t))
                    break
    return pd.DataFrame(rows, columns=["state", "col", "t", "top", "low", "high", "base", "seen"])


def pullback_events(b: Board) -> pd.DataFrame:
    e = pullbacks(b)
    if e.empty:
        return e
    t, col = e["t"].to_numpy(), e["col"].to_numpy()
    d = pd.concat([e[["state", "top", "low", "high", "base", "seen"]].reset_index(drop=True), b.outcome(t, col)], axis=1)
    spy = pd.Series(np.log(b.p.spy)).ffill().to_numpy()
    s = np.r_[np.nan, np.diff(spy)].astype("float32")[:, None]
    with np.errstate(all="ignore"):
        cov = roll(b.g * s, 250, "mean", 120) - roll(b.g, 250, "mean", 120) * roll(np.where(np.isfinite(b.g), s, np.nan), 250, "mean", 120)
        beta = cov / roll(np.broadcast_to(s, b.g.shape), 250, "var", 120)
    top, seen = d["top"].to_numpy(), d["seen"].to_numpy()
    fall = np.log(b.c[seen, col] / b.c[top, col])
    d["market"] = np.clip(np.where(np.isfinite(beta[top, col]), beta[top, col], 1), 0, 3) * (spy[seen] - spy[top]) / fall     # share of the fall that beta x SPY gives
    d["days"] = seen - top
    d["rise"] = d["high"] / d["base"] - 1
    d["drop_day"] = [float(np.nanmin(b.g[a + 1:z + 1, j])) / f for a, z, j, f in zip(top, seen, col, fall)]
    d["retrace"] = -fall / np.log(d["high"] / d["base"])
    d["share"] = [float(np.nanmax(b.g[l + 1:a + 1, j])) / np.log(h / o) for l, a, j, h, o in zip(d["low"], top, col, d["high"], d["base"])]
    d["length"], d["today"] = top - d["low"].to_numpy(), np.expm1(b.g[t, col])
    d["cap"] = b.p.cap_rank[t, col] if b.p.cap_rank is not None else np.nan
    d["money"] = roll(b.p.close * b.p.volume, 20, "mean", 10)[t, col]
    with np.errstate(all="ignore"):
        m = lag(b.c, 5) / lag(b.c, 60) - 1
    return add_looks(b, d, m, t, col)


def table_pullback(b: Board, d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    if d.empty:
        return pd.DataFrame(), pd.DataFrame()
    rows = [looks_line(g, state=st) | {"new_high": reach(b, g)} for st, g in d.groupby("state")]
    parts = []
    names = {"market": "하락 중 시장이 설명하는 몫", "days": "고점에서 −10%까지 일수", "drop_day": "하락 중 최대 하루의 몫", "rise": "앞 상승의 폭", "retrace": "오른 폭 중 되돌린 몫", "share": "앞 상승의 최대 하루 몫",
             "length": "앞 상승에 걸린 일수", "today": "오늘의 등락률", "cap": "시총 순위 (클수록 작은 회사)", "money": "하루 거래대금 (20일 평균)"}
    for st, g0 in d.groupby("state"):
        cell = g0["y"].to_numpy() * 10 + g0["fifth"].to_numpy()
        for k, label in names.items():
            if not np.isfinite(g0[k].to_numpy(float)).any():
                continue
            part = thirds_in(g0[k].to_numpy(float), cell)
            for i, third in ((1, "낮음"), (2, "가운데"), (3, "높음")):
                g = g0[part == i]
                parts.append(looks_line(g, state=st, feature=k, label=label, third=third, median_value=g[k].median()) | {"new_high": reach(b, g)})
    return pd.DataFrame(rows), pd.DataFrame(parts)


def pullback_cells(g: pd.DataFrame) -> np.ndarray:
    """Size of the rise x volatility fifth x length of the rise."""
    return (np.searchsorted((0.35, 0.45, 0.60, 0.90), g["rise"].to_numpy(), side="right") * 10 + g["fifth"].to_numpy()) * 10 + np.searchsorted((20, 40), g["length"].to_numpy())


def table_pullback_share(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """G131 inside a trend: the first -10% after a rise, by the share of its largest day. The direct difference compares
    rises of the same size, length and volatility; `one` = largest day at least PULL_SHARE of the rise."""
    e = d[d["state"] == "조정"] if len(d) else d
    if len(e) < 100:
        return pd.DataFrame(), pd.DataFrame()
    kinds = [looks_line(g, kind=f"몫 {lo:.2f}–{hi:.2f}" if hi < 9 else f"몫 {lo:.2f} 이상", share=len(g) / len(e), rise=g["rise"].median(), length=g["length"].median())
             for lo, hi in ((0, .15), (.15, .20), (.20, .25), (.25, .30), (.30, .40), (.40, .50), (.50, 99)) if len(g := e[(e["share"] >= lo) & (e["share"] < hi)]) >= 50]
    looks = {"주: 오른 폭 × 변동성 × 걸린 일수": (e, "rel"), "+ 되돌린 몫": (e, "rel"), "같은 60일 수익률의 종목 대비": (e, "beside"), "하루 늦게 진입": (e, "late"), "절대 수익률": (e, "ret"),
             "120일 안에 사라진 종목 제외 (사후)": (e[~e["gone"]], "rel"), "시총 상위 1,000": (e[e["cap"] <= 1000], "rel"), "시총 1,001위 아래": (e[e["cap"] > 1000], "rel"),
             "1994–2003": (e[e["y"] <= 2003], "rel"), "2004–2013": (e[(e["y"] > 2003) & (e["y"] <= 2013)], "rel"), "2014–2023": (e[e["y"] > 2013], "rel")}
    rows = []
    for look, (g, kind) in looks.items():
        cell = pullback_cells(g)
        if look.startswith("+"):
            cell = cell * 10 + np.searchsorted((0.25, 0.35), g["retrace"].to_numpy())
        one = g["share"].to_numpy() >= PULL_SHARE
        if one.sum() < 30 or (~one).sum() < 30:
            continue
        rows += [{"look": look, "h": h, **direct(g[f"{kind}{h}"].to_numpy(), one, cell, block_of(g, h))} for h in H]
    return pd.DataFrame(kinds), pd.DataFrame(rows)


def reach(b: Board, d: pd.DataFrame) -> float:
    """Share whose close passes the old high within 60 sessions, before it falls to the low before the rise."""
    if d.empty:
        return np.nan
    t, col = d["t"].to_numpy(), d["col"].to_numpy()
    idx = np.minimum(t[:, None] + 1 + np.arange(60), b.T - 1)
    c = b.c[idx, col[:, None]]
    up, dn = c > d["high"].to_numpy()[:, None], c <= d["base"].to_numpy()[:, None]
    first = lambda z: np.where(z.any(axis=1), z.argmax(axis=1), 99)
    return float((first(up) < first(dn)).mean())


# --------------------------------------------------------------------------- N. rises made in one day

def rises(b: Board, ev: pd.DataFrame | None = None, least: int = 40) -> pd.DataFrame:
    """Three kinds of recognised rises with the share of the largest day.

    초기  first close 20% above its 60-session low (the common state of C-03/C-04)
    5일   first +15% over five sessions
    60일  first +30% over sixty sessions"""
    out = []
    ev = bm.states(b.p, least=least) if ev is None else ev
    far = distance(b)
    e = ev[ev["state"] == "초기"]
    out.append(("초기", e["t"].to_numpy(), e["col"].to_numpy(), e["low_day"].to_numpy()))
    for name, n in (("5일", 5), ("60일", 60)):
        with np.errstate(invalid="ignore"):
            hit = b.c / lag(b.c, n) - 1 >= BASE[name]
        t, col = np.nonzero(spaced_mask(hit & ~np.r_[np.ones((1, hit.shape[1]), bool), hit[:-1]] & b.live))
        out.append((name, t, col, t - n))
    rows = []
    for name, t, col, low in out:
        ok = b.live[t, col] & (low >= 0)
        t, col, low = t[ok], col[ok], low[ok]
        d = b.outcome(t, col)
        top, total, at = np.empty(len(t)), np.empty(len(t)), np.empty(len(t))
        for i, (a, z, j) in enumerate(zip(low, t, col)):
            g = np.nan_to_num(b.g[a + 1:z + 1, j])
            total[i], top[i], at[i] = np.log(b.c[z, j] / b.c[a, j]), g.max(), z - a - 1 - g.argmax()
        d["event"], d["rise"], d["share"], d["speed"], d["since"] = name, np.expm1(total), top / total, t - low, at
        d["fifth_before"], d["high"] = b.fifth[low, col], far[t, col]
        for h in H:
            d[f"prior{h}"] = b.rel(h, t, col, b.fifth[low, col])      # baseline = names that were as volatile BEFORE the rise
        d["one"] = d["share"] >= ONE_DAY
        rows.append(d)
    return pd.concat(rows, ignore_index=True)


def cells_of(d: pd.DataFrame, by_speed: bool = True, prior: bool = False, by_place: bool = False) -> np.ndarray:
    edges = RISE_EDGES[d["event"].iloc[0]]
    k = np.searchsorted(edges, d["rise"].to_numpy(), side="right") * 10 + d["fifth_before" if prior else "fifth"].to_numpy()
    if by_speed:
        k = k * 10 + np.searchsorted(SPEED_EDGES, d["speed"].to_numpy())
    if by_place:
        k = k * 10 + np.searchsorted((-0.30, -0.10, -0.02), d["high"].to_numpy())
    return k


def direct(y: np.ndarray, one: np.ndarray, cell: np.ndarray, block: np.ndarray, boot: int = 1000, level: float = 0.95) -> dict:
    """one-day minus others inside each cell, cells weighted n1*n0/(n1+n0) so only cells holding both count."""
    y, ok = np.asarray(y, "float64"), np.isfinite(y)
    y, one, cell, block = y[ok], np.asarray(one)[ok].astype(bool), np.asarray(cell)[ok], np.asarray(block)[ok]
    _, ci = np.unique(cell, return_inverse=True)
    bu, bi = np.unique(block, return_inverse=True)
    C, B = ci.max() + 1, len(bu)
    s = np.zeros((B, C, 4))
    np.add.at(s, (bi, ci), np.c_[one * y, one, ~one * y, ~one])

    def value(a):
        n1, n0 = a[..., 1], a[..., 3]
        w = np.where((n1 > 0) & (n0 > 0), n1 * n0 / np.maximum(n1 + n0, 1), 0.0)
        d = a[..., 0] / np.maximum(n1, 1) - a[..., 2] / np.maximum(n0, 1)
        return (w * d).sum(axis=-1) / np.maximum(w.sum(axis=-1), 1e-12)

    a = s.sum(axis=0)
    both = (a[:, 1] > 0) & (a[:, 3] > 0)
    rng = np.random.default_rng(SEED)
    draws = np.array([value(np.tensordot(np.bincount(rng.integers(0, B, B), minlength=B).astype(float), s, axes=1)) for _ in range(boot)])
    lo, hi = np.quantile(draws, [(1 - level) / 2, (1 + level) / 2])
    return {"difference": float(value(a)), "low": float(lo), "high": float(hi), "se": float(draws.std()), "n_one": int(a[both, 1].sum()), "n_other": int(a[both, 3].sum()),
            "cells": int(both.sum())}


def table_direct(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, e in d.groupby("event", sort=False):
        looks = {"주: 오른 폭 × 변동성 × 속도": (e, "rel", True, False), "속도는 맞추지 않음": (e, "rel", False, False), "오르기 전 변동성으로 맞춤": (e, "prior", True, True),
                 "120일 안에 사라진 종목 제외 (사후)": (e[~e["gone"]], "rel", True, False), "오늘이 그 하루가 아닌 경우": (e[e["since"] >= 1], "rel", True, False),
                 "+ 52주 고가까지 거리": (e, "rel", True, False),
                 "절대 수익률": (e, "ret", True, False), "1994–2003": (e[e["y"] <= 2003], "rel", True, False), "2004–2013": (e[(e["y"] > 2003) & (e["y"] <= 2013)], "rel", True, False),
                 "2014–2023": (e[e["y"] > 2013], "rel", True, False)}
        for look, (g, kind, speed, prior) in looks.items():
            if g["one"].sum() < 30 or (~g["one"]).sum() < 30:
                continue
            cell = cells_of(g, speed, prior, look.startswith("+"))
            for h in H:
                rows.append({"event": name, "look": look, "h": h, **direct(g[f"{kind}{h}"].to_numpy(), g["one"].to_numpy(), cell, block_of(g, h))})
    return pd.DataFrame(rows)


def table_kinds(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, e in d.groupby("event", sort=False):
        for k, g in (("전체", e), ("하루 집중", e[e["one"]]), ("나머지", e[~e["one"]])):
            rows.append(line(g, event=name, kind=k, share=len(g) / len(e), rise=g["rise"].median(), speed=g["speed"].median()))
        for lo, hi in ((0, .2), (.2, .3), (.3, .4), (.4, .5), (.5, .7), (.7, .9), (.9, 99)):
            g = e[(e["share"] >= lo) & (e["share"] < hi)]
            if len(g) >= 50:
                rows.append(line(g, event=name, kind=f"몫 {lo:.1f}–{min(hi, 9):.1f}" if hi < 9 else f"몫 {lo:.1f} 이상", share=len(g) / len(e), rise=g["rise"].median(), speed=g["speed"].median()))
    return pd.DataFrame(rows)


def table_exclusion(d: pd.DataFrame) -> pd.DataFrame:
    """Leaving out the one-day rises: the mean of what stays, and the share of winners and losers that leaves with them.
    A rule without information removes winners, losers and events in the same proportion."""
    rows = []
    for name, e in d.groupby("event", sort=False):
        for h in H:
            y = e[f"rel{h}"].to_numpy("float64")
            ok = np.isfinite(y)
            g, y = e[ok], y[ok]
            keep = ~g["one"].to_numpy()
            tab = pd.DataFrame({"b": block_of(g, h), "all": y, "n": 1.0, "kept": y * keep, "m": keep.astype(float)}).groupby("b").sum().to_numpy()
            s = tab[np.random.default_rng(SEED).integers(0, len(tab), (1000, len(tab)))].sum(axis=1)
            gain = s[:, 2] / s[:, 3] - s[:, 0] / s[:, 1]
            ret, up, dn = g[f"ret{h}"], g[f"up{h}"], g[f"dn{h}"]
            big, bad = {5: (0.10, -0.10), 20: (0.20, -0.15), 60: (0.30, -0.20)}[h]
            tail = ret >= ret.quantile(0.95)
            rows.append({"event": name, "h": h, "n": len(g), "removed": 1 - keep.mean(), "mean_all": y.mean(), "mean_kept": y[keep].mean(), "gain": y[keep].mean() - y.mean(),
                         "gain_low": np.quantile(gain, 0.025), "gain_high": np.quantile(gain, 0.975), "ret_all": ret.mean(), "ret_kept": ret[keep].mean(),
                         "big_line": big, "bad_line": bad, "winners_removed": (~keep)[up >= big].mean(), "losers_removed": (~keep)[dn <= bad].mean(), "top5_removed": (~keep)[tail].mean(),
                         "top5_sum_removed": ret[tail & ~keep].sum() / ret[tail].sum()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- figures from the public tables only

def write_figures(public: Path, folder: Path | None = None) -> None:
    plt = bm.use_fonts()
    folder = folder or public / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    read = lambda n: pd.read_csv(public / f"{n}.csv")
    BLUE, ORANGE, GREY, INK = bm.BLUE, bm.ORANGE, bm.GREY, bm.INK

    d = read("profile")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for ax, k, title in zip(axes, ("거래량", "하루 움직임", "누적"), ("거래량 (그 전 50일 평균 = 1, 중앙값)", "하루 움직임의 크기 (평소 = 1, 중앙값)", "직전 20일의 누적 수익률 (%, 평균)")):
        for side, color in (("급등", BLUE), ("급락", ORANGE)):
            g = d[(d["side"] == side) & (d["day"] < 0)]
            s = 100 if k == "누적" else 1
            ax.plot(g["day"], s * g[k], color=color, linewidth=2, label=f"하루 {'+' if side == '급등' else '-'}10% {side} 직전 ({int(g['n'].iloc[0]):,}건)")
            ax.plot(g["day"], s * g[f"{k}_random"], color=color, linewidth=1.1, linestyle="--", alpha=0.6, label="같은 날 · 같은 변동성의 다른 종목")
        ax.set_title(title, loc="left")
        ax.set_xlabel("급등락일로부터의 거래일")
    axes[0].legend(frameon=False, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(folder / "before_jump.png", dpi=130)
    plt.close(fig)

    d = read("before")
    d = d[d["third"] == "높음"].merge(d[d["third"] == "낮음"], on=["feature", "label"], suffixes=("", "_lo"))
    fig, axes = plt.subplots(1, 2, figsize=(12, 0.36 * len(d) + 1.4), sharey=True)
    y = np.arange(len(d))
    axes[0].hlines(y, d["jump_lift"] / d["jump_lift_lo"], d["crash_lift"] / d["crash_lift_lo"], color=GREY, linewidth=1.5)
    axes[0].plot(d["jump_lift"] / d["jump_lift_lo"], y, "o", color=BLUE, label="5일 안 +20% 급등")
    axes[0].plot(d["crash_lift"] / d["crash_lift_lo"], y, "o", color=ORANGE, label="5일 안 -20% 급락")
    axes[0].axvline(1, color=INK, linewidth=1)
    axes[0].set_xscale("log")
    ticks = [0.5, 0.7, 1, 1.4, 2]
    axes[0].set_xticks(ticks, [f"{v:g}배" for v in ticks])
    axes[0].minorticks_off()
    axes[0].set_yticks(y, d["label"])
    axes[0].invert_yaxis()
    axes[0].set_title("값이 높은 1/3의 발생률 ÷ 낮은 1/3의 발생률", loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].errorbar(100 * d["up_share"], y - 0.12, xerr=100 * np.array([d["up_share"] - d["up_share_low"], d["up_share_high"] - d["up_share"]]), fmt="o", color=BLUE, markersize=4, label="높은 1/3")
    axes[1].errorbar(100 * d["up_share_lo"], y + 0.12, xerr=100 * np.array([d["up_share_lo"] - d["up_share_low_lo"], d["up_share_high_lo"] - d["up_share_lo"]]), fmt="o", color=GREY, markersize=4, label="낮은 1/3")
    axes[1].set_title("급등 또는 급락한 것 가운데 급등의 비율 (%, 95% 구간)", loc="left")
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "before_lift.png", dpi=130)
    plt.close(fig)

    d = read("touch")
    names = list(dict.fromkeys(d["level"]))
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.9), sharey=True)
    for ax, way in zip(axes, ("장중 통과", "시가가 이미 위")):
        g = d[d["way"] == way].set_index("level").loc[names]
        for dx, k, color, label in ((-0.27, "day", BLUE, "체결 → 그날 종가"), (0, "after", GREY, "다음 날 시가 → 5일 뒤 종가"), (0.27, "c5", INK, "체결 → 5일 뒤 종가")):
            ax.bar(np.arange(len(g)) + dx, 100 * g[k], width=0.25, color=color, label=label)
            ax.errorbar(np.arange(len(g)) + dx, 100 * g[k], yerr=100 * np.array([g[k] - g[f"{k}_low"], g[f"{k}_high"] - g[k]]), fmt="none", color="#666666", linewidth=1)
        ax.axhline(0, color=INK, linewidth=1)
        ax.set_xticks(range(len(g)), [f"{n}\n{int(v):,}건" for n, v in zip(g.index, g["n"])], fontsize=7.5)
        ax.set_title(f"{way} (평균 수익률 %, 비용 없음, 95% 구간)", loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "touch.png", dpi=130)
    plt.close(fig)

    d = read("trend")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.9))
    for ax, h in zip(axes, H):
        z = 100 * d[d["short"] > 0].pivot(index="trend", columns="short", values=f"rel{h}")
        lim = np.nanmax(np.abs(z.to_numpy())) or 1
        ax.imshow(z, cmap="RdBu", vmin=-lim, vmax=lim, aspect="auto")
        lo = d[d["short"] > 0].pivot(index="trend", columns="short", values=f"rel{h}_low").to_numpy()
        hi = d[d["short"] > 0].pivot(index="trend", columns="short", values=f"rel{h}_high").to_numpy()
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                v = z.iat[i, j]
                ax.text(j, i, f"{v:+.2f}" + ("*" if lo[i, j] * hi[i, j] > 0 else ""), ha="center", va="center", fontsize=8, color="white" if abs(v) > 0.65 * lim else INK)
        ax.grid(False)
        ax.set_xticks(range(5), ["가장 내림", "2", "3", "4", "가장 오름"])
        ax.set_yticks(range(5), ["약함", "2", "3", "4", "강함"])
        ax.set_xlabel("최근 5일")
        ax.set_ylabel("60일 전 → 5일 전")
        ax.set_title(f"이후 {h}거래일 상대 수익률 (%)", loc="left")
    fig.tight_layout()
    fig.savefig(folder / "trend.png", dpi=130)
    plt.close(fig)
    if (public / "day_near.csv").exists():
        lead_figures(public, folder)
    concentration_figure(public, folder)


def lead_figures(public: Path, folder: Path) -> None:
    """The two leads: the first +10% day by where it happens, and the pullback by how the rise before it was made."""
    plt = bm.use_fonts()
    shades = ("#86b9e3", bm.BLUE, bm.INK)

    def dots(ax, g, prefix, labels):
        for i, h in enumerate(H):
            v, lo, hi = (100 * g[f"{prefix}{h}{e}"].to_numpy(float) for e in ("", "_low", "_high"))
            ax.errorbar(np.arange(len(g)) + (i - 1) * 0.2, v, yerr=np.array([v - lo, hi - v]), fmt="o", color=shades[i], linewidth=1.6, markersize=4.5, label=f"이후 {h}거래일")
        ax.axhline(0, color=bm.INK, linewidth=1)
        ax.set_xticks(range(len(g)), labels, fontsize=8)

    d = pd.read_csv(public / "day_near.csv")
    g = d[d["look"] == "전체"]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.9), sharey=True)
    names = [f"{p}\n{int(n):,}건" for p, n in zip(g["place"], g["n"])]
    dots(axes[0], g, "rel", names)
    dots(axes[1], g, "beside", names)
    axes[0].set_title("첫 +10% 날: 같은 날 · 같은 변동성 종목 대비 (%p, 95% 구간)", loc="left")
    axes[1].set_title("고가까지 거리도 비슷한 종목 대비 (%p)", loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "day_near.png", dpi=130)
    plt.close(fig)

    p, k = pd.read_csv(public / "pullback.csv").set_index("state"), pd.read_csv(public / "pullback_share.csv")
    rows = [("조정", "rel", "고점 대비 -10%\n(다음 날 시가)"), ("조정", "late", "고점 대비 -10%\n(하루 늦게)"), ("돌아섬", "rel", "돌아선 뒤\n(5일 고가 돌파)")]
    g = pd.DataFrame([{f"v{h}{e}": p.loc[st, f"{pre}{h}{e}"] for h in H for e in ("", "_low", "_high")} for st, pre, _ in rows])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.9), gridspec_kw={"width_ratios": [1, 1.7]})
    dots(axes[0], g, "v", [r[2] for r in rows])
    axes[0].set_title("상승 중 조정: 언제 사는가 (상대 수익률 %p)", loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    dots(axes[1], k, "rel", [f"{a.removeprefix('몫 ')}\n{int(n):,}건" for a, n in zip(k["kind"], k["n"])])
    axes[1].set_title("조정 직후: 앞 상승의 최대 하루가 차지한 몫별 (상대 수익률 %p, 95% 구간)", loc="left")
    fig.tight_layout()
    fig.savefig(folder / "pullback.png", dpi=130)
    plt.close(fig)


def concentration_figure(public: Path, folder: Path) -> None:
    plt = bm.use_fonts()
    d, x = pd.read_csv(public / "direct.csv"), pd.read_csv(public / "exclusion.csv")
    events = list(dict.fromkeys(d["event"]))
    title = {"초기": "저점에서 +20% (초기)", "5일": "5일에 +15% (Track A)", "60일": "60일에 +30% (Track B)"}
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 3.8))
    for i, h in enumerate(H):
        g = d[(d["look"].str.startswith("주:")) & (d["h"] == h)].set_index("event").reindex(events)
        at = np.arange(len(g)) + (i - 1) * 0.2
        axes[0].errorbar(at, 100 * g["difference"], yerr=100 * np.array([g["difference"] - g["low"], g["high"] - g["difference"]]), fmt="o", color=("#86b9e3", bm.BLUE, bm.INK)[i], label=f"이후 {h}거래일", linewidth=1.6)
    axes[0].axhline(0, color=bm.INK, linewidth=1)
    axes[0].set_xticks(range(len(events)), [title[e] for e in events])
    axes[0].set_title("하루 집중형 - 나머지 (상대 수익률 차이 %p, 95% 구간)", loc="left")
    axes[0].legend(frameon=False, fontsize=8)
    g = x[x["h"] == 60].set_index("event").reindex(events)
    for dx, k, color, label in ((-0.27, "removed", bm.GREY, "빠지는 사건"), (0, "losers_removed", bm.ORANGE, "빠지는 하락 (-20% 이하)"), (0.27, "winners_removed", bm.BLUE, "빠지는 상승 (+30% 이상)")):
        axes[1].bar(np.arange(len(g)) + dx, 100 * g[k], width=0.25, color=color, label=label)
        for j, v in enumerate(100 * g[k]):
            axes[1].annotate(f"{v:.0f}", (j + dx, v), ha="center", va="bottom", fontsize=8)
    axes[1].set_xticks(range(len(events)), [title[e] for e in events])
    axes[1].set_title("하루 집중형을 빼면 함께 빠지는 비율 (%, 이후 60거래일)", loc="left")
    axes[1].set_ylim(0, 1.3 * 100 * g[["removed", "losers_removed", "winners_removed"]].to_numpy().max())
    axes[1].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "concentration_direct.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- run

def write_rises(d: pd.DataFrame, public: Path) -> None:
    for name, t in (("direct", table_direct(d)), ("kinds", table_kinds(d)), ("exclusion", table_exclusion(d))):
        t.to_csv(public / f"{name}.csv", index=False)


def run(p: Prices, high: np.ndarray, low: np.ndarray, out: Path, label: dict, log=print) -> None:
    began = time.time()
    public = Path(out) / "public"
    public.mkdir(parents=True, exist_ok=True)
    say = lambda m: log(f"[{time.time() - began:5.0f}초] {m}")
    vol, fifth = bm.volatility(p)
    b = Board(p, high, low, vol, fifth)
    say(f"가격 행렬 준비 끝 (적격 종목·일 {int(b.live.sum()):,})")
    x = before(b)
    base, t = table_before(b, x)
    base.to_csv(public / "base_rate.csv", index=False)
    t.to_csv(public / "before.csv", index=False)
    table_profile(b).to_csv(public / "profile.csv", index=False)
    say("A0 급등 이전")
    for name, t in zip(("touch", "touch_by", "room"), table_touch(b, x)):
        t.to_csv(public / f"{name}.csv", index=False)
    say("A1 움직이는 날의 매수")
    for name, t in zip(("day_kinds", "day_features", "day_near"), table_day(b, x)):
        t.to_csv(public / f"{name}.csv", index=False)
    del x
    say("A2 급등일 이후")
    table_trend(b).to_csv(public / "trend.csv", index=False)
    e = pullback_events(b)
    for name, t in zip(("pullback", "pullback_features", "pullback_share", "pullback_direct"), table_pullback(b, e) + table_pullback_share(e)):
        t.to_csv(public / f"{name}.csv", index=False)
    say("B 추세와 조정")
    write_rises(rises(b), public)
    say("N 하루 집중도")
    (public / "meta.json").write_text(json.dumps({**label, "symbols": len(p.symbols), "from": str(p.dates[b.start].date()), "to": str(p.dates[-1].date()),
                                                 "eligible_rows": int(b.live.sum()), "seconds": round(time.time() - began), "seed": SEED}, ensure_ascii=False, indent=2), encoding="utf-8")
    if find_spec("matplotlib"):
        write_figures(public)
    say(f"끝: {public}")


MAIN, LEVEL = 20, 1 - 0.05 / 3    # the confirmation: one window, three questions, so 98.3% intervals


def questions(kept: pd.DataFrame, pulled: pd.DataFrame, jumped: pd.DataFrame) -> pd.DataFrame:
    """The three pre-written questions, each one number: return over 20 sessions, day and volatility removed."""
    h = MAIN
    e = kept[kept["event"] == "초기"]
    p = pulled[pulled["state"] == "조정"]
    j = jumped[jumped["high"] >= -0.02]
    rows = [{"question": "Q1 초기 +20%: 하루 집중(50% 이상) - 나머지", **direct(e[f"rel{h}"].to_numpy(), e["one"].to_numpy(), cells_of(e), block_of(e, h), 5000, LEVEL)},
            {"question": "Q2 상승 중 첫 -10%: 최대 하루 몫 25% 이상 - 미만", **direct(p[f"rel{h}"].to_numpy(), p["share"].to_numpy() >= PULL_SHARE, pullback_cells(p), block_of(p, h), 5000, LEVEL)}]
    v, lo, hi = interval(j[f"beside{h}"], block_of(j, h), 5000, LEVEL)
    rows.append({"question": "Q3 52주 고가 2% 안의 첫 +10% 날 - 같은 위치의 종목", "difference": v, "low": lo, "high": hi, "n_one": len(j)})
    return pd.DataFrame(rows)


def confirm(panel: Path, eligible: Path, out: Path, groups=range(1, 10), log=print) -> None:
    """The questions on the groups that were kept aside, read one group at a time (each with its own day x volatility
    baseline). `rehearse` = the same code on group 0, whose answer is already known."""
    began, public = time.time(), Path(out) / "public"
    (public / "figures").mkdir(parents=True, exist_ok=True)
    kept, pulled, jumped, names = [], [], [], 0
    for k in groups:
        p = load_group(panel, eligible, k)
        none = np.full(p.close.shape, np.nan, "float32")
        b = Board(p, none, none, *bm.volatility(p))
        kept.append(rises(b, least=bm.LOW_WINDOW))                # G132: the low is taken over 60 observed closes
        pulled.append(pullback_events(b))
        t, col = first_days(b)
        far = distance(b)
        jumped.append(add_looks(b, b.outcome(t, col).assign(high=far[t, col]), far, t, col))
        names += len(p.symbols)
        log(f"[{time.time() - began:5.0f}초] 묶음 {k}: 종목 {len(p.symbols):,}개, 사건 {len(kept[-1]):,}개")
    kept, pulled, jumped = (pd.concat(z, ignore_index=True) for z in (kept, pulled, jumped))
    questions(kept, pulled, jumped).to_csv(public / "questions.csv", index=False)
    write_rises(kept, public)
    for name, t in zip(("pullback_share", "pullback_direct"), table_pullback_share(pulled)):
        t.to_csv(public / f"{name}.csv", index=False)
    table_near(jumped).to_csv(public / "day_near.csv", index=False)
    (public / "meta.json").write_text(json.dumps({"source": "CRSP panel_daily3000", "sample": f"groups {min(groups)}-{max(groups)} of 10", "symbols": names,
                                                 "seconds": round(time.time() - began), "seed": SEED}, ensure_ascii=False, indent=2), encoding="utf-8")
    if find_spec("matplotlib"):
        concentration_figure(public, public / "figures")


def load_group(panel: Path, eligible: Path, group: int) -> Prices:
    """One hash group, without the daily top-1% line (rises do not use it)."""
    symbols = [s for s in bm.columns_of(panel / "close.parquet") if s != bm.BENCHMARK and bm.group_of(s) == group]
    spy = bm.read_wide(panel / "close.parquet", [bm.BENCHMARK])
    known = set(bm.columns_of(eligible))
    el = pd.read_parquet(eligible, columns=[s for s in symbols if s in known]).reindex(index=spy.index, columns=symbols, fill_value=False).to_numpy(dtype=bool)
    get = lambda f: bm.read_wide(panel / f"{f}.parquet", symbols)[symbols].to_numpy("float32")
    return Prices(spy.index, np.array(symbols), get("open"), get("close"), get("volume"), el, {}, spy[bm.BENCHMARK].to_numpy("float64"),
                  cap_rank=get("extra_cap_rank") if (panel / "extra_cap_rank.parquet").exists() else None)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="두 시간축에서 수익 기회가 남아 있는 곳 관찰")
    ap.add_argument("--panel", type=Path)
    ap.add_argument("--eligible", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--etf", action="store_true")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--confirm", action="store_true", help="나머지 아홉 묶음에서 N만 한 번 (사용자 승인 뒤에만)")
    ap.add_argument("--rehearse", action="store_true", help="--confirm과 같은 코드를 이미 읽은 0번 묶음에서")
    a = ap.parse_args(argv)
    if a.dry:
        p = bm.dry_prices()
        rng = np.random.default_rng(1)
        top, bottom = np.fmax(p.open, p.close), np.fmin(p.open, p.close)
        return run(p, top * np.exp(rng.exponential(0.004, top.shape)).astype("float32"), bottom * np.exp(-rng.exponential(0.004, top.shape)).astype("float32"), a.out, {"source": "synthetic"})
    if a.etf:
        from .data import load_snapshot
        p, s = bm.load_etf(), load_snapshot()
        cut = s.close.index <= pd.Timestamp(bm.END)
        return run(p, s.high.loc[cut, p.symbols].to_numpy("float32"), s.low.loc[cut, p.symbols].to_numpy("float32"), a.out, {"source": "ETF snapshot (survivors)"})
    if not a.panel or not a.eligible:
        ap.error("--panel 과 --eligible 이 필요합니다 (또는 --etf, --dry)")
    if a.confirm or a.rehearse:
        return confirm(a.panel, a.eligible, a.out, range(1, 10) if a.confirm else range(1))
    p = bm.load_crsp(a.panel, a.eligible, 0)
    need = lambda f: bm.read_wide(a.panel / f"{f}.parquet", list(p.symbols))[list(p.symbols)].to_numpy("float32")
    run(p, need("high"), need("low"), a.out, {"source": "CRSP panel_daily3000", "sample": "group 0 of 10"})


if __name__ == "__main__":
    main()
