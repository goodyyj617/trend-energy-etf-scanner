"""Waves up and down, what came before a rise, and why a price ended: W-1, W-2, W-3 of C-16 step 1
(definition: docs/research/lab/2026-12-30_waves_01_definition.md).

    python -m lab.wave_study run --share DIR --days FILE --rises FILE --kinds FILE --fix FILE --panel DIR --out DIR [--key FILE] [--code HASH]
    python -m lab.wave_study dry --out DIR            # made-up prices

C-16 is not run again: its repaired daily prices, its rows and its list of rises are read as they were stored. waves() cuts the
closes of the days a stock traded into rises and falls that follow each other without a gap. A wave starts at an extreme close (a),
is confirmed on the first close that is one ruler away from it (q, known that evening), ends at its last extreme (b, known only
later) and its end is confirmed on the first close one ruler back (r). The rulers are the same width in logs both ways: x(1+t) up,
/(1+t) down. Size and what was left after q are hindsight: nobody knew b on its day, and a rise that came back is not a losing trade.
Waves of different rulers lie inside each other and are never added up.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import asym_study as a8
from . import experience_study as ex
from . import opportunity_study as op

EDGE = 1e-6
RULERS = {"5%": .05, "10%": .10, "20%": .20, "흔들림 1배": 1.0, "흔들림 2배": 2.0}
FIXED = ("5%", "10%", "20%")
FLOOR = np.log(1.03)                                               # the smallest ruler taken from a stock's own swing
GAP = 10                                                           # more sessions than this without a trade cut a wave
BACK = 120                                                         # sessions looked at before a wave
BANDS = (0, .05, .10, .20, .30, .50)
UP_NAMES = ("5% 미만", "+5–10%", "+10–20%", "+20–30%", "+30–50%", "+50% 이상")
DOWN_NAMES = ("−4.8% 미만", "−4.8–−9.1%", "−9.1–−16.7%", "−16.7–−23.1%", "−23.1–−33.3%", "−33.3% 이하")
MORE = (.05, .10, .20, .30)                                        # further movement after the confirmation
GOALS = {"5%": (.1, .2, .3, .5), "10%": (.2, .3, .5), "20%": (.3, .5, 1.0), "흔들림 1배": (2, 3), "흔들림 2배": (2, 3)}
BEFORE_RUN = (("0", 0, 0), ("1", 1, 1), ("2", 2, 2), ("3–4", 3, 4), ("5 이상", 5, 10 ** 6))
REASONS = ("합병", "부실 · 요건 미달", "기타", "미확인")
SEED = 20261230


# --------------------------------------------------------------------------- waves of one name

def zigzag(x: list, ruler: list) -> list[tuple]:
    """[(up, a, q, b, r)] from log closes; ruler[i] = the ruler that belongs to an extreme at i. r = -1: the end was never confirmed.
    The first wave starts at the extreme of what is known, not at a real turn. A wave also ends when its own start is reached again,
    which can come first only where the ruler grew with the stock's volatility."""
    out, n = [], len(x)
    lo = hi = 0
    up, a, q, b, s = None, 0, 0, 0, 1
    while s < n:                                                   # until something moved one ruler away
        v = x[s]
        if v >= x[lo] + ruler[lo] - EDGE and lo < s:
            up, a, q, b = True, lo, s, s
            break
        if v <= x[hi] - ruler[hi] + EDGE and hi < s:
            up, a, q, b = False, hi, s, s
            break
        if v < x[lo]:
            lo = s
        if v > x[hi]:
            hi = s
        s += 1
    if up is None:
        return out
    top = x[b]
    for s in range(q + 1, n):
        v = x[s]
        if up:
            if v > top:
                b, top = s, v
            elif v <= max(top - ruler[b], x[a]) + EDGE:
                out.append((True, a, q, b, s))
                up, a, q, b, top = False, b, s, s, v
        elif v < top:
            b, top = s, v
        elif v >= min(top + ruler[b], x[a]) - EDGE:
            out.append((False, a, q, b, s))
            up, a, q, b, top = True, b, s, s, v
    out.append((up, a, q, b, -1))
    return out


def swing(x: np.ndarray) -> np.ndarray:
    """Usual 20-session swing (log) known at each close: 60-session daily volatility x sqrt(20)."""
    return pd.Series(x).diff().rolling(60, min_periods=40).std().to_numpy() * np.sqrt(20)


def _peak(x: np.ndarray, a: np.ndarray, b: np.ndarray, sign: np.ndarray) -> np.ndarray:
    """Largest single step in the direction of the wave inside a..b."""
    d = np.diff(x, append=x[-1])
    return np.array([(d[i:j] * k).max() for i, j, k in zip(a, b, sign)])


def waves(m: op.Market, ruler: str, ended: np.ndarray) -> pd.DataFrame:
    """One row per wave of every name. Session numbers a, q, b, r (r = -1) are rows of m.dates."""
    T, normal, parts = len(m.dates), m.normal, []
    for j in range(len(m.symbols)):
        el = m.eligible[:, j]
        c = m.close[:, j]
        at = np.flatnonzero(np.isfinite(c) & (c > 0) & (m.volume[:, j] > 0))
        if len(at) < 61 or not el.any():
            continue
        x = np.log(c[at].astype(float))
        sw = swing(x)
        cuts = np.r_[0, np.flatnonzero(np.diff(at) > GAP + 1) + 1, len(at)]
        for g, (lo, hi) in enumerate(zip(cuts[:-1], cuts[1:])):
            y, s = x[lo:hi], at[lo:hi]
            if RULERS[ruler] < 1:
                z, off = zigzag(y.tolist(), [np.log1p(RULERS[ruler])] * len(y)), 0
            else:
                t = np.maximum(RULERS[ruler] * sw[lo:hi], FLOOR)
                ok = np.flatnonzero(np.isfinite(t))
                off = ok[0] if len(ok) else len(y)                 # no volatility yet: no ruler
                z = zigzag(y[off:].tolist(), t[off:].tolist()) if off < len(y) else []
            if not z:
                continue
            up, a, q, b, r = (np.array(k) for k in zip(*z))
            a, q, b = a + off, q + off, b + off
            r = np.where(r >= 0, r + off, -1)
            sign, last = np.where(up, 1, -1), hi == len(at)
            size = (y[b] - y[a]) * sign
            nxt = s[q] + 1
            can = (nxt < T) & normal[np.minimum(nxt, T - 1), j]
            with np.errstate(all="ignore"):
                o = np.where(can, np.log(m.open[np.minimum(nxt, T - 1), j].astype(float)), np.nan)
            known = np.r_[0, np.cumsum(el)]
            state = np.where(r >= 0, 0, 1 if not last else 2 if ended[j] else 3)
            parts.append(pd.DataFrame({
                "col": j, "seg": g, "up": up, "a": s[a], "q": s[q], "b": s[b], "r": np.where(r >= 0, s[np.maximum(r, 0)], -1), "state": state, "first": np.arange(len(z)) == 0,
                "size": size, "done": (y[q] - y[a]) * sign, "left": (y[b] - y[q]) * sign, "left_open": (y[b] - o) * sign, "swing": sw[lo:hi][a], "big": _peak(y, a, b, sign) / size,
                "known": el[s[q]], "days_known": known[s[b] + 1] - known[s[a]], "fifth": m.fifth[s[q], j], "start": y[a]}))
    d = pd.concat(parts, ignore_index=True)
    d["year"] = np.asarray(m.dates.year)[d["q"]]
    d["days"], d["lag"], d["rest"] = d["b"] - d["a"], d["q"] - d["a"], d["b"] - d["q"]
    same = (d["col"] == d["col"].shift(-1)) & (d["seg"] == d["seg"].shift(-1)) & (d["state"].shift(-1) != 3)
    d["back"] = np.where(same, d["size"].shift(-1) / d["size"], np.nan)                      # share taken back by the next wave
    two = (d["col"] == d["col"].shift(-2)) & (d["seg"] == d["seg"].shift(-2))
    d["again"] = np.where(two, d["a"].shift(-2) - d["b"], np.nan)                            # sessions to the next start in the same direction
    d["band"] = np.searchsorted(np.log1p(BANDS[1:]) - EDGE, d["size"], side="right")
    return d.astype({"col": "int16", "seg": "int16", "a": "int32", "q": "int32", "b": "int32", "r": "int32", "state": "int8", "band": "int8", "year": "int16"} | {k: "float32" for k in ("size", "done", "left", "left_open", "swing", "big", "start", "back", "again")})


STATES = ("끝이 확인됨", "거래 끊김", "가격이 끝남", "미완료")


def recheck(m: op.Market, d: pd.DataFrame, ruler: str, n: int = 300) -> int:
    """Waves taken at random and tested against the words of the definition: how many do not fit."""
    bad, x = 0, d[d["state"] == 0]
    for w in x.iloc[np.random.default_rng(7).permutation(len(x))[:n]].itertuples():
        c, v = m.close[:, w.col].astype(float), m.volume[:, w.col]
        ok = np.isfinite(c) & (v > 0)
        s = np.flatnonzero(ok)
        y = np.log(c[s])
        a, q, b, r = np.searchsorted(s, (w.a, w.q, w.b, w.r))
        z = y if w.up else -y
        t = np.log1p(RULERS[ruler]) if RULERS[ruler] < 1 else None
        sw = swing(np.log(c[s]))
        at = (lambda i: t) if t else (lambda i: max(RULERS[ruler] * sw[i], FLOOR))
        inside = z[a:b + 1]
        line, after = max(z[b] - at(b), z[a]), z[b + 1:r]
        good = inside.min() == z[a] and inside.max() == z[b] and z[r] <= line + 2 * EDGE and (after > line).all()
        if t:                                                      # confirmed on the first day; no way back of a full ruler on the way up
            good &= z[q] >= z[a] + t - 2 * EDGE and (z[a:q] < z[a] + t).all() and (np.maximum.accumulate(z[q:b + 1]) - z[q:b + 1] < t).all()
        bad += not good
    return bad


# --------------------------------------------------------------------------- tables of W-1

def _looks(d: pd.DataFrame) -> dict:
    y = d["year"]
    return {"전체": slice(None), "1994–2003": y <= 2003, "2004–2013": y.between(2004, 2013), "2014–2023": y >= 2014} | {f"변동성 {q}분위": d["fifth"] == q for q in range(1, 6)}


def counted(d: pd.DataFrame) -> pd.DataFrame:
    """Waves of a name that was eligible on the evening they were confirmed, with a real start and an end."""
    return d[d["known"] & ~d["first"] & (d["state"] != 3)]


def _q(name: str, x: pd.Series) -> dict:
    x = x.dropna()
    return {f"{name}_p{p}": float(np.percentile(x, p)) for p in (10, 25, 50, 75, 90)} if len(x) >= 30 else {}


def pct(size, up) -> np.ndarray:
    """Log size as a return: +x for a rise, -x for a fall."""
    return np.expm1(np.where(up, size, -np.asarray(size, float)))


def table_waves(d: pd.DataFrame, elig: dict) -> pd.DataFrame:
    out, k, x = [], d[d["known"]], counted(d)
    looks, all_ = _looks(x), _looks(k)
    for up in (True, False):
        for look, at in looks.items():
            g = x[at]
            g = g[g["up"] == up]
            h = k[all_[look]]
            h = h[h["up"] == up]
            r = {"up": up, "look": look, "n": len(g), "names": g["col"].nunique(), "per_year": 250 * len(g) / max(elig[look], 1), "confirmed": len(h), "first": int(h["first"].sum())} | {s: int((h["state"] == i).sum()) for i, s in enumerate(STATES)}
            if look == "전체":
                z = d[d["up"] == up]
                r["any_day_known"] = int((z["days_known"] > 0).sum())
            if len(g) >= 30:
                r |= _q("size", pd.Series(pct(g["size"], up))) | _q("log", g["size"]) | _q("days", g["days"]) | _q("lag", g["lag"]) | _q("rest", g["rest"]) | _q("speed", g["size"] / g["days"]) | _q("swings", g["size"] / g["swing"]) | _q("big", g["big"]) | _q("back", g["back"]) | _q("again", g["again"])
                r |= {"back_all": float((g["back"].dropna() >= 1).mean()), "one_day": float((g["days"] == 1).mean())}
            out.append(r)
    return pd.DataFrame(out)


def table_sizes(d: pd.DataFrame, elig: dict) -> pd.DataFrame:
    x, out = counted(d), []
    for up in (True, False):
        for look, at in _looks(x).items():
            y = x[at]
            y = y[y["up"] == up]
            for i, name in enumerate(UP_NAMES if up else DOWN_NAMES):
                g = y[y["band"] == i]
                r = {"up": up, "look": look, "band": name, "n": len(g), "names": g["col"].nunique(), "share": len(g) / max(len(y), 1), "per_year": 250 * len(g) / max(elig[look], 1)}
                if len(g) >= 30:
                    mid = lambda v: float(v.median())
                    r |= {"days": mid(g["days"]), "speed": mid(g["size"] / g["days"]), "swings": mid(g["size"] / g["swing"]), "big": mid(g["big"]), "lag": mid(g["lag"]), "passed": mid(g["done"] / g["size"]), "back": mid(g["back"]), "back_all": float((g["back"].dropna() >= 1).mean()), "again": mid(g["again"]),
                          "left": mid(pd.Series(pct(g["left"], up))), "left_open": mid(pd.Series(pct(g["left_open"].dropna(), up))), "none_left": float((g["left_open"].dropna() <= 0).mean())} | {f"in{k}": float((g["days"] <= k).mean()) for k in (5, 10, 20, 60)}
                out.append(r)
    return pd.DataFrame(out)


def table_left(d: pd.DataFrame) -> pd.DataFrame:
    """Every confirmed wave, whatever became of it: how much further it went, from the close of that evening and from the next open."""
    x, out = counted(d), []
    for up in (True, False):
        for look, at in _looks(x).items():
            g = x[at]
            g = g[g["up"] == up]
            o = g["left_open"].dropna()
            r = {"up": up, "look": look, "n": len(g), "no_open": int(g["left_open"].isna().sum())}
            if len(o) >= 30:
                r |= _q("close", pd.Series(pct(g["left"], up))) | _q("open", pd.Series(pct(o, up))) | _q("rest", g["rest"]) | _q("passed", g["done"] / g["size"]) | {"none_left": float((o <= 0).mean()), "top_that_day": float((g["rest"] == 0).mean())}
                r |= {f"close{k:g}": float((g["left"] >= np.log1p(k) - EDGE).mean()) for k in MORE} | {f"open{k:g}": float((o >= np.log1p(k) - EDGE).mean()) for k in MORE}
            out.append(r)
    return pd.DataFrame(out)


def table_nested(books: dict) -> pd.DataFrame:
    """Where the smaller waves lay among the waves of the 20% ruler."""
    big, out = books["20%"], []
    by = {c: (g["a"].to_numpy(), g["b"].to_numpy(), g["up"].to_numpy()) for c, g in big.groupby("col")}
    for ruler in ("5%", "10%"):
        x = counted(books[ruler])
        where = np.full(len(x), 3)                                 # 0 in a rise, 1 in a fall, 2 across a turn, 3 no wave there
        for i, (c, a, b) in enumerate(zip(x["col"], x["a"], x["b"])):
            if c in by:
                A, B, U = by[c]
                k = np.searchsorted(A, a, side="right") - 1
                if k >= 0 and a < B[k]:
                    where[i] = (0 if U[k] else 1) if b <= B[k] else 2
        for up in (True, False):
            for i, name in enumerate(UP_NAMES if up else DOWN_NAMES):
                w = where[((x["up"] == up) & (x["band"] == i)).to_numpy()]
                if len(w) >= 30:
                    out.append({"ruler": ruler, "up": up, "band": name, "n": len(w), "in_rise": float((w == 0).mean()), "in_fall": float((w == 1).mean()), "across": float((w == 2).mean()), "none": float((w == 3).mean())})
    return pd.DataFrame(out)


def table_coverage(days: dict, books: dict) -> pd.DataFrame:
    """Stored buying days of C-16 that touched a level within 20 sessions, and whether they lay inside a wave of that direction."""
    at = {c: np.flatnonzero(days["col"] == c) for c in np.unique(days["col"])}
    ok, out = days["room"] >= 20, []
    for ruler, d in books.items():
        inside = {True: np.zeros(len(ok), bool), False: np.zeros(len(ok), bool)}
        for w in d[["col", "up", "a", "b"]].itertuples(index=False):
            i = at.get(w.col)
            if i is not None:
                lo, hi = np.searchsorted(days["t"][i], (w.a, w.b))
                inside[w.up][i[lo:hi]] = True
        for up, x in ((True, days["close_max20"]), (False, -days["close_min20"])):
            for k in (.05, .1, .2, .3):
                h = ok & (x >= (k if up else k / (1 + k)) - EDGE)
                out.append({"ruler": ruler, "up": up, "level": k if up else -k / (1 + k), "n": int(h.sum()), "of_days": h.sum() / ok.sum(), "outside": float((~inside[up][h]).mean()), "all_days_inside": float(inside[up][ok].mean())})
    return pd.DataFrame(out)


def table_years(d: pd.DataFrame, elig_year: pd.Series) -> pd.DataFrame:
    x = counted(d)
    g = x.groupby(["up", "year"]).agg(n=("size", "size"), log=("size", "median"), days=("days", "median"), left=("left_open", "median")).reset_index()
    g["per_year"] = 250 * g["n"] / g["year"].map(elig_year)
    return g


def table_same_day(d: pd.DataFrame, sessions: int) -> pd.DataFrame:
    """How far the confirmations fall on the same days."""
    x, out = counted(d), []
    for up in (True, False):
        n = np.sort(np.bincount(x.loc[x["up"] == up, "q"], minlength=sessions))[::-1]
        n = n[:np.count_nonzero(n)] if n.any() else n
        live = x["q"].max() - x["q"].min() + 1
        out.append({"up": up, "n": int(n.sum()), "days_with_one": len(n), "sessions": int(live)} | {f"top{p}": float(n[:max(1, round(live * p / 100))].sum() / max(n.sum(), 1)) for p in (1, 5, 10)})
    return pd.DataFrame(out)


def table_name_years(d: pd.DataFrame, m: op.Market, least: int = 200) -> pd.DataFrame:
    """Per name and calendar year with at least `least` eligible days: how often a rise or a fall of a size came."""
    year, x, out = np.asarray(m.dates.year), counted(d), []
    e = pd.DataFrame(m.eligible, index=year).groupby(level=0).sum()
    full = [(c, y) for y, r in e.iterrows() for c in np.flatnonzero(r.to_numpy() >= least)]
    for up in (True, False):
        for k in (.05, .1, .2, .3, .5):
            g = x[(x["up"] == up) & (x["size"] >= np.log1p(k) - EDGE)]
            n = g.groupby(["col", "year"]).size().reindex(pd.MultiIndex.from_tuples(full, names=["col", "year"]), fill_value=0)
            out.append({"up": up, "from": k, "name_years": len(n), "mean": float(n.mean()), "median": float(n.median())} | {f"at_least{i}": float((n >= i).mean()) for i in (1, 3, 5, 10)})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- W-2

def earlier(d: pd.DataFrame, m: op.Market) -> pd.DataFrame:
    """For every counted wave: what ended in the BACK sessions before its start. A rise is 'undone' once a close fell under its start."""
    d = d.reset_index(drop=True)
    want = (d["known"] & ~d["first"] & (d["state"] != 3)).to_numpy()
    col, seg, a, b, up, start, size = (d[k].to_numpy() for k in ("col", "seg", "a", "b", "up", "start", "size"))
    ups, downs, undone, big = (np.zeros(len(d), "int16") for _ in range(4))
    for i in np.flatnonzero(want):
        low, j = (start[i] if up[i] else np.inf), i - 1
        while j >= 0 and col[j] == col[i] and seg[j] == seg[i] and b[j] >= a[i] - BACK:
            if up[j]:
                ups[i] += 1
                undone[i] += low < start[j]
                low = min(low, start[j])
            else:
                downs[i] += 1
                big[i] += size[j] >= np.log1p(.2) - EDGE
            j -= 1
    x = d.assign(ups=ups, undone=undone, downs=downs, big_downs=big)[want]
    fall, drift = np.full(len(x), np.nan), np.full(len(x), np.nan)
    for c, i in x.groupby("col").indices.items():
        v = pd.Series(np.where(m.volume[:, c] > 0, m.close[:, c], np.nan).astype(float)).ffill()
        t = a[want][i]
        fall[i], drift[i] = (v / v.rolling(BACK + 1, min_periods=60).max() - 1).to_numpy()[t], (v / v.shift(BACK) - 1).to_numpy()[t]
    return x.assign(fall=fall, drift=drift)


def table_before(x: pd.DataFrame) -> pd.DataFrame:
    out = []
    for up in (True, False):
        for look, at in _looks(x).items():
            for i, name in enumerate(UP_NAMES if up else DOWN_NAMES):
                g = x[at]
                g = g[(g["up"] == up) & (g["band"] == i)]
                r = {"up": up, "look": look, "band": name, "n": len(g)}
                if len(g) >= 30:
                    r |= {k: float(g[k].mean()) for k in ("ups", "undone", "downs", "big_downs")} | {"undone_1": float((g["undone"] >= 1).mean()), "undone_3": float((g["undone"] >= 3).mean()), "ups_0": float((g["ups"] == 0).mean()), "fall": float(g["fall"].median()), "drift": float(g["drift"].median())}
                out.append(r)
    return pd.DataFrame(out)


def runs(d: pd.DataFrame, goal: float, ruler: str) -> pd.DataFrame:
    """Rises only: how many smaller ones in a row stood before each since the last one of the goal (or the start of the record)."""
    x = d[d["up"] & ~d["first"]].reset_index(drop=True)
    if RULERS[ruler] < 1:
        hit = (x["size"] >= np.log1p(goal) - EDGE).to_numpy()
    else:
        hit = (x["size"] >= goal * np.maximum(RULERS[ruler] * x["swing"], FLOOR) - EDGE).to_numpy()
    new = ((x["col"] != x["col"].shift()) | (x["seg"] != x["seg"].shift())).to_numpy()
    k, since, last, gap = np.zeros(len(x), int), 0, -1, np.full(len(x), np.nan)
    b, a = x["b"].to_numpy(), x["a"].to_numpy()
    for i in range(len(x)):
        if new[i]:
            since, last = 0, -1
        k[i] = since
        if last >= 0:
            gap[i] = a[i] - last
        if hit[i]:
            since, last = 0, b[i]
        else:
            since += 1
    return x.assign(hit=hit, k=k, gap=gap)[lambda z: z["known"] & (z["state"] != 3)]


def table_runs(d: pd.DataFrame, ruler: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(smaller rises before one of the goal; how often the next rise reached the goal after a number of smaller ones)."""
    out, ahead = [], []
    for goal in GOALS[ruler]:
        x = runs(d, goal, ruler)
        g = x[x["hit"]]
        by = x.groupby("col")["hit"].agg(["size", "sum"])
        out.append({"goal": goal, "rises": len(x), "reached": len(g), "share": len(g) / max(len(x), 1), "names": len(by), "never_names": int((by["sum"] == 0).sum()), "never_names_10": int(((by["sum"] == 0) & (by["size"] >= 10)).sum())}
                   | ({"mean": float(g["k"].mean()), "median": float(g["k"].median()), "p90": float(g["k"].quantile(.9)), "none": float((g["k"] == 0).mean()), "three": float((g["k"] >= 3).mean()), "ten": float((g["k"] >= 10).mean()), "gap": float(g["gap"].median())} if len(g) >= 30 else {}))
        mix = x["fifth"].value_counts(normalize=True)
        for name, lo, hi in BEFORE_RUN:
            y = x[x["k"].between(lo, hi)]
            if len(y) < 30:
                continue
            p, n = y.groupby("fifth")["hit"].mean(), y["fifth"].value_counts()
            q = [f for f in range(1, 6) if n.get(f, 0) >= 30]
            r = {"goal": goal, "before": name, "n": len(y), "next": float(y["hit"].mean()), "same_mix": float((p[q] * mix[q]).sum() / mix[q].sum()) if len(q) == 5 else np.nan}
            ahead.append(r | {e: float(y.loc[at, "hit"].mean()) if at.sum() >= 30 else np.nan for e, at in (("1994–2003", y["year"] <= 2003), ("2004–2013", y["year"].between(2004, 2013)), ("2014–2023", y["year"] >= 2014))})
    return pd.DataFrame(out), pd.DataFrame(ahead)


# --------------------------------------------------------------------------- W-3

def reason_of(code) -> str:
    """Group of a CRSP delisting code. Never from the return."""
    if code is None or not np.isfinite(code) or code < 200 or code == 500:
        return "미확인"
    c = int(code)
    return "합병" if c < 300 else "부실 · 요건 미달" if 520 <= c <= 569 or c == 574 or 580 <= c <= 599 else "기타"


def endings(m: op.Market, table: pd.DataFrame, panel_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per name: last session with a trade, whether the price ended before the data did, the code, the reason, the settlement."""
    T, by, out = len(m.dates), table.drop_duplicates("symbol").set_index("symbol"), []
    for j, s in enumerate(m.symbols):
        traded = np.flatnonzero(np.isfinite(m.close[:, j]) & (m.volume[:, j] > 0))
        r = {"col": j, "last": int(traded[-1]) if len(traded) else -1, "code": np.nan, "off": np.nan, "paid": np.nan, "status": "", "fixed": ""}
        if s in by.index:
            x = by.loc[s]
            r |= {"code": float(x["code"]), "off": float(np.searchsorted(m.dates, panel_dates[int(x["at"])]) - r["last"]) if x["at"] >= 0 else np.nan, "status": str(x["status"]), "fixed": x["how"]}
            if x["status"] in ("nonzero", "zero"):
                r["paid"] = float(x["dlret"])
        near = abs(r["off"]) <= GAP if np.isfinite(r["off"]) else False
        r["ended"] = r["last"] >= 0 and (r["last"] < T - 1 - GAP or near)
        r["reason"] = "" if not r["ended"] else reason_of(r["code"]) if near else "미확인"
        r["why_unknown"] = "" if r["reason"] != "미확인" else "코드가 없음" if not np.isfinite(r["code"]) else "사유 불명 코드(500)" if near else "코드의 날짜가 마지막 거래와 어긋남"
        r["old_rule"] = near and (r["code"] == 500 or 520 <= r["code"] <= 584)
        out.append(r)
    return pd.DataFrame(out)


def table_names(e: pd.DataFrame, m: op.Market) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(reasons, codes) over the names that were eligible at least one day."""
    x = e[e["ended"] & m.eligible.any(axis=0)[e["col"]]].copy()
    c = pd.DataFrame(np.where(m.volume > 0, m.close, np.nan)).ffill().to_numpy()
    x["year"] = np.asarray(m.dates.year)[x["last"]]
    for k in (20, 250):
        x[f"r{k}"] = [c[t, j] / c[t - k, j] - 1 if t >= k else np.nan for t, j in zip(x["last"], x["col"])]
    x["known_end"] = m.eligible[x["last"], x["col"]]
    out = []
    for name in (*REASONS, "전체", "옛 규칙의 성과 부진(500, 520–584)"):
        g = x if name == "전체" else x[x["old_rule"].astype(bool)] if name.startswith("옛") else x[x["reason"] == name]
        r = {"reason": name, "names": len(g), "share": len(g) / max(len(x), 1), "eligible_at_the_end": int(g["known_end"].sum()), "paid_known": int(g["paid"].notna().sum())} | {f"{a}–{b}": int(g["year"].between(a, b).sum()) for a, b in ((1994, 2003), (2004, 2013), (2014, 2023))}
        if len(g) >= 5:
            r |= {k: float(g[k].median()) for k in ("r20", "r250", "paid")} | {"r250_up": float((g["r250"].dropna() > 0).mean()), "paid_loss": float((g["paid"].dropna() <= -.05).mean()) if g["paid"].notna().any() else np.nan}
        out.append(r)
    n = x[x["code"].notna() & (x["why_unknown"] != "코드의 날짜가 마지막 거래와 어긋남")].groupby(["reason", "code"]).size().reset_index(name="names")
    small = n[n["names"] < 5].groupby("reason")["names"].sum().reset_index().assign(code="5종목 미만 코드의 합")
    why = x[x["reason"] == "미확인"]["why_unknown"].value_counts().rename_axis("code").reset_index(name="names").assign(reason="미확인 (이유)")
    return pd.DataFrame(out), pd.concat([n[n["names"] >= 5].astype({"code": int}), small, why], ignore_index=True)[["reason", "code", "names"]]


def table_ended_days(d: pd.DataFrame, e: pd.DataFrame, m: op.Market) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(buying days whose price ended within 250 sessions, by reason; share of every kind of experience that carries each reason)."""
    x = d.loc[d["room"] >= ex.SPAN].reset_index(drop=True)
    k = {a: b.to_numpy() for a, b in ex.kinds(x).items()}
    ends = k["가격이 끝남"]
    info = e.set_index("col")
    why = np.where(ends, x["col"].map(info["reason"]).replace("", "미확인"), "")
    last = x["col"].map(info["last"]).to_numpy()
    entry = m.open[x["t"] + 1, x["col"]].astype(float)
    traded = np.where(ends & (last > x["t"]), m.close[last, x["col"]] / entry - 1, np.nan)
    paid = (1 + traded) * (1 + x["col"].map(info["paid"]).to_numpy()) - 1
    out, over = [], []
    for name in (*REASONS, "전체"):
        at = ends if name == "전체" else why == name
        g = x[at]
        r = {"reason": name, "n": len(g), "share": len(g) / max(ends.sum(), 1), "names": g["col"].nunique()}
        if len(g) >= 30:
            t, p = pd.Series(traded[at]), pd.Series(paid[at])
            r |= {"up0.1": float((g["up0.1"] > 0).mean()), "up0.2": float((g["up0.2"] > 0).mean()), "up0.3": float((g["up0.3"] > 0).mean()), "dn0.2": float((g["dn0.2"] > 0).mean()), "max": float(g["max250"].median()), "min": float(g["min250"].median()), "last_trade": float(t.median()), "last_over": float((t.dropna() >= 0).mean()),
                  "stored_over": float((g["end250"] >= 0).mean()), "paid_known": float(p.notna().mean()), "settled": float(p.median()), "sessions_left": float(np.median(last[at] - g["t"]))}
            r |= {a: float(k[a][at].mean()) for a in ex.KINDS if a != "가격이 끝남"}
        out.append(r)
    for a in ex.KINDS:
        over.append({"kind": a, "n": int(k[a].sum()), "ended": ends[k[a]].sum() / max(k[a].sum(), 1)} | {r: (why[k[a]] == r).sum() / max(k[a].sum(), 1) for r in REASONS})
    return pd.DataFrame(out), pd.DataFrame(over)


def table_last_waves(books: dict, e: pd.DataFrame) -> pd.DataFrame:
    """The wave a price was in when it ended."""
    why, out = e.set_index("col")["reason"], []
    for ruler in FIXED:
        x = books[ruler]
        x = x[(x["state"] == 2) & x["known"]]
        for name in REASONS:
            g = x[x["col"].map(why) == name]
            if len(g) >= 5:
                out.append({"ruler": ruler, "reason": name, "names": len(g), "rising": float(g["up"].mean()), "size_up": float(np.median(pct(g.loc[g["up"], "size"], True))) if g["up"].any() else np.nan, "size_down": float(np.median(pct(g.loc[~g["up"], "size"], False))) if (~g["up"]).any() else np.nan})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- run

def eligible_days(m: op.Market) -> tuple[dict, pd.Series]:
    t, j = np.nonzero(m.eligible)
    d = pd.DataFrame({"year": np.asarray(m.dates.year)[t], "fifth": m.fifth[t, j]})
    return {k: len(d) if isinstance(at, slice) else int(at.sum()) for k, at in _looks(d).items()}, d["year"].value_counts()


def tables(m: op.Market, ended: np.ndarray, log=print, full: bool = True) -> tuple[dict, dict]:
    elig, by_year = eligible_days(m)
    books, t = {}, {}
    add = lambda k, x, ruler: t.setdefault(k, []).append(x.assign(ruler=ruler)[["ruler", *x.columns]])
    for ruler in RULERS:
        d = books[ruler] = waves(m, ruler, ended)
        if full:
            bad = recheck(m, d, ruler)
            log(f"{ruler} 눈금: 파동 {len(d):,}개, 다시 확인한 300개 가운데 어긋난 것 {bad}개")
            if bad:
                raise SystemExit("검산이 맞지 않음")
        add("waves", table_waves(d, elig), ruler), add("sizes", table_sizes(d, elig), ruler), add("left", table_left(d), ruler)
        add("before", table_before(earlier(d, m)), ruler)
        a, b = table_runs(d, ruler)
        add("runs", a, ruler), add("next", b, ruler)
        if full:
            add("years", table_years(d, by_year), ruler), add("same_day", table_same_day(d, len(m.dates)), ruler)
        if ruler in FIXED:
            add("name_years", table_name_years(d, m), ruler)
    t = {k: pd.concat(v, ignore_index=True) for k, v in t.items()}
    t["nested"] = table_nested(books)
    return t, books


def same_kinds(d: pd.DataFrame, stored: pd.DataFrame) -> dict:
    x = d[d["room"] >= ex.SPAN]
    n, s = {a: int(b.sum()) for a, b in ex.kinds(x).items()}, stored.set_index("kind")["n"]
    return {a: v - int(s[a]) for a, v in n.items()}


def main(argv: list[str] | None = None) -> None:
    from . import wave_index as wi
    ap = argparse.ArgumentParser(description="오름과 내림의 파동, 상승 앞의 반복, 가격이 끝난 사유")
    ap.add_argument("what", choices=("dry", "run"))
    for k in ("share", "days", "rises", "kinds", "fix", "panel", "key"):
        ap.add_argument(f"--{k}", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--code", default="")
    a = ap.parse_args(argv)
    t0, public, private, charts = time.time(), a.out / "public", a.out / "private", a.out / "charts_private"
    say = lambda what: print(f"[{time.time() - t0:5.0f}초, {a8.peak_mb() or 0:,.0f} MB] {what}", flush=True)
    if (public / "DONE").exists():
        raise SystemExit("결과가 이미 있음: 다시 돌리지 않음")
    want = list(dict.fromkeys(ex.CHOOSE + ["close_max20", "close_min20"]))
    names, key = {}, None
    if a.what == "dry":
        m = op.dry_market(names=200, sessions=1100)
        x, _, _ = op.every_day(m, lambda _: None)
        days, rises = {k: x[k] for k in want}, op.all_rises(m, .2).assign(drop=.2)
        at = [np.flatnonzero(np.isfinite(m.close[:, j]))[-1] for j in range(0, 200, 7)]
        fix = pd.DataFrame({"symbol": m.symbols[::7], "how": "normal", "code": np.resize([231, 574, 331, 500], len(at)), "at": at, "status": np.resize(["zero", "nonzero", "missing blank"], len(at)), "dlret": np.resize([0, -.4, 0], len(at))})
        panel_dates = m.dates
    else:
        m = op.read_input(a.share)
        x = pd.read_parquet(a.days, columns=want)
        days, rises = {k: x[k].to_numpy() for k in want}, pd.read_parquet(a.rises, columns=["col", "size", "eligible", "drop"])
        fix = pd.read_parquet(a.fix).astype({"symbol": str})
        panel_dates = op.bm.read_wide(a.panel / "close.parquet", [op.bm.BENCHMARK]).index
        info = pd.read_csv(a.panel / "info.csv", dtype={"symbol": str, "name": str})
        names = info.set_index("symbol")["name"].fillna("").to_dict()
        key = pd.read_csv(a.key, dtype={"winner_symbol": str, "failure_symbol": str}) if a.key else None
        if m.dates[-1] > pd.Timestamp("2023-12-31"):
            raise SystemExit("2024년 자료가 들어 있음")
    del x
    end = endings(m, fix, panel_dates)
    ended = end["ended"].to_numpy()
    say(f"가격 {m.close.shape}, 마지막 날 {m.dates[-1].date()}, 가격이 끝난 종목 {int(ended.sum())}")
    d = ex.rows(m, lambda _: None)
    differ = same_kinds(d, pd.read_csv(a.kinds)) if a.kinds else {}
    say(f"experience_01의 유형 건수와의 차이: {differ}")
    if any(differ.values()):
        raise SystemExit("저장된 유형 건수와 맞지 않음")
    t = {}
    t["ended_names"], t["ended_codes"] = table_names(end, m)
    t["ended_days"], t["ended_kinds"] = table_ended_days(d, end, m)
    cards = wi.cards(m, d, days, key, end)                         # which old chart shows which name and day
    del d
    say(f"끝난 사유의 표와 차트 {len(cards)}개의 목록")
    w, books = tables(m, ended, say)
    t |= w
    t["coverage"], t["last_waves"] = table_coverage(days, books), table_last_waves(books, end)
    z, r = books["20%"], rises[(rises["drop"] == .2) & (rises["eligible"] > 0)]
    t["with_c16"] = pd.DataFrame([{"from": k, "c16": int((r["size"] >= k - EDGE).sum()), "here": int((z["up"] & (z["days_known"] > 0) & (z["size"] >= np.log1p(k) - EDGE)).sum())} for k in (.3, .5, 1.0, 2.0)])
    say("파동의 표 끝")
    private.mkdir(parents=True, exist_ok=True), charts.mkdir(parents=True, exist_ok=True)
    pd.concat([b.assign(ruler=k) for k, b in books.items()], ignore_index=True).to_parquet(private / "waves.parquet", index=False)
    end.assign(symbol=m.symbols).to_parquet(private / "endings.parquet", index=False)
    t["index"] = wi.write(m, cards, books["10%"], names, charts / "chart_index.pdf")
    say("차트 색인 끝")
    del days, books
    op.save(public, t)
    ref, _ = tables(op.reorder(m, apart=True), ended, lambda _: None, full=False)
    op.save(public, ref, "ref2_")
    meta = {"task": "C-16 step 1: W-1, W-2, W-3", "code": a.code, "group": 0, "from": str(m.dates[0].date()), "to": str(m.dates[-1].date()), "names": len(m.symbols), "eligible_days": int(m.eligible.sum()), "differ_from_experience_01": differ, "recheck": "300 waves per ruler, 0 different", "charts": len(cards), "accounts_run": False,
            "seconds": round(time.time() - t0, 1), "peak_memory_mb": a8.peak_mb(), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (public / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (public / "DONE").write_text(meta["finished"] + "\n", encoding="utf-8")
    say(f"끝: {public}")


if __name__ == "__main__":
    main()
