"""What every buying day offered in the 250 sessions after it (C-16 step 1; definition: docs/research/lab/2026-12-30_opportunity_01_definition.md).

    python -m lab.opportunity_study check|run --panel DIR --stored FILE --fix FILE --eligible FILE --out DIR [--code HASH]
    python -m lab.opportunity_study reference --share DIR --out DIR   # second reference, from the stored input
    python -m lab.opportunity_study dry --out DIR                 # made-up prices

scan() takes the daily prices of one stock and any set of base days t (the evening the name was known to be eligible). Entry is
the open of t+1, session k = 1..250 is day t+k, so session 1 is the day of the purchase. Nothing between two report marks is
skipped: highest and lowest return, the session they fell on, first reach of every level, sessions above it, and what was given
back are taken from all 250 sessions. "close" uses closes only, "day" the day's high and low, "calm" the same with the spikes cut to
the open and close. The order of the high and the low inside one day is unknown, so `before` holds the lowest value of the EARLIER
sessions only (0 when none was below the entry).

The paths themselves are never stored: they overlap, and any of them can be rebuilt from the price panel. rises() lists the
separate rises of a stock, each once, whatever the base days are. All of it is measured afterwards: a peak is not a realised return
and was not known on its day.
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import asym_study as a8
from . import bigmove_study as bm
from . import clean_calendar as cc

SPAN = 250
MARKS = (5, 10, 20, 60, 120, 250)                                  # report marks only
UPS = (.1, .2, .3, .5, 1.0, 2.0)
DOWNS = (.1, .2, .3, .5)
SHAPE_UPS = (.3, .5, 1.0)                                          # levels the four shapes are counted for
AGAIN_DROP, SPIKE, ERAS = .2, .2, 4                                # eras 0..2 of the tables, 3 = less than 250 sessions left
EDGE = 1e-6                                                        # float32 prices: a level counts as reached within this


def _first(mask_not_yet: np.ndarray) -> np.ndarray:
    """Session of the first True of ~mask along a monotone row; 0 = never."""
    n = mask_not_yet.sum(axis=1)
    return np.where(n == mask_not_yet.shape[1], 0, n + 1).astype("int16")


def _pick(a: np.ndarray, session: np.ndarray, missing: float) -> np.ndarray:
    """a at the given session (1-based) of each row; missing where the session is 0."""
    return np.where(session > 0, a[np.arange(len(a)), np.maximum(session, 1) - 1], missing)


def _block(o, series: dict, base, era) -> dict:
    n, out = len(base), {}
    at = base[:, None] + np.arange(1, SPAN + 1)
    entry = o[base + 1][:, None]
    c = series["close"][0][at] / entry - 1
    seen = np.isfinite(c)
    out["seen"] = seen.sum(axis=1).astype("int16")
    for kind, (H, L) in series.items():
        u, d = (c, c) if kind == "close" else (H[at] / entry - 1, L[at] / entry - 1)
        u, d = np.where(np.isfinite(u), u, -np.inf), np.where(np.isfinite(d), d, np.inf)
        top, low = np.maximum.accumulate(u, axis=1), np.minimum.accumulate(d, axis=1)
        for m in MARKS:
            out[f"{kind}_max{m}"], out[f"{kind}_min{m}"] = top[:, m - 1], low[:, m - 1]
            out[f"{kind}_max{m}_day"], out[f"{kind}_min{m}_day"] = (u[:, :m].argmax(axis=1) + 1).astype("int16"), (d[:, :m].argmin(axis=1) + 1).astype("int16")
        for x in UPS:
            k = _first(top < x - EDGE)
            out[f"{kind}_up{x:g}"] = k
            out[f"{kind}_before{x:g}"] = np.where(k == 1, 0, np.minimum(_pick(low, np.maximum(k - 1, 0), 0), 0)).astype("float32")
            out[f"{kind}_before{x:g}"][k == 0] = np.nan
        for x in DOWNS:
            out[f"{kind}_dn{x:g}"] = _first(low > -x + EDGE)
        if kind == "close":
            close_u, close_d, close_top = u, d, top
    steps, curve = np.arange(1, SPAN + 1, dtype="int16"), []
    for x in UPS:
        above = close_u >= x - EDGE
        out[f"above{x:g}"] = above.sum(axis=1).astype("int16")
        curve.append(np.stack([above[era == e].sum(axis=0) for e in range(ERAS)]))
        out[f"longest{x:g}"] = (steps - np.maximum.accumulate(np.where(above, 0, steps), axis=1)).max(axis=1)
        # a visit starts where the last real close was below the level
        last = np.maximum.accumulate(np.where(seen, steps, 0), axis=1)
        prior = np.concatenate([np.zeros((n, 1), "int16"), last[:, :-1]], axis=1)
        was = np.where(prior > 0, np.take_along_axis(above, np.maximum(prior, 1).astype(int) - 1, axis=1), False)
        out[f"visits{x:g}"] = (above & ~was).sum(axis=1).astype("int16")
    peak = out[f"close_max{SPAN}_day"].astype(int)
    later = steps[None, :] > peak[:, None]
    best = close_top[:, -1]
    fall = np.where(later, close_d, np.inf).min(axis=1)
    out["after_low"] = np.where(np.isfinite(fall), fall, np.nan).astype("float32")
    half = later & (close_d <= (best / 2)[:, None])
    out["half_day"] = np.where((best > 0) & half.any(axis=1), half.argmax(axis=1) + 1, 0).astype("int16")
    dip = np.where(later | ~seen, 0, (1 + close_d) / (1 + np.maximum(close_top, 0)) - 1)
    out["dip_to_top"] = np.minimum(dip.min(axis=1), 0).astype("float32")
    # the last real close up to a mark: the end return of the older studies, kept beside the rest
    last = np.maximum.accumulate(np.where(seen, steps, 0), axis=1)
    for m in MARKS:
        out[f"end{m}"] = _pick(c, last[:, m - 1].astype(int), np.nan).astype("float32")
    for x in SHAPE_UPS:
        k = out[f"close_up{x:g}"].astype(int)
        after = (k[:, None] > 0) & (steps[None, :] > k[:, None])
        low = np.where(after, close_d, np.inf).min(axis=1)
        out[f"after{x:g}"] = np.where(np.isfinite(low), low, np.nan).astype("float32")
        fallen = after & (1 + close_d <= (1 - AGAIN_DROP) * (1 + close_top) + EDGE)
        since = np.maximum.accumulate(fallen, axis=1)
        floor = np.minimum.accumulate(np.where(since, close_d, np.inf), axis=1)
        out[f"again{x:g}"] = (since & np.isfinite(floor) & (1 + close_u >= (1 + x) * (1 + floor) - EDGE)).any(axis=1)
    out["curve_above"] = np.stack(curve, axis=1)
    return out


def spikes(o, h, l, c, v) -> tuple[np.ndarray, np.ndarray]:
    """High and low with the days more than SPIKE beyond the open and close cut back to them."""
    top, low = np.fmax(o, c), np.fmin(o, c)
    with np.errstate(all="ignore"):
        return np.where((v > 0) & (h > top * (1 + SPIKE)), top, h), np.where((v > 0) & (l < low * (1 - SPIKE)), low, l)


def scan(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, base: np.ndarray, calm: tuple | None = None, era: np.ndarray | None = None, chunk: int = 512) -> dict:
    """{measure: one value per base day} and curve_above[era, level, session] = base days above each level on every session 1..250."""
    pad = np.full(SPAN + 1, np.nan, "float32")
    add = lambda x: np.concatenate([x, pad])
    series = {"close": (add(c), add(c)), "day": (add(h), add(l))} | ({"calm": (add(calm[0]), add(calm[1]))} if calm else {})
    era = np.zeros(len(base), int) if era is None else era
    with np.errstate(all="ignore"):
        parts = [_block(o, series, base[a:a + chunk], era[a:a + chunk]) for a in range(0, len(base), chunk)]
    return {k: sum(p[k] for p in parts) if k == "curve_above" else np.concatenate([p[k] for p in parts]) for k in parts[0]}


def rises(c: np.ndarray, drop: float, least: float) -> list[tuple[int, int, bool]]:
    """[(session of the low, session of the highest close, ended)]: a rise ends once a close is `drop` below its highest close,
    or below the low it started from.
    Seen afterwards only: the low and the top are not known on their own day."""
    out, low, top = [], None, None
    for s in np.flatnonzero(np.isfinite(c)):
        v = float(c[s])
        if low is None:
            low = top = s
        elif v < c[low]:                                           # under its own start: whatever it was, it is over
            if c[top] / c[low] - 1 >= least:
                out.append((int(low), int(top), True))
            low = top = s
        elif v > c[top]:
            top = s
        elif v <= c[top] * (1 - drop):
            if c[top] / c[low] - 1 >= least:
                out.append((int(low), int(top), True))
            low = top = s
    if low is not None and c[top] / c[low] - 1 >= least:
        out.append((int(low), int(top), False))
    return out


# --------------------------------------------------------------------------- the market

@dataclass
class Market:
    dates: pd.DatetimeIndex
    symbols: np.ndarray
    open: np.ndarray                                               # float32, sessions x names; NaN = none
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray                                              # real closes only, the corrected delisting bar included
    volume: np.ndarray
    eligible: np.ndarray                                           # known at the close of the day, 1994 on
    fifth: np.ndarray                                              # volatility fifth of the day, 0 = unknown
    vol: np.ndarray
    rank: np.ndarray                                               # market value rank

    @property
    def normal(self) -> np.ndarray:
        return np.isfinite(self.open) & (self.open > 0) & (self.volume > 0)


def tidy(h, l, c, v) -> tuple[np.ndarray, np.ndarray]:
    """High and low only where the stock traded; elsewhere (quotes, delisting bars, gaps) they are the close."""
    ok = (v > 0) & np.isfinite(h) & np.isfinite(l) & np.isfinite(c)
    return np.where(ok, np.fmax(h, c), c).astype("float32"), np.where(ok, np.fmin(l, c), c).astype("float32")


def crsp_market(panel: Path, stored: Path, fix: Path, eligible: Path) -> Market:
    g = cc.Group(panel, stored, fix, True, pd.read_parquet(eligible))
    p, b = g.p, cc.Board(g.p)
    if not cc.sessions_of(p.dates).all() or p.dates[-1] > pd.Timestamp("2023-12-31"):
        raise SystemExit("휴장일 줄이나 2024년 자료가 남아 있음")
    names = [str(s) for s in p.symbols]
    raw = {f: bm.read_wide(panel / f"{f}.parquet", names).reindex(index=p.dates, columns=names).to_numpy("float32") for f in ("high", "low")}
    h, l = tidy(raw["high"], raw["low"], p.close, p.volume)
    el = p.eligible.copy()
    el[:b.start] = False
    return Market(p.dates, np.array(names), p.open, h, l, p.close, p.volume, el, b.fifth, b.vol, p.cap_rank)


def dry_market(names: int = 60, sessions: int = 1800, seed: int = 0) -> Market:
    r = np.random.default_rng(seed)
    dates = pd.bdate_range("1998-01-02", periods=sessions)
    sig = r.uniform(.012, .045, names)
    c = 20 * np.exp(np.cumsum(r.standard_t(4, (sessions, names)) * sig / np.sqrt(2), axis=0))
    o = np.vstack([c[:1], c[:-1]]) * np.exp(r.normal(0, .004, c.shape))
    h, l = np.maximum(o, c) * np.exp(abs(r.normal(0, .008, c.shape))), np.minimum(o, c) * np.exp(-abs(r.normal(0, .008, c.shape)))
    v = np.full(c.shape, 1e6)
    for j in range(0, names, 7):                                   # names that end, the last bar without trading
        o[1200:, j] = h[1200:, j] = l[1200:, j] = c[1200:, j] = np.nan
        v[1199:, j] = 0
    v[500:503, 3] = 0
    h[700, 5] *= 1.6
    f = lambda x: x.astype("float32")
    h, l = tidy(f(h), f(l), f(c), v)
    el = np.isfinite(c) & (np.arange(sessions)[:, None] > 260) & (v > 0)
    vol = pd.DataFrame(np.log(c)).diff().rolling(60).std().to_numpy()
    fifth = np.nan_to_num(np.ceil(pd.DataFrame(np.where(el, vol, np.nan)).rank(axis=1, pct=True).to_numpy() * 5)).astype(int)
    return Market(dates, np.array([f"X{j}" for j in range(names)]), f(o), h, l, f(c), f(v), el, fifth, f(vol), np.tile(np.arange(names) * 50 + 1, (sessions, 1)).astype("float32"))


def reorder(m: Market, seed: int = 20261230, apart: bool = False) -> Market:
    """apart: moves of the day after an eligible evening are only exchanged with each other, all other moves with each other. Without it
    (the first reference of C-16) moves of a stock's cheap or tiny years land on its eligible days, and big rises become too frequent.
    The same daily moves of every stock in another order: a day's open, high, low, close (against the close before) and volume stay
    together; the first close, days without a price and a last bar without trading stay where they are. Eligible days are not moved."""
    rng = np.random.default_rng(seed)
    x = {k: getattr(m, k).copy() for k in ("open", "high", "low", "close", "volume")}
    for j in range(len(m.symbols)):
        at = np.flatnonzero(np.isfinite(m.close[:, j]))
        if len(at) < 3:
            continue
        c = m.close[at, j].astype(float)
        fixed = m.volume[at[-1], j] == 0
        move = np.arange(1, len(at) - fixed)
        order = np.arange(1, len(at))
        if apart:
            state = m.eligible[at[move - 1], j]
            for part in (move[state], move[~state]):
                order[part - 1] = rng.permutation(part)
        else:
            order[:len(move)] = rng.permutation(move)
        with np.errstate(all="ignore"):
            step = c[1:] / c[:-1]
            new = c[0] * np.r_[1.0, np.cumprod(step[order - 1])]
            x["close"][at, j] = new
            for k in ("open", "high", "low"):
                x[k][at[1:], j] = (getattr(m, k)[at, j].astype(float)[order] / c[order - 1]) * new[:-1]
        x["volume"][at[1:], j] = m.volume[at, j][order]
    return Market(m.dates, m.symbols, x["open"], x["high"], x["low"], x["close"], x["volume"], m.eligible, m.fifth, m.vol, m.rank)


def era_of(year: np.ndarray) -> np.ndarray:
    return np.where(year <= 2003, 0, np.where(year <= 2013, 1, 2))


# --------------------------------------------------------------------------- one row per buying day, one row per rise

def every_day(m: Market, log=print) -> tuple[dict, np.ndarray, pd.DataFrame]:
    """(rows as {name: array}, curve_above[era, level, session], counts)."""
    T, normal = len(m.dates), m.normal
    nxt = np.vstack([normal[1:], np.zeros((1, normal.shape[1]), bool)])
    n = int((m.eligible & nxt).sum())
    count = [("적격 거래일", int(m.eligible.sum())), ("마지막 거래일이라 다음 날이 없음", int(m.eligible[-1].sum())), ("다음 거래일에 정상 시가나 거래가 없음", int((m.eligible & ~nxt)[:-1].sum())), ("매수일", n)]
    out, curve, at, year = {}, 0, 0, np.asarray(m.dates.year)
    for j in range(len(m.symbols)):
        t = np.flatnonzero(m.eligible[:, j] & nxt[:, j])
        if not len(t):
            continue
        o, h, l, c, v = (getattr(m, k)[:, j] for k in ("open", "high", "low", "close", "volume"))
        era = np.where(T - 1 - t >= SPAN, era_of(year[t]), 3)
        x = scan(o, h, l, c, t, spikes(o, h, l, c, v), era)
        curve = curve + x.pop("curve_above")
        x |= {"t": t.astype("int32"), "col": np.full(len(t), j, "int16"), "room": np.minimum(T - 1 - t, SPAN).astype("int16"), "fifth": m.fifth[t, j].astype("int8"), "rank": m.rank[t, j].astype("float32")}
        for k, a in x.items():
            if k not in out:
                out[k] = np.empty(n, a.dtype if a.dtype != np.float64 else "float32")
            out[k][at:at + len(t)] = a
        at += len(t)
        if j % 200 == 0:
            log(f"종목 {j + 1:,}/{len(m.symbols):,}, 매수일 {at:,}")
    if at != n:
        raise AssertionError("매수일 수가 맞지 않음")
    count += [("  250거래일이 2023년 안에 다 있음", int((out["room"] == SPAN).sum())), ("  그 전에 가격이 끝난 것 (상장폐지 등)", int(((out["room"] == SPAN) & (out["seen"] < SPAN * .9)).sum())), ("종목", len(np.unique(out["col"])))]
    return out, curve, pd.DataFrame(count, columns=["what", "n"])


def all_rises(m: Market, drop: float, least: float = .3) -> pd.DataFrame:
    """One row per rise that has an eligible day between its low and its top."""
    rows, normal, T = [], m.normal, len(m.dates)
    for j in range(len(m.symbols)):
        c = m.close[:, j].astype(float)
        el = np.flatnonzero(m.eligible[:, j])
        if not len(el):
            continue
        filled = pd.Series(c).ffill().to_numpy()
        found = rises(m.close[:, j], drop, least)
        for i, (a, b, done) in enumerate(found):
            inside = el[(el >= a) & (el <= b)]
            r = {"col": j, "low": a, "top": b, "done": done, "size": c[b] / c[a] - 1, "days": b - a, "eligible": len(inside)}
            if len(inside):
                x = c[a:b + 1]
                x = x[np.isfinite(x)]
                g = np.diff(np.log(x))
                r["half_days"] = int(np.searchsorted(np.cumsum(np.sort(g)[::-1]), np.log(x[-1] / x[0]) / 2) + 1)
                r["deepest"] = float((x / np.maximum.accumulate(x) - 1).min())
                r["dips5"], r["dips10"] = dips(x, .05), dips(x, .10)
                for k in (.3, .5):
                    hit = np.flatnonzero(x >= x[0] * (1 + k) - EDGE)
                    r[f"to{k:g}"] = int(np.flatnonzero(c[a:b + 1] >= x[0] * (1 + k) - EDGE)[0]) if len(hit) else np.nan
                    r[f"held{k:g}"] = int((c[a:min(b + SPAN, T - 1) + 1] >= x[0] * (1 + k) - EDGE).sum()) if len(hit) else np.nan
                tail = c[b + 1:min(b + SPAN, T - 1) + 1]
                gone = np.flatnonzero(tail <= (c[a] + c[b]) / 2)
                r["fade"] = int(gone[0]) + 1 if len(gone) else np.nan
                r["fade_known"] = bool(len(gone) or b + SPAN <= T - 1)
                r["passed"] = float(np.log(c[inside[0]] / c[a]) / np.log(c[b] / c[a])) if np.isfinite(c[inside[0]]) else np.nan
                t = inside[inside < b]
                t = t[normal[t + 1, j]]
                left = c[b] / m.open[t + 1, j].astype(float) - 1
                good = left >= .3 - EDGE
                r["window"], r["best_left"] = int(good.sum()), float(left.max()) if len(left) else np.nan
                r["day_top"] = float(np.nanmax(m.high[a:b + 1, j]) / c[a] - 1)
                r["next"] = found[i + 1][0] - b if i + 1 < len(found) else np.nan
                r["year"], r["fifth"], r["rank"] = int(m.dates[inside[0]].year), int(m.fifth[inside[0], j]), float(m.rank[inside[0], j])
            rows.append(r)
    return pd.DataFrame(rows)


def dips(x: np.ndarray, d: float) -> int:
    """How many separate falls of d or more from the highest close so far (a new one only after a new highest close)."""
    n, top, under = 0, x[0], False
    for v in x:
        if v > top:
            top, under = v, False
        elif not under and v <= top * (1 - d):
            n, under = n + 1, True
    return n


# --------------------------------------------------------------------------- tables

LOOKS = {"전체": lambda r: slice(None), "1994–2003": lambda r: r["era"] == 0, "2004–2013": lambda r: r["era"] == 1, "2014–2023": lambda r: r["era"] == 2} \
    | {f"변동성 {q}분위": (lambda r, q=q: r["fifth"] == q) for q in range(1, 6)} \
    | {"시총 1–500위": lambda r: r["rank"] <= 500, "시총 501–1500위": lambda r: (r["rank"] > 500) & (r["rank"] <= 1500), "시총 1501–3000위": lambda r: r["rank"] > 1500}
SHORT = ("전체", "1994–2003", "2004–2013", "2014–2023")
Q = (.1, .25, .5, .75, .9)


def _view(r: dict, look: str):
    at = LOOKS[look](r)
    if isinstance(at, slice):
        return lambda k: r[k]
    at = np.flatnonzero(at)
    return lambda k: r[k][at]


def _q(name: str, x: np.ndarray) -> dict:
    return {f"{name}_p{round(100 * q)}": v for q, v in zip(Q, np.quantile(x.astype(float), Q))} if len(x) else {}


def table_reach(r: dict) -> pd.DataFrame:
    rows = []
    for look in LOOKS:
        g = _view(r, look)
        room, col = g("room"), g("col")
        for m in MARKS:
            ok = room >= m
            for kind in ("close", "day", "calm"):
                for side, levels in (("up", UPS), ("dn", DOWNS)):
                    for x in levels:
                        k = g(f"{kind}_{side}{x:g}")
                        hit = ok & (k > 0) & (k <= m)
                        rows.append({"look": look, "mark": m, "kind": kind, "level": x if side == "up" else -x, "n": int(ok.sum()), "reached": int(hit.sum()), "share": hit.sum() / max(ok.sum(), 1), "names": len(np.unique(col[hit]))})
    return pd.DataFrame(rows)


def table_extremes(r: dict) -> pd.DataFrame:
    rows = []
    for look in LOOKS:
        g = _view(r, look)
        room = g("room")
        for m in MARKS:
            ok = room >= m
            for kind in ("close", "day"):
                rows.append({"look": look, "mark": m, "kind": kind, "n": int(ok.sum())} | {k: v for a in ("max", "min") for k, v in (_q(a, g(f"{kind}_{a}{m}")[ok]) | _q(f"{a}_day", g(f"{kind}_{a}{m}_day")[ok])).items()} | _q("end", g(f"end{m}")[ok & np.isfinite(g(f"end{m}"))]))
    return pd.DataFrame(rows)


def table_paths(r: dict) -> pd.DataFrame:
    """Buying days with 250 sessions left that reached a level (close), and those that did not."""
    rows = []
    for look in LOOKS:
        g = _view(r, look)
        full = g("room") == SPAN
        low, end, end60 = g(f"close_min{SPAN}"), g(f"end{SPAN}"), g("end60")
        for x in UPS:
            k = g(f"close_up{x:g}")
            a, no = full & (k > 0), full & (k == 0)
            before, above, visits = g(f"close_before{x:g}")[a], g(f"above{x:g}")[a], g(f"visits{x:g}")[a]
            base = {"look": look, "level": x, "n": int(full.sum()), "reached": int(a.sum())}
            if a.sum() < 30:
                rows.append(base)
                continue
            base |= _q("day", k[a]) | _q("before", before) | _q("above", above) | _q("longest", g(f"longest{x:g}")[a]) | {f"before_under{round(100 * d)}": (before <= -d).mean() for d in (.05, .1, .15, .2, .3)}
            base |= {"above_1": (above <= 1).mean(), "above_5": (above <= 5).mean(), "above_20": (above <= 20).mean(), "above_60_up": (above >= 60).mean(), "visits_2": (visits >= 2).mean(), "visits_5": (visits >= 5).mean()}
            base |= {"end250_over": (end[a] >= x - EDGE).mean(), "end250_loss": (end[a] < 0).mean(), "end60_over": (end60[a] >= x - EDGE).mean(), "within60": (k[a] <= 60).mean()}
            base |= _q("others_min", low[no]) | {f"others_under{round(100 * d)}": (low[no] <= -d).mean() for d in (.1, .15, .2, .3)} | {f"all_under{round(100 * d)}": (low[full] <= -d).mean() for d in (.1, .15, .2, .3)}
            rows.append(base)
    return pd.DataFrame(rows)


def shapes_of(r: dict, x: float, at=slice(None)) -> dict:
    k = r[f"close_up{x:g}"][at]
    hit = (k > 0) & (r["room"][at] == SPAN)
    after = r[f"after{x:g}"][at]
    return {"도달": hit, "빠른 급등 뒤 하락": hit & (k <= 20) & (after < x / 2), "하락 뒤 상승": hit & (r[f"close_before{x:g}"][at] <= -.15), "정체 뒤 상승": hit & (k > 60) & (r["close_max60"][at] < .15) & (r["close_min60"][at] > -.15), "반복 기회": hit & r[f"again{x:g}"][at]}


def table_shapes(r: dict) -> pd.DataFrame:
    rows = []
    for look in LOOKS:
        at = LOOKS[look](r)
        full = int((r["room"][at] == SPAN).sum())
        for x in SHAPE_UPS:
            s = shapes_of(r, x, at)
            end, end60, col = r[f"end{SPAN}"][at], r["end60"][at], r["col"][at]
            any_ = np.zeros(len(col), bool)
            for name, a in s.items():
                any_ |= a if name != "도달" else False
            for name, a in (s | {"네 모양 중 하나 이상": any_, "어느 모양도 아님": s["도달"] & ~any_}).items():
                n = int(a.sum())
                rows.append({"look": look, "level": x, "shape": name, "n": n, "names": len(np.unique(col[a])), "of_days": n / max(full, 1), "of_reached": n / max(int(s["도달"].sum()), 1)} | ({"end250_under": (end[a] < x - EDGE).mean(), "end60_under": (end60[a] < x - EDGE).mean(), "both_under": ((end[a] < x - EDGE) & (end60[a] < x - EDGE)).mean()} if n else {}))
    return pd.DataFrame(rows)


def table_giveback(r: dict) -> pd.DataFrame:
    """From the highest close of the 250 sessions on, for days whose highest close was at least a level."""
    rows = []
    for look in SHORT:
        g = _view(r, look)
        full, top, day = g("room") == SPAN, g(f"close_max{SPAN}"), g(f"close_max{SPAN}_day").astype(int)
        for lo in UPS:
            a = full & (top >= lo - EDGE)
            if a.sum() < 30:
                continue
            half, end = g("half_day")[a].astype(int), g(f"end{SPAN}")[a]
            wait = (half - day[a])[half > 0]
            rows.append({"look": look, "level": lo, "n": int(a.sum()), "gave_half": (half > 0).mean(), "half_in_20": ((half > 0) & (half - day[a] <= 20)).mean()} | _q("wait", wait) | _q("top_day", day[a]) | _q("dip", g("dip_to_top")[a]) | _q("kept", end / top[a]) | {"top_last_20": (day[a] > SPAN - 20).mean()})
    return pd.DataFrame(rows)


def table_intraday(r: dict) -> pd.DataFrame:
    rows = []
    for look in SHORT:
        g = _view(r, look)
        room = g("room")
        for x in UPS:
            c, d, calm = g(f"close_up{x:g}").astype(int), g(f"day_up{x:g}").astype(int), g(f"calm_up{x:g}").astype(int)
            for m in MARKS:
                ok = room >= m
                C, D, E = ok & (c > 0) & (c <= m), ok & (d > 0) & (d <= m), ok & (calm > 0) & (calm <= m)
                row = {"look": look, "level": x, "mark": m, "n": int(ok.sum()), "close": C.sum(), "day": D.sum(), "calm": E.sum(), "day_only": (D & ~C).sum(), "calm_only": (E & ~C).sum(), "same_day": (C & (c == d)).sum()}
                if C.any():
                    row |= _q("lead", (c - d)[C])
                both = np.zeros(len(d), bool)
                for y in DOWNS:
                    both |= D & (d == g(f"day_dn{y:g}"))
                rows.append(row | {"order_unknown": both.sum()})
    return pd.DataFrame(rows)


def table_curves(r: dict, above: np.ndarray) -> pd.DataFrame:
    """Every session 1..250, buying days with 250 sessions left: share that has reached a level by then, share that closes above it."""
    rows = []
    for e, look in enumerate(SHORT):
        full = (r["room"] == SPAN) & (True if e == 0 else r["era"] == e - 1)
        n = full.sum()
        if not n:
            continue
        over = above[:3].sum(axis=0) if e == 0 else above[e - 1]
        d = {"look": look, "session": np.arange(1, SPAN + 1), "n": n}
        for kind in ("close", "day"):
            for side, levels in (("up", UPS), ("dn", DOWNS)):
                for x in levels:
                    d[f"{kind}_{side}{x:g}"] = np.bincount(r[f"{kind}_{side}{x:g}"][full], minlength=SPAN + 1)[1:].cumsum() / n
        for i, x in enumerate(UPS):
            d[f"above{x:g}"] = over[i] / n
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True)


def table_years(r: dict, dates: pd.DatetimeIndex) -> pd.DataFrame:
    full = r["room"] == SPAN
    d = pd.DataFrame({"year": np.asarray(dates.year)[r["t"][full]], "days": 1} | {f"up{x:g}": r[f"close_up{x:g}"][full] > 0 for x in (.3, .5, 1.0, 2.0)} | {f"dn{x:g}": r[f"close_dn{x:g}"][full] > 0 for x in (.3, .5)})
    g = d.groupby("year")
    return pd.concat([g["days"].sum(), g[[c for c in d if c not in ("year", "days")]].mean()], axis=1).reset_index()


def table_rises(books: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(counts and shapes per ruler, size and look; how many days a rise could be bought; per year)."""
    rows, windows, years = [], [], []
    for drop, d in books.items():
        e = d[d["eligible"] > 0]
        looks = {"전체": e, "1994–2003": e[e["year"] <= 2003], "2004–2013": e[e["year"].between(2004, 2013)], "2014–2023": e[e["year"] >= 2014]} | {f"변동성 {q}분위": e[e["fifth"] == q] for q in range(1, 6)}
        for look, x in looks.items():
            for size in (.3, .5, 1.0, 2.0):
                g = x[x["size"] >= size - EDGE]
                row = {"drop": drop, "look": look, "size_from": size, "n": len(g), "names": g["col"].nunique(), "running": int((~g["done"].astype(bool)).sum()), "never_eligible": int(((d["eligible"] == 0) & (d["size"] >= size)).sum()) if look == "전체" else np.nan}
                if len(g) >= 30:
                    for k in ("size", "days", "to0.3", "to0.5", "half_days", "deepest", "held0.3", "held0.5", "fade", "next", "passed", "window", "best_left"):
                        row |= _q(k, g[k].dropna().to_numpy())
                    known = g[g["fade_known"].astype(bool)]
                    row |= {"dips10_1": (g["dips10"] >= 1).mean(), "dips10_3": (g["dips10"] >= 3).mean(), "faded_250": known["fade"].notna().mean(), "faded_20": (known["fade"] <= 20).mean(), "passed_half": (g["passed"] >= .5).mean(), "no_window": (g["window"] == 0).mean(), "top_first_1pct_names": g["col"].value_counts().head(max(1, g["col"].nunique() // 100)).sum() / len(g)}
                    w = g["window"].to_numpy(float)
                    w = w[w > 0]
                    windows.append({"drop": drop, "look": look, "size_from": size, "n": len(g), "n_window": len(w), "none": (g["window"] == 0).mean()} | {f"to_{k}": (w <= k).mean() for k in (1, 2, 5, 10, 20, 60)} | {f"grid{k}_misses": np.maximum(1 - w / k, 0).mean() for k in (5, 20)})
                rows.append(row)
        for size in (.3, .5, 1.0, 2.0):
            years.append(e[e["size"] >= size - EDGE].groupby("year").agg(n=("size", "size"), names=("col", "nunique")).reset_index().assign(drop=drop, size_from=size))
    return pd.DataFrame(rows), pd.DataFrame(windows), pd.concat(years, ignore_index=True)


def tables(m: Market, log=print) -> tuple[dict, dict, dict]:
    r, above, count = every_day(m, log)
    r["era"] = era_of(np.asarray(m.dates.year)[r["t"]]).astype("int8")
    log("경로 계산 끝")
    books = {drop: all_rises(m, drop) for drop in (.2, .1, .3)}
    log("상승 목록 끝")
    rise, window, by_year = table_rises(books)
    t = {"counts": count, "reach": table_reach(r), "extremes": table_extremes(r), "paths": table_paths(r), "shapes": table_shapes(r), "giveback": table_giveback(r), "intraday": table_intraday(r), "curves": table_curves(r, above), "years": table_years(r, m.dates),
         "rises": rise, "windows": window, "rise_years": by_year}
    log("표 끝")
    return t, r, books


# --------------------------------------------------------------------------- real charts, private

def choose(r: dict, x: float = .5, per: int = 10, seed: int = 20261230) -> pd.DataFrame:
    """60 buying days, no name twice: ten per shape, ten that never reached x, ten from all days."""
    rng, used, rows = np.random.default_rng(seed), set(), []
    s = shapes_of(r, x)
    full = r["room"] == SPAN
    pools = {k: v for k, v in s.items() if k != "도달"} | {f"+{100 * x:.0f}%에 도달하지 못함": full & ~s["도달"], "무작위": full}
    for kind, pool in pools.items():
        at = np.flatnonzero(pool)
        got = 0
        for i in rng.permutation(at)[:5000]:
            if r["col"][i] not in used:
                used.add(int(r["col"][i]))
                rows.append((kind, int(i)))
                got += 1
                if got == per:
                    break
    return pd.DataFrame(rows, columns=["kind", "i"])


def charts(m: Market, r: dict, pick: pd.DataFrame, names: dict, file: Path, back: int = 120) -> None:
    plt = bm.use_fonts()
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams["axes.unicode_minus"] = False
    with PdfPages(file) as pdf:
        for a in range(0, len(pick), 4):
            fig, axes = plt.subplots(4, 1, figsize=(11, 15.5))
            for ax in axes[len(pick) - a:]:
                ax.axis("off")
            for ax, (kind, i) in zip(axes, pick.iloc[a:a + 4].itertuples(index=False)):
                t, j = int(r["t"][i]), int(r["col"][i])
                day = np.arange(max(t - back, 0), min(t + SPAN, len(m.dates) - 1) + 1)
                entry = float(m.open[t + 1, j])
                pct = lambda v: 100 * (v[day, j] / entry - 1)
                ax.fill_between(day - t, pct(m.low), pct(m.high), color="#c9d8ea", linewidth=0, label="장중 저가–고가")
                ax.plot(day - t, pct(m.close), color="#1c5cab", linewidth=1.4, label="종가")
                ax.axvline(0.5, color=bm.INK, linewidth=1)
                ax.axhline(0, color="#999999", linewidth=.8)
                for level in (30, 50, 100):
                    ax.axhline(level, color="#d9d7cf", linewidth=.8, linestyle=(0, (4, 3)))
                top, bottom = int(r[f"close_max{SPAN}_day"][i]), int(r[f"close_min{SPAN}_day"][i])
                ax.plot([top], [100 * r[f"close_max{SPAN}"][i]], "^", color="#1a8a4a", markersize=8), ax.plot([bottom], [100 * r[f"close_min{SPAN}"][i]], "v", color="#d03b3b", markersize=8)
                k = int(r["close_up0.5"][i])
                fact = f"최고 종가 {100 * r[f'close_max{SPAN}'][i]:+.0f}% ({top}일째), 최저 종가 {100 * r[f'close_min{SPAN}'][i]:+.0f}% ({bottom}일째), 250일째까지의 마지막 종가 {100 * r[f'end{SPAN}'][i]:+.0f}%" + (f", +50% 첫 도달 {k}일째" if k else "")
                ax.set_title(f"{kind} | {names.get(m.symbols[j], '')} ({m.symbols[j]}) | 매수 {m.dates[t + 1].date()} 시가 | {fact}", fontsize=8.5, loc="left")
                ax.set_ylabel("매수가 대비 %"), ax.set_xlim(-back, SPAN)
            axes[0].legend(frameon=False, fontsize=8, loc="upper left")
            axes[min(3, len(pick) - a - 1)].set_xlabel("매수를 정한 날부터의 거래일 (세로선 오른쪽이 매수 뒤)")
            fig.suptitle("CRSP 실제 가격(배당·분할 수정). 세로선 오른쪽은 지나고 나서 본 경로입니다. 외부 공유 금지", fontsize=9, x=.01, ha="left")
            fig.tight_layout(rect=(0, 0, 1, .985))
            pdf.savefig(fig)
            plt.close(fig)


# --------------------------------------------------------------------------- run

def share_input(m: Market, folder: Path) -> None:
    """The repaired prices as every reader of this study used them (single names: private)."""
    folder.mkdir(parents=True, exist_ok=True)
    for k in ("open", "high", "low", "close", "volume", "eligible", "fifth", "rank"):
        pd.DataFrame(getattr(m, k), index=m.dates, columns=m.symbols).to_parquet(folder / f"{k}.parquet")


def read_input(folder: Path) -> Market:
    x = {k: pd.read_parquet(folder / f"{k}.parquet") for k in ("open", "high", "low", "close", "volume", "eligible", "fifth", "rank")}
    c = x["close"]
    return Market(c.index, np.array(c.columns.astype(str)), *(x[k].to_numpy() for k in ("open", "high", "low", "close", "volume", "eligible", "fifth")), np.empty(0), x["rank"].to_numpy())


def recheck(m: Market, r: dict, n: int = 300, seed: int = 7) -> int:
    """Buying days taken at random and followed one session at a time: how many differ from the stored row."""
    wrong = 0
    for i in np.random.default_rng(seed).integers(0, len(r["t"]), n):
        t, j = int(r["t"][i]), int(r["col"][i])
        entry, best, worst, day, first = float(m.open[t + 1, j]), -np.inf, np.inf, 0, {}
        above = 0
        for k in range(1, SPAN + 1):
            if t + k >= len(m.dates) or not np.isfinite(m.close[t + k, j]):
                continue
            v = float(m.close[t + k, j]) / entry - 1
            if v > best + 1e-7:
                best, day = v, k
            worst = min(worst, v)
            above += v >= .3 - EDGE
            if v >= .5 - EDGE:
                first.setdefault("c", k)
            if float(m.high[t + k, j]) / entry - 1 >= .5 - EDGE:
                first.setdefault("d", k)
        same = abs(best - r[f"close_max{SPAN}"][i]) < 1e-4 * (1 + abs(best)) and abs(worst - r[f"close_min{SPAN}"][i]) < 1e-4 and abs(above - int(r["above0.3"][i])) == 0 and first.get("c", 0) == r["close_up0.5"][i] and first.get("d", 0) == r["day_up0.5"][i]
        wrong += not same
    return wrong


def write_rows(r: dict, file: Path, chunk: int = 200_000) -> None:
    """In pieces: a second copy of all rows does not fit beside the first."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    part = lambda a: pa.table({k: pa.array(v[a:a + chunk]) for k, v in r.items()})
    with pq.ParquetWriter(file, part(0).schema) as w:
        for a in range(0, len(r["t"]), chunk):
            w.write_table(part(a))


def save(folder: Path, t: dict, prefix: str = "") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for k, x in t.items():
        x.to_csv(folder / f"{prefix}{k}.csv", index=False, float_format="%.6g")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="모든 매수일에서 본 수익 기회 (C-16 1단계)")
    ap.add_argument("what", choices=("dry", "check", "run", "reference"))
    for k in ("panel", "stored", "fix", "eligible", "share"):
        ap.add_argument(f"--{k}", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--code", default="")
    a = ap.parse_args(argv)
    t0 = time.time()
    say = lambda what: print(f"[{time.time() - t0:5.0f}초, {a8.peak_mb() or 0:,.0f} MB] {what}", flush=True)
    public, private = a.out / "public", a.out / "private"
    if a.what == "reference":                                      # made-up order only; the real tables are not touched
        ref, _, _ = tables(reorder(read_input(a.share), apart=True), say)
        save(public, ref, "ref2_")
        return
    if (public / "DONE").exists():
        raise SystemExit("C-16 1단계의 결과가 이미 있음: 다시 돌리지 않음")
    m = dry_market() if a.what == "dry" else crsp_market(a.panel, a.stored, a.fix, a.eligible)
    odd = (m.volume > 0) & np.isfinite(m.close)
    ch, cl = spikes(m.open, m.high, m.low, m.close, m.volume)
    facts = {"sessions": len(m.dates), "from": str(m.dates[0].date()), "to": str(m.dates[-1].date()), "names": len(m.symbols), "eligible_days": int(m.eligible.sum()), "spike_high_days": int((odd & (ch < m.high)).sum()), "spike_low_days": int((odd & (cl > m.low)).sum())}
    say(f"가격 준비: {facts}")
    if a.what == "check":                                          # nothing after a buying day is read
        return
    t, r, books = tables(m, say)
    bad = recheck(m, r)
    say(f"무작위 매수일 300건을 하루씩 다시 따라감: 다른 것 {bad}건")
    if bad:
        raise SystemExit("검산이 맞지 않음")
    save(public, t)
    private.mkdir(parents=True, exist_ok=True)
    write_rows(r, private / "days.parquet")
    pd.concat([d.assign(drop=k) for k, d in books.items()], ignore_index=True).to_parquet(private / "rises.parquet", index=False)
    names = {}
    if a.what == "run":
        names = pd.read_csv(a.panel / "info.csv", dtype={"symbol": str, "name": str}).set_index("symbol")["name"].fillna("").to_dict()
    pick = choose(r)
    (a.out / "charts_private").mkdir(exist_ok=True)
    charts(m, r, pick, names, a.out / "charts_private" / "opportunity_60.pdf")
    say("표, 행, 차트 저장")
    if a.share:
        share_input(m, a.share)
    del r, books
    ref, _, _ = tables(reorder(m), say)
    save(public, ref, "ref_")
    meta = {"task": "C-16 step 1", "code": a.code, "group": 0, **facts, "recheck": "300 days, 0 different", "charts": len(pick), "accounts_run": False, "seconds": round(time.time() - t0, 1), "peak_memory_mb": a8.peak_mb(), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (public / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (public / "DONE").write_text(meta["finished"] + "\n", encoding="utf-8")
    say(f"끝: {public}")


if __name__ == "__main__":
    main()
