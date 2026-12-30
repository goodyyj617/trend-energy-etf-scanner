"""상승이 만들어지는 경로 관찰 (C-04). Observation only: no strategy, no exit rule, no cost, no pass mark.

    python -m lab.path_study --panel DIR --eligible FILE --out DIR      # CRSP, the common sample (group 0)
    python -m lab.path_study --etf --out DIR                            # the ETF snapshot in the repository
    python -m lab.path_study --dry --out DIR                            # synthetic prices

Same extraction, states and matched random names as lab/bigmove_study.py (the common conditions of 2026-12-22).
What is new is the path itself, in two readings that must not be mixed:

A. Waves (outcome known). Each big rise is cut into up and down legs, its daily gains are ranked, its volume,
   volatility and overnight share are followed from start to peak. Because a wave starts at its low and ends at its
   high by construction, its pullbacks are also compared with the same daily returns in a random order, kept only
   when that order also starts at the low and ends at the high.
B. Recognised days (outcome unknown). Every name that has just risen 20% from its 60-session low, described only by
   what was visible that day, then followed whatever came next.

One clock for everything in B: entry = the first NORMAL open after the day (volume above zero, so neither a
no-trade midpoint nor the synthetic delisting bar), at most WAIT sessions later; windows = 5, 20 and 60 sessions
from the entry session, closes only. A series that ends inside a window keeps its last close, which holds the
delisting return, and is counted in `ended`.

Output: out/public = counts, shares, quantiles (no symbol). out/private = per-stock rows and charts made from CRSP:
they stay on the user's own drive.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import bigmove_study as bm
from .bigmove_study import HORIZON, PULLBACK, SEED, STATES, Prices

WINDOWS = (5, 20, 60)
WAIT = 5                         # sessions to wait for a normal open
SHUFFLES = 400
REACT = 10                       # sessions after the entry at which the first reaction is read
RESULTS = {"큰 상승": "성공", "평범": "평범", "출발점 복귀": "실패"}
KINDS = ("하루 급등형", "빠른 상승형", "느린 상승형")
MEASURES = [f"{m}{h}" for h in WINDOWS for m in ("ret", "up", "down", "against")]
PAIRED = ("ret5", "ret20", "ret60", "up60", "down60", "big", "fall")
NEW_FEATURES = {
    "초기": {"rise": "확인일까지 오른 폭", "speed": "저점 뒤 걸린 일수", "jump": "최대 하루 상승의 몫", "half_days": "절반을 만든 날의 수", "overnight": "밤사이 갭의 몫",
           "last_day": "확인일 하루 상승", "dip": "저점 뒤 가장 깊은 되돌림", "vol_ratio": "저점 뒤 변동성 / 이전 60일", "rel_volume": "저점 뒤 거래량 / 이전 50일",
           "volume_day": "확인일 거래량 / 이전 50일", "r20": "20일 수익률 r", "er20": "ER20", "te20": "TE20"},
    "조정": {"rise": "조정 전 오른 폭", "retrace": "오른 폭 중 되돌린 몫", "drop_days": "고점에서 −10%까지 일수", "drop_jump": "하락 중 최대 하루의 몫", "drop_night": "하락 중 밤사이 갭의 몫",
           "drop_volume": "하락 때 거래량 / 상승 때", "up_jump": "앞 상승의 최대 하루 몫", "up_volume": "앞 상승의 거래량 / 이전 50일"},
    "회복": {"rise": "조정 전 오른 폭", "depth": "조정의 깊이", "drop_days": "고점에서 바닥까지 일수", "back_days": "바닥에서 회복까지 일수", "back_speed": "회복 속도 / 하락 속도",
           "back_jump": "회복 중 최대 하루의 몫", "back_night": "회복 중 밤사이 갭의 몫", "back_volume": "회복 때 거래량 / 하락 때"}}


# --------------------------------------------------------------------------- one clock

def last_rows(p: Prices) -> np.ndarray:
    ok = np.isfinite(p.close)
    return np.where(ok.any(axis=0), len(p.dates) - 1 - ok[::-1].argmax(axis=0), -1)


def entries(p: Prices, t: np.ndarray, col: np.ndarray, wait: int = WAIT) -> np.ndarray:
    """First session after t with a normal open, -1 if none within `wait` sessions."""
    T = len(p.dates)
    idx = t[:, None] + 1 + np.arange(wait)
    k = np.minimum(idx, T - 1)
    o, v = p.open[k, col[:, None]], p.volume[k, col[:, None]]
    ok = (idx < T) & np.isfinite(o) & (o > 0) & (v > 0)
    return np.where(ok.any(axis=1), t + 1 + ok.argmax(axis=1), -1)


def follow(p: Prices, t: np.ndarray, col: np.ndarray, base: np.ndarray | None = None) -> pd.DataFrame:
    """Closes of 5, 20 and 60 sessions from the entry session against the entry open.

    ok = a normal open was found and 60 sessions of calendar follow it. ended{h} = the series stops inside the window
    (its last close, delisting return included, is then the end value); hole{h} = a close is missing before that."""
    T, last = len(p.dates), last_rows(p)
    out = []
    for a in range(0, len(t), 40_000):
        tt, cc = np.asarray(t[a:a + 40_000]), np.asarray(col[a:a + 40_000])
        e = entries(p, tt, cc)
        found, start = e >= 0, np.maximum(e, 0)
        idx = start[:, None] + np.arange(HORIZON)
        c = np.where(idx < T, p.close[np.minimum(idx, T - 1), cc[:, None]], np.nan).astype("float64")
        entry = np.where(found, p.open[start, cc], np.nan).astype("float64")
        r = c / entry[:, None] - 1.0
        good, rows = np.isfinite(r), np.arange(len(tt))
        d = pd.DataFrame({"entry": e, "delay": np.where(found, e - tt - 1, -1), "ok": found & (idx[:, -1] < T) & good.any(axis=1),
                          "gap": entry / p.close[tt, cc] - 1.0})
        for h in WINDOWS:
            g, x = good[:, :h], r[:, :h]
            some = g.any(axis=1)
            hi, lo = np.where(g, x, -np.inf), np.where(g, x, np.inf)
            end = h - 1 - g[:, ::-1].argmax(axis=1)
            best = hi.argmax(axis=1)
            before = np.where(np.arange(h)[None, :] <= best[:, None], lo, np.inf).min(axis=1)
            stop = np.minimum(last[cc], start + h - 1)
            for k, v in (("ret", x[rows, end]), ("up", hi[rows, best]), ("down", lo.min(axis=1)), ("against", np.minimum(before, 0.0))):
                d[f"{k}{h}"] = np.where(some, v, np.nan)
            d[f"ended{h}"] = last[cc] < start + h - 1
            d[f"hole{h}"] = g.sum(axis=1) < stop - start + 1
        first = lambda hit: np.where(hit.any(axis=1), hit.argmax(axis=1), HORIZON)
        with np.errstate(invalid="ignore"):
            up, dn = first(r >= bm.UP), first(r <= bm.DOWN)
            d["big"], d["fall"], d["up_first"], d["down_first"] = up < HORIZON, dn < HORIZON, up < dn, dn < up
            if base is not None:
                back = first(c <= base[a:a + 40_000][:, None])
                d["result"] = np.where(up < back, "큰 상승", np.where(back < HORIZON, "출발점 복귀", "평범"))
        out.append(d)
    return pd.concat(out, ignore_index=True)


# --------------------------------------------------------------------------- A. the path of a wave

def legs(path: np.ndarray, x: float = PULLBACK) -> list[tuple[int, int, int]]:
    """Alternating legs (first, last, +1 / -1) of a path that starts at its low and ends at its high. A down leg
    starts when a close is x below the running high, an up leg when a close is x above the low since, or above that high."""
    out, a, hi, lo, up = [], 0, 0, 0, True
    for i in range(1, len(path)):
        if up:
            if path[i] > path[hi]:
                hi = i
            elif path[i] <= (1 - x) * path[hi]:
                out.append((a, hi, 1))
                a, lo, up = hi, i, False
        else:
            if path[i] < path[lo]:
                lo = i
            elif path[i] >= (1 + x) * path[lo] or path[i] > path[hi]:
                out.append((a, lo, -1))
                a, hi, up = lo, i, True
    out.append((a, hi if up else lo, 1 if up else -1))
    return out


def orders(g: np.ndarray, rng, n: int = SHUFFLES) -> np.ndarray:
    """The same daily log returns in random orders that also start at the low and end at the high: cumulated paths."""
    s = np.cumsum(rng.permuted(np.tile(g, (n, 1)), axis=1), axis=1)
    return s[(s.min(axis=1) >= 0) & (s.max(axis=1) <= s[:, -1] + 1e-9)]


def shuffled(g: np.ndarray, rng, n: int = SHUFFLES) -> dict:
    s = orders(g, rng, n)
    kept = len(s) / n
    if len(s) < 10:
        return {"shuffle_kept": kept}
    s = np.c_[np.zeros(len(s)), s]
    dd = np.exp(s - np.maximum.accumulate(s, axis=1)) - 1.0
    deep = dd.min(axis=1)
    return {"shuffle_kept": kept, "shuffle_dd": deep.mean(), "shuffle_any": (deep <= -PULLBACK).mean(), "shuffle_under": (dd < -PULLBACK / 2).mean(),
            "shuffle_half": (s[:, s.shape[1] // 2] / s[:, -1]).mean()}


def half_days(g: np.ndarray, total: float) -> int:
    """How many of the largest daily gains add up to half of the total."""
    return int(np.searchsorted(np.cumsum(np.sort(g)[::-1]), total / 2 - 1e-12) + 1)


def parts(p: Prices, col: int, a: int, b: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Daily log returns, their overnight parts and volumes of sessions a+1..b (missing closes carried forward)."""
    path = pd.Series(p.close[a:b + 1, col].astype("float64")).ffill().to_numpy()
    o = p.open[a + 1:b + 1, col].astype("float64")
    with np.errstate(all="ignore"):
        g = np.diff(np.log(path))
        night = np.log(np.where(np.isfinite(o) & (o > 0), o, path[:-1]) / path[:-1])
    return g, night, p.volume[a + 1:b + 1, col].astype("float64")


def mean_of(v: np.ndarray) -> float:
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else np.nan


def usual_volume(p: Prices, col: int, day: int, n: int = 50) -> float:
    v = p.volume[max(0, day - n + 1):day + 1, col]
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) >= 20 and v.mean() > 0 else np.nan


def usual_move(p: Prices, col: int, day: int, n: int = 60) -> float:
    with np.errstate(all="ignore"):
        g = np.abs(np.diff(np.log(p.close[max(0, day - n):day + 1, col].astype("float64"))))
    g = g[np.isfinite(g)]
    return float(g.mean()) if len(g) >= 20 and g.mean() > 0 else np.nan


def anatomy(p: Prices, w: pd.DataFrame, rng, shuffle: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per wave, one row per leg)."""
    rows, leg_rows = [], []
    for i, (col, s, k) in enumerate(w[["col", "start", "peak"]].itertuples(index=False)):
        g, night, v = parts(p, col, s, k)
        path = np.exp(np.r_[0.0, np.cumsum(g)])
        total, vol0, move0 = float(np.log(path[-1])), usual_volume(p, col, s), usual_move(p, col, s)
        dd = path / np.maximum.accumulate(path) - 1.0
        order = np.argsort(g)[::-1]
        rec = {"days": k - s, "top1": g.max() / total, "half_days": half_days(g, total), "half_share": half_days(g, total) / len(g),
               "night": night.sum() / total, "night_top": night[order[0]] / g[order[0]], "up_days": (g > 0).mean(), "max_dd": dd.min(), "any_dd": dd.min() <= -PULLBACK,
               "under": (dd < -PULLBACK / 2).mean(), "first_half": np.log(path[len(path) // 2]) / total, "top_day_at": (order[0] + 1) / len(g),
               "volume": mean_of(v) / vol0, "move": np.abs(g).mean() / move0}
        if shuffle and k - s >= 10:
            rec |= shuffled(g, rng)
        some = legs(path)
        rec["up_legs"] = sum(1 for x in some if x[2] > 0)
        prev = None
        for n, (a, b, side) in enumerate(some):
            size, sessions = path[b] / path[a] - 1.0, b - a
            row = {"wave": i, "order": n // 2 + 1, "side": "상승" if side > 0 else "조정", "last": n == len(some) - 1, "size": size, "sessions": sessions,
                   "speed": abs(np.log(path[b] / path[a])) / sessions, "volume": mean_of(v[a:b]) / vol0, "move": np.abs(g[a:b]).mean() / move0,
                   "night": night[a:b].sum() / np.log(path[b] / path[a]), "top1": (g[a:b].max() if side > 0 else g[a:b].min()) / np.log(path[b] / path[a])}
            if side < 0:
                over = np.flatnonzero(path[b:] > path[a])
                row |= {"retrace": np.log(path[a] / path[b]) / np.log(path[a] / path[some[n - 1][0]]), "back_days": int(over[0])}
            elif prev is not None:
                row |= {"speed_ratio": row["speed"] / prev["speed"], "volume_ratio": row["volume"] / prev["volume"], "size_ratio": np.log1p(size) / np.log1p(prev["size"])}
            if side > 0:
                prev = row
            leg_rows.append(row)
        rows.append(rec)
    return pd.concat([w.reset_index(drop=True), pd.DataFrame(rows)], axis=1), pd.DataFrame(leg_rows)


def progress(p: Prices, w: pd.DataFrame, h: int, rng, steps: int = 10) -> pd.DataFrame:
    """Volume, daily move and overnight share along a wave: ten equal parts of its sessions, the 20 sessions before
    and the 20 after the peak. share_order = the share the same daily returns have there in a random order. Ratios are against the 50 (volume) and 60 (move) sessions before the start."""
    rows = []
    w = w[(w["days"] >= steps) & (w["start"] >= 60)]
    bins: dict[str, list] = {}
    for col, s, k in w[["col", "start", "peak"]].itertuples(index=False):
        vol0, move0 = usual_volume(p, col, s - 20), usual_move(p, col, s - 20)
        b = min(k + 20, len(p.dates) - 1)
        g, night, v = parts(p, col, s - 20, b)
        with np.errstate(all="ignore"):
            total = g[20:20 + k - s].sum()
        cut = np.linspace(0, k - s, steps + 1).round().astype(int) + 20
        spans = [("이전 20일", 0, 20)] + [(f"{100 * i // steps}–{100 * (i + 1) // steps}%", cut[i], cut[i + 1]) for i in range(steps)] + [("고점 뒤 20일", 20 + k - s, len(g))]
        s = orders(np.nan_to_num(g[20:20 + k - s]), rng)
        s = np.c_[np.zeros(len(s)), s].mean(axis=0) / total if len(s) >= 10 else None
        for name, a, c in spans:
            if c > a:
                x = g[a:c]
                inside = s is not None and "%" in name
                bins.setdefault(name, []).append((s[c - 20] - s[a - 20] if inside else np.nan, mean_of(v[a:c]) / vol0, np.nanmean(np.abs(x)) / move0, np.nansum(x) / total, np.nansum(night[a:c]) / total))
    for i, (name, v) in enumerate(bins.items()):
        d = pd.DataFrame(v, columns=["share_order", "volume", "move", "share", "night"]).replace([np.inf, -np.inf], np.nan)
        rows.append({"h": h, "step": name, "n": len(d), "volume_median": d["volume"].median(), "volume_q25": d["volume"].quantile(0.25), "volume_q75": d["volume"].quantile(0.75),
                     "move_median": d["move"].median(), "move_q25": d["move"].quantile(0.25), "move_q75": d["move"].quantile(0.75), "share_mean": d["share"].mean(), "share_paired": d.loc[d["share_order"].notna(), "share"].mean(), "share_order": d["share_order"].mean(),
                     "night_mean": d["night"].mean()})
    if not rows:
        return pd.DataFrame()
    order = {"이전 20일": -1, "고점 뒤 20일": 99}
    return pd.DataFrame(rows).sort_values("step", key=lambda s: s.map(lambda x: order.get(x, int(x.split("–")[0]) if "–" in x else 0)), ignore_index=True)


# --------------------------------------------------------------------------- B. what was visible on the day

def describe(p: Prices, ev: pd.DataFrame) -> pd.DataFrame:
    """Path of each event up to its own close; nothing later is read. `base` and `high` come from the event itself."""
    rows = []
    for st, col, t, base, high, low, top in ev[["state", "col", "t", "base", "high", "low_day", "top_day"]].itertuples(index=False):
        if st == "초기":
            g, night, v = parts(p, col, low, t)
            path = np.exp(np.r_[0.0, np.cumsum(g)])
            total, vol0, move0 = float(np.log(path[-1])), usual_volume(p, col, low), usual_move(p, col, low)
            rows.append({"rise": path[-1] - 1, "speed": t - low, "jump": g.max() / total, "half_days": half_days(g, total), "overnight": night.sum() / total,
                         "last_day": np.exp(g[-1]) - 1, "dip": (path / np.maximum.accumulate(path) - 1).min(), "vol_ratio": np.abs(g).mean() / move0,
                         "rel_volume": mean_of(v) / vol0, "volume_day": v[-1] / vol0})
            continue
        g1, _, v1 = parts(p, col, low, top)
        g2, n2, v2 = parts(p, col, top, t)
        rec = {"rise": high / base - 1}
        if st == "조정":
            drop = g2.sum()
            rec |= {"retrace": -drop / np.log(high / base), "drop_days": t - top, "drop_jump": g2.min() / drop, "drop_night": n2.sum() / drop,
                    "drop_volume": mean_of(v2) / (mean_of(v1) or np.nan), "up_jump": g1.max() / np.log(high / base), "up_volume": mean_of(v1) / usual_volume(p, col, low),
                    "even": max(float(p.close[t, col]) - base, 0.0) / (high - base)}
        else:
            s = np.cumsum(g2)
            m = int(np.nanargmin(s))
            back = s[-1] - s[m]
            rec |= {"depth": np.exp(s[m]) - 1, "drop_days": m + 1, "back_days": len(s) - 1 - m, "back_speed": (back / (len(s) - 1 - m)) / (-s[m] / (m + 1)),
                    "back_jump": g2[m + 1:].max() / back, "back_night": n2[m + 1:].sum() / back, "back_volume": mean_of(v2[m + 1:]) / (mean_of(v2[:m + 1]) or np.nan)}
        rows.append(rec)
    return pd.DataFrame(rows).replace([np.inf, -np.inf], np.nan)


def kind_of(e: pd.DataFrame) -> np.ndarray:
    return np.where(e["jump"] >= 0.5, KINDS[0], np.where(e["speed"] <= 10, KINDS[1], KINDS[2]))


def after_pullback(p: Prices, e: pd.DataFrame) -> pd.DataFrame:
    """조정 events: within 60 sessions, does a close pass the old high, or fall to the starting low, first?"""
    rows = []
    for col, t, base, high in e[["col", "t", "base", "high"]].itertuples(index=False):
        c = p.close[t + 1:t + 1 + HORIZON, col].astype("float64")
        up, dn = np.flatnonzero(c > high), np.flatnonzero(c <= base)
        u, d = up[0] if len(up) else HORIZON, dn[0] if len(dn) else HORIZON
        rows.append({"recovered": u < d, "returned": d < u, "recover_days": u + 1 if u < d else np.nan,
                     "extra_depth": (np.nanmin(np.r_[p.close[t, col], c[:u + 1]]) / high - 1) if u < d else np.nan})
    return pd.DataFrame(rows, index=e.index)


def in_wave(ev: pd.DataFrame, w: pd.DataFrame) -> np.ndarray:
    """The event day lies between the start and the peak of a big-rise wave of the same name (known only later)."""
    spans = {c: g[["start", "peak"]].to_numpy() for c, g in w.groupby("col")}
    return np.array([bool(len(s := spans.get(c, np.empty((0, 2)))) and ((s[:, 0] < t) & (t < s[:, 1])).any()) for c, t in zip(ev["col"], ev["t"])])


# --------------------------------------------------------------------------- comparison with the matched random names

def compare(m: pd.DataFrame, quarter: np.ndarray, measures=PAIRED, boot: int = 1000) -> dict:
    """Means of the events and of their matched names (columns with _b) over the pairs in which both exist, their
    difference and its 95% interval from resampling whole calendar quarters."""
    rng = np.random.default_rng(SEED)
    out = {"n": len(m)}
    for c in measures:
        x, y = m[c].astype(float).to_numpy(), m[f"{c}_b"].astype(float).to_numpy()
        ok = np.isfinite(x) & np.isfinite(y)
        g = pd.DataFrame({"d": (x - y)[ok], "q": quarter[ok]}).groupby("q")["d"].agg(["sum", "count"]).to_numpy()
        out |= {f"{c}_pairs": int(ok.sum()), c: x[ok].mean() if ok.any() else np.nan, f"{c}_random": y[ok].mean() if ok.any() else np.nan}
        if len(g) > 7:
            s = g[rng.integers(0, len(g), (boot, len(g)))].sum(axis=1)
            lo, hi = np.quantile(s[:, 0] / s[:, 1], [0.025, 0.975])
            out |= {f"{c}_diff": g[:, 0].sum() / g[:, 1].sum(), f"{c}_low": lo, f"{c}_high": hi}
    return out


def pairs(p: Prices, ev: pd.DataFrame, fifth: np.ndarray) -> pd.DataFrame:
    """Matched random name per event (same day, same volatility fifth), followed on the same clock: columns with _b."""
    b = bm.matched_random(p, ev, fifth)
    f = follow(p, b["t"].to_numpy(), b["col"].to_numpy())
    b = pd.concat([b[["root", "state", "col"]], f], axis=1)
    return b[b["ok"]].drop(columns="ok").rename(columns=lambda c: c if c in ("root", "state") else f"{c}_b")


def quarters(p: Prices, t) -> np.ndarray:
    d = p.dates[np.asarray(t)]
    return np.asarray(d.year * 4 + d.quarter)


def thirds(x: pd.Series) -> pd.Series:
    r = x.rank(method="first", pct=True)
    return pd.Series(np.where(x.isna(), None, np.where(r <= 1 / 3, "낮음", np.where(r <= 2 / 3, "가운데", "높음"))), index=x.index)


def spread(d: pd.DataFrame, cols, **key) -> list[dict]:
    return bm.quantiles(d, [c for c in cols if c in d], **key)


# --------------------------------------------------------------------------- charts of single cases

def draw_paths(p: Prices, picked: pd.DataFrame, file: Path, note) -> None:
    """Rows of two: price (log) with the visible part in black, volume against its usual level below."""
    plt = bm.use_fonts()
    from matplotlib.ticker import MaxNLocator, NullLocator
    n = (len(picked) + 1) // 2
    fig, axes = plt.subplots(2 * n, 2, figsize=(12.5, 3.7 * n), squeeze=False, gridspec_kw={"height_ratios": [3, 1] * n})
    for i, (_, r) in enumerate(picked.iterrows()):
        ax, av = axes[2 * (i // 2), i % 2], axes[2 * (i // 2) + 1, i % 2]
        t, col = int(r["t"]), int(r["col"])
        a, b = max(t - 90, 0), min(t + HORIZON, len(p.dates) - 1)
        x, y = np.arange(a, b + 1) - t, 100 * p.close[a:b + 1, col] / p.close[t, col]
        color = {"성공": bm.BLUE, "실패": bm.ORANGE}.get(r["outcome"], "#777777")
        ax.plot(x[x <= 0], y[x <= 0], color=bm.INK, linewidth=1.4)
        ax.plot(x[x >= 0], y[x >= 0], color=color, linewidth=1.8)
        ax.axvline(0, color=bm.GREY, linewidth=1)
        low = int(r["low_day"])
        if low >= a:
            ax.plot(low - t, 100 * p.close[low, col] / p.close[t, col], "o", color=bm.INK, markersize=4)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(MaxNLocator(5, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
        ax.yaxis.set_minor_locator(NullLocator())
        name = str(p.names.get(p.symbols[col], "") or "")[:30]
        ax.set_title(f"{r['kind']} → {r['outcome']} · {p.symbols[col]} {name} · {p.dates[t].date()}", loc="left", pad=16)
        ax.text(0, 1.02, note(r), transform=ax.transAxes, va="bottom", fontsize=8, color="#666666")
        v = p.volume[a:b + 1, col] / usual_volume(p, col, low)
        av.bar(x, v, width=1.0, color=np.where(x <= 0, "#555555", color))
        av.axhline(1, color=bm.GREY, linewidth=0.8)
        av.set_ylabel("거래량 배수", fontsize=8)
        av.set_xlabel("확인일로부터의 거래일 (확인일 종가 = 100, 점 = 저점)")
    for j in range(len(picked), 2 * n):
        axes[2 * (j // 2), j % 2].set_visible(False)
        axes[2 * (j // 2) + 1, j % 2].set_visible(False)
    fig.tight_layout()
    fig.savefig(file, dpi=110)
    plt.close(fig)


def draw_waves(p: Prices, w: pd.DataFrame, file: Path, rng, n: int = 6) -> None:
    """Waves of nearly the same rise (middle fifth), from the most concentrated to the most spread out: legs in colour."""
    plt = bm.use_fonts()
    q = w["rise"].quantile([0.4, 0.6])
    d = w[w["rise"].between(*q)]
    d = d.loc[rng.permutation(d.index.to_numpy())]
    d = d[~pd.Series(quarters(p, d["start"]), index=d.index).duplicated()].sort_values("top1", ascending=False)
    d = d.iloc[np.unique(np.linspace(0, len(d) - 1, min(n, len(d))).round().astype(int))]
    fig, axes = plt.subplots((len(d) + 1) // 2, 2, figsize=(12.5, 3.2 * ((len(d) + 1) // 2)), squeeze=False)
    for ax, (_, r) in zip(axes.ravel(), d.iterrows()):
        col, s, k = int(r["col"]), int(r["start"]), int(r["peak"])
        a, b = max(s - 30, 0), min(k + 30, len(p.dates) - 1)
        y = 100 * pd.Series(p.close[a:b + 1, col].astype("float64")).ffill().to_numpy() / p.close[s, col]
        x = np.arange(a, b + 1) - s
        ax.plot(x, y, color=bm.GREY, linewidth=1.2)
        path = y[s - a:k - a + 1]
        for i, j, side in legs(path):
            ax.plot(np.arange(i, j + 1), path[i:j + 1], color=bm.BLUE if side > 0 else bm.ORANGE, linewidth=2)
        ax.set_title(f"{p.symbols[col]} {str(p.names.get(p.symbols[col], '') or '')[:30]} · {p.dates[s].date()} – {p.dates[k].date()} · {100 * r['rise']:+.0f}%", loc="left", pad=16)
        ax.text(0, 1.02, f"{int(r['days'])}거래일, 최대 하루 몫 {100 * r['top1']:.0f}%, 절반을 만든 날 {int(r['half_days'])}일, 밤사이 몫 {100 * r['night']:.0f}%, 가장 깊은 조정 {100 * r['max_dd']:.0f}%",
                transform=ax.transAxes, va="bottom", fontsize=8, color="#666666")
        ax.set_xlabel("저점으로부터의 거래일 (저점 종가 = 100, 파랑 = 상승 구간, 주황 = 10% 이상 조정)")
    for ax in axes.ravel()[len(d):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(file, dpi=110)
    plt.close(fig)


def pick_cases(p: Prices, e: pd.DataFrame, each: int, rng) -> dict[str, pd.DataFrame]:
    """Random 초기 events per kind: `each` successes, and for each the failure of the same kind nearest in date. One
    success per calendar quarter."""
    d = e[(e["state"] == "초기") & (e["t"] >= 90)]
    out = {}
    for kind in KINDS:
        g = d[d["kind"] == kind]
        win = g[g["outcome"] == "성공"]
        win = win.loc[rng.permutation(win.index.to_numpy())]
        win = win[~pd.Series(quarters(p, win["t"]), index=win.index).duplicated()].head(each)
        rows, lost = [], g[g["outcome"] == "실패"]
        for i in win.index:
            pool = lost[(lost["col"] != g.loc[i, "col"]) & ~lost.index.isin([r.name for r in rows])]
            if len(pool):
                rows += [g.loc[i], g.loc[(pool["t"] - g.loc[i, "t"]).abs().idxmin()]]
        if rows:
            out[kind] = pd.DataFrame(rows)
    return out


# --------------------------------------------------------------------------- figures from the public tables only

def write_figures(public: Path, folder: Path | None = None) -> None:
    plt = bm.use_fonts()
    folder = folder or public / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    read = lambda n: pd.read_csv(public / f"{n}.csv")

    c = read("concentration")
    names = ("1일", "2일", "3일", "4–5일", "6–10일", "11일 이상")
    fig, ax = plt.subplots(figsize=(9, 2.6))
    shade = ("#08306b", "#1c5fa8", "#4a90d0", "#86b9e3", "#bcd7ef", "#e2edf7")
    for y, h in enumerate(sorted(c["h"].unique())):
        left = 0.0
        for name, color in zip(names, shade):
            v = 100 * c.loc[(c["h"] == h) & (c["half_days"] == name), "share"].sum()
            ax.barh(y, v, left=left, color=color, height=0.65, edgecolor="white", label=name if y == 0 else None)
            if v >= 5:
                ax.text(left + v / 2, y, f"{v:.0f}", ha="center", va="center", fontsize=8.5, color="white" if color in shade[:3] else bm.INK)
            left += v
    ax.set_yticks(range(c["h"].nunique()), [f"{h}거래일 큰 상승" for h in sorted(c["h"].unique())])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("파동의 비율 (%)")
    ax.set_title("상승폭의 절반을 만든 날은 며칠이었나", loc="left")
    ax.legend(frameon=False, ncol=6, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.24))
    fig.savefig(folder / "concentration.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    g = read("progress")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    for h, color in ((20, bm.ORANGE), (60, bm.BLUE)):
        d = g[g["h"] == h].reset_index(drop=True)
        if d.empty:
            continue
        x = np.arange(len(d))
        for ax, col in ((axes[0], "volume"), (axes[1], "move")):
            ax.plot(x, d[f"{col}_median"], "o-", color=color, markersize=4, label=f"{h}거래일 큰 상승 ({int(d['n'].max()):,}개)")
            ax.fill_between(x, d[f"{col}_q25"], d[f"{col}_q75"], color=color, alpha=0.12, linewidth=0)
        axes[2].plot(x[1:-1], 100 * d["share_paired"][1:-1], "o-", color=color, markersize=4)
        axes[2].plot(x[1:-1], 100 * d["share_order"][1:-1], "--", color=color, linewidth=1.2, alpha=0.7)
    for ax, title in zip(axes, ("거래량 (저점 20일 전까지의 평소 = 1)", "하루 움직임의 크기 (평소 = 1)", "전체 상승 중 그 구간의 몫 (%, 점선 = 순서를 섞었을 때)")):
        ax.set_title(title, loc="left")
        ax.set_xticks(range(len(d)), ["이전\n20일", *[f"{10 * (i + 1)}%" for i in range(len(d) - 2)], "고점 뒤\n20일"], fontsize=7.5)
        ax.set_xlabel("저점 → 고점 진행")
    axes[0].axhline(1, color=bm.GREY, linewidth=1)
    axes[1].axhline(1, color=bm.GREY, linewidth=1)
    axes[2].axhline(10, color=bm.GREY, linewidth=1)
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "progress.png", dpi=130)
    plt.close(fig)

    w = read("waves")
    w = w[(w["lens"] == "both") & (w["group"] == "전체")].set_index(["h", "measure"])["mean"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.1))
    for ax, (real, mixed, title) in zip(axes, (("any_dd", "shuffle_any", "중간에 10% 넘는 조정이 있던 파동 (%)"), ("max_dd", "shuffle_dd", "파동 안 최대 낙폭의 평균 (%)"),
                                               ("under", "shuffle_under", "직전 고점보다 5% 넘게 낮던 날 (%)"))):
        for i, h in enumerate((20, 60)):
            for dx, key, color, name in ((-0.18, real, bm.BLUE, "실제 순서"), (0.18, mixed, bm.GREY, "같은 날들의 순서를 섞음")):
                v = abs(100 * w.get((h, key), np.nan))
                ax.bar(i + dx, v, width=0.34, color=color, label=name if i == 0 else None)
                if np.isfinite(v):
                    ax.annotate(f"{v:.1f}", (i + dx, v), xytext=(0, 2), textcoords="offset points", ha="center", fontsize=8.5)
        ax.set_xticks([0, 1], ["20거래일 큰 상승", "60거래일 큰 상승"])
        ax.set_title(title, loc="left", fontsize=9.5)
        ax.margins(y=0.15)
        ax.grid(axis="x", visible=False)
    axes[0].legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(folder / "order.png", dpi=130)
    plt.close(fig)

    r = read("clock")
    r = r[(r["state"] == "초기") & r["measure"].str.match(r"(up|down|ret)\d")]
    groups = [("성공 (나중에 +30%)", "성공", bm.BLUE), ("평범", "평범", "#888888"), ("실패 (저점 복귀)", "실패", bm.ORANGE), ("60일 큰 상승 도중", "60일 파동 안", "#0b3d78"),
              ("초기 상태 전체", "전체", bm.INK), ("같은 날 · 같은 변동성 무작위", "무작위", bm.GREY)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for ax, h in zip(axes, WINDOWS):
        for y, (_, key, color) in enumerate(groups):
            for m, dy in (("up", -0.18), ("down", 0.18)):
                d = r[(r["group"] == key) & (r["measure"] == f"{m}{h}")]
                if len(d):
                    q = 100 * d.iloc[0][["q10", "median", "q90"]].astype(float)
                    ax.hlines(y + dy, q["q10"], q["q90"], color=color, linewidth=2, alpha=0.5)
                    ax.plot(q["median"], y + dy, "^" if m == "up" else "v", color=color, markersize=7)
                    ax.annotate(f"{q['median']:+.0f}", (q["median"], y + dy), xytext=(0, 6 if m == "up" else -13), textcoords="offset points", ha="center", fontsize=7.5)
        ax.axvline(0, color=bm.GREY, linewidth=1)
        ax.set_title(f"다음 정상 시가부터 {h}거래일", loc="left")
        ax.set_xlabel("최고 종가(▲) · 최저 종가(▼), % (선 = 10–90%)")
    axes[0].set_yticks(range(len(groups)), [x[0] for x in groups])
    axes[0].set_ylim(len(groups) - 0.3, -0.7)
    fig.tight_layout()
    fig.savefig(folder / "clock.png", dpi=130)
    plt.close(fig)

    s = read("versus_random")
    show = [("kind", "+20% 확인, 상승의 모양"), ("night_kind", "+20% 확인, 밤사이 갭의 몫"), ("rel_volume", "+20% 확인, 저점 뒤 거래량"), ("react", "확인 뒤 첫 10거래일"),
            ("up_jump", "-10% 조정, 앞 상승의 최대 하루 몫")]
    s = s[s["state"].isin(["초기", "조정", "첫 반응"]) & s["split"].isin([k for k, _ in show])]
    fig, axes = plt.subplots(1, 3, figsize=(13, 5.8), sharey=True)
    ticks, y = [], 0
    for key, title in show:
        for _, d in s[s["split"] == key].iterrows():
            for ax, m in zip(axes, ("ret20", "ret60", "down60")):
                if np.isfinite(d.get(f"{m}_diff", np.nan)):
                    out = d[f"{m}_low"] > 0 or d[f"{m}_high"] < 0
                    ax.hlines(y, 100 * d[f"{m}_low"], 100 * d[f"{m}_high"], color=bm.BLUE if out else bm.GREY, linewidth=2)
                    ax.plot(100 * d[f"{m}_diff"], y, "o", color=bm.BLUE if out else "#888888", markersize=6)
            ticks.append((y, f"{title}: {d['value']} ({int(d['n']):,})".replace("−", "-")))
            y += 1
        y += 0.6
    for ax, title in zip(axes, ("20거래일 뒤 수익률", "60거래일 뒤 수익률", "60거래일 안 최저 종가")):
        ax.axvline(0, color=bm.INK, linewidth=0.8)
        ax.set_title(title, loc="left")
        ax.set_xlabel("같은 날 · 같은 변동성 무작위와의 차이 (%p, 선 = 95% 구간)")
    axes[0].set_yticks([t for t, _ in ticks], [n for _, n in ticks])
    axes[0].invert_yaxis()
    fig.tight_layout()
    fig.savefig(folder / "versus_random.png", dpi=130)
    plt.close(fig)

    a = read("profile")
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    steps = list(dict.fromkeys(a["step"]))
    for name, color in (("성공", bm.BLUE), ("평범", "#999999"), ("실패", bm.ORANGE)):
        d = a[a["outcome"] == name].set_index("step").reindex(steps)
        for ax, col in zip(axes, ("price_median", "volume_median", "move_median")):
            ax.plot(range(len(steps)), d[col], "o-", color=color, markersize=4, label=f"{name} ({int(d['n'].max()):,}건)")
    for ax, title in zip(axes, ("구간 끝의 가격 (확인일 종가 = 100)", "거래량 (저점 이전 50일 평균 = 1)", "하루 움직임의 크기 (저점 이전 60일 = 1)")):
        ax.set_title(title, loc="left")
        ax.set_xticks(range(len(steps)), [x.replace("−20–−11", "11–20일\n전").replace("−10–−1", "1–10일\n전") for x in steps], fontsize=7.5)
        ax.axvline(steps.index("확인일"), color=bm.GREY, linewidth=1)
        ax.set_xlabel("확인일로부터의 거래일")
    axes[0].legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(folder / "profile.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- run

STEPS = [("−20–−11", -20, -11), ("−10–−1", -10, -1), ("확인일", 0, 0), ("1–5", 1, 5), ("6–10", 6, 10), ("11–20", 11, 20), ("21–40", 21, 40), ("41–60", 41, 60)]


def profile(p: Prices, e: pd.DataFrame) -> pd.DataFrame:
    """초기 events by later outcome: price, volume and daily move before and after the day (outcome known, so the split
    after the day is partly by construction)."""
    T, rows, acc = len(p.dates), [], {}
    for t, col, low, name in e.loc[e["state"] == "초기", ["t", "col", "low_day", "outcome"]].itertuples(index=False):
        if t < 21:
            continue
        g, _, v = parts(p, col, t - 21, min(t + HORIZON, T - 1))
        vol0, move0 = usual_volume(p, col, low), usual_move(p, col, low)
        for step, a, b in STEPS:
            x, y = np.abs(g[a + 20:b + 21]), v[a + 20:b + 21]
            end = min(t + b, T - 1)
            if len(x) and np.isfinite(p.close[t + a:end + 1, col]).any():
                price = pd.Series(p.close[t + a:end + 1, col]).ffill().iloc[-1]
                acc.setdefault((name, step), []).append((100 * price / p.close[t, col], np.nanmean(y) / vol0 if np.isfinite(y).any() else np.nan, x.mean() / move0))
    for (name, step), v in acc.items():
        d = pd.DataFrame(v, columns=["price", "volume", "move"]).replace([np.inf, -np.inf], np.nan)
        rows.append({"outcome": name, "step": step, "n": len(d), **{f"{c}_{q}": d[c].quantile(k) for c in d for q, k in (("q25", 0.25), ("median", 0.5), ("q75", 0.75))}})
    order = {s[0]: i for i, s in enumerate(STEPS)}
    return pd.DataFrame(rows).sort_values(["outcome", "step"], key=lambda s: s.map(order) if s.name == "step" else s, ignore_index=True)


def run(p: Prices, out: Path, label: dict, log=print, cases: int = 3) -> None:
    public, private = out / "public", out / "private"
    public.mkdir(parents=True, exist_ok=True)
    (private / "cases").mkdir(parents=True, exist_ok=True)
    save = lambda d, n: pd.DataFrame(d).to_csv(public / f"{n}.csv", index=False, encoding="utf-8")
    rng, t0, check = np.random.default_rng(SEED), time.time(), []
    vol, fifth = bm.volatility(p)

    # A. waves
    wave_rows, conc, leg_tables, prog, found = [], [], [], [], {}
    for lens in ("both", "vol"):
        for h in p.floors:
            w = bm.waves(p, vol, h, lens)
            if w.empty:
                continue
            w, leg = anatomy(p, w, rng, shuffle=lens == "both")
            if lens == "both":
                found[h] = w
                old = bm.formation(p, w[["col", "start", "peak", "rise", "windows", "ends_soon"]], fifth)
                day = w["start"] + old["seen20"]
                e = entries(p, day.fillna(0).astype(int).to_numpy(), w["col"].to_numpy())
                nxt = np.minimum(day.fillna(0).astype(int) + 1, len(p.dates) - 1)
                check += [{"item": f"{h}일 파동: +20% 확인일이 곧 고점 (남은 상승 0이 맞음)", "n": int((day == w["peak"]).sum()), "of": int(old["seen20"].notna().sum())},
                          {"item": f"{h}일 파동: 확인 다음 날 시가 자체가 없음 (0으로 적었던 것)", "n": int(((day < w["peak"]) & ~np.isfinite(p.open[nxt, w["col"]])).sum()), "of": int(old["seen20"].notna().sum())},
                          {"item": f"{h}일 파동: 확인 다음 날이 정상 거래일이 아님", "n": int(((day < w["peak"]) & (e != day + 1)).sum()), "of": int(old["seen20"].notna().sum())}]
                b = pd.cut(w["half_days"], [0, 1, 2, 3, 5, 10, 999], labels=["1일", "2일", "3일", "4–5일", "6–10일", "11일 이상"])
                conc += [{"h": h, "half_days": k, "n": int(v), "share": v / len(w)} for k, v in b.value_counts().sort_index().items()]
                prog.append(progress(p, w, h, rng))
                w.assign(symbol=p.symbols[w["col"]], date=p.dates[w["start"]]).to_parquet(private / f"waves_{h}.parquet")
            cols = [c for c in ("days", "rise", "top1", "half_days", "half_share", "night", "night_top", "up_days", "max_dd", "any_dd", "under", "first_half", "top_day_at", "volume",
                                "move", "up_legs", "shuffle_kept", "shuffle_dd", "shuffle_any", "shuffle_under", "shuffle_half") if c in w]
            q = fifth[w["start"], w["col"]]
            groups = [("전체", w)]
            if lens == "both":
                groups += [("하루에 절반 이상", w[w["top1"] >= 0.5]), ("여러 날에 걸침", w[w["top1"] < 0.5]), ("밤사이 절반 이상", w[w["night"] >= 0.5]), ("장중 위주", w[w["night"] < 0.5]),
                           ("변동성 하위 2/5", w[(q > 0) & (q <= 2)]), ("변동성 상위 1/5", w[q == 5])]
                if p.cap_rank is not None:
                    r = p.cap_rank[w["start"], w["col"]]
                    groups += [("시총 1–500위", w[r <= 500]), ("시총 501–1500위", w[(r > 500) & (r <= 1500)]), ("시총 1501위 이하", w[r > 1500])]
                spy = pd.Series(p.spy)
                above = (spy > spy.rolling(200, min_periods=200).mean()).to_numpy()[w["start"]]
                groups += [("시작일 SPY 200일선 위", w[above]), ("시작일 SPY 200일선 아래", w[~above])]
            for name, g in groups:
                wave_rows += spread(g, cols, lens=lens, h=h, group=name)
            if h >= 20 and len(leg):
                leg["place"] = np.where(leg["side"] == "조정", np.where(leg["order"] == 1, "첫 조정", "이후 조정"),
                                        np.where(leg["order"] == 1, np.where(leg["last"], "조정 없는 상승", "첫 상승"), np.where(leg["last"], "마지막 상승", "중간 상승")))
                for name, g in leg.groupby("place"):
                    leg_tables += spread(g, ["size", "sessions", "speed", "volume", "move", "night", "top1", "retrace", "back_days", "speed_ratio", "volume_ratio", "size_ratio"], lens=lens, h=h, place=name)
                    for c in ("speed_ratio", "volume_ratio", "size_ratio"):
                        if g[c].notna().any() if c in g else False:
                            leg_tables.append({"lens": lens, "h": h, "place": name, "measure": f"{c}_above_1", "n": int(g[c].notna().sum()), "mean": (g[c].dropna() > 1).mean()})
            log(f"{lens} {h}일 파동 {len(w):,}개 {time.time() - t0:.0f}s")
    save(wave_rows, "waves")
    save(conc, "concentration")
    save(leg_tables, "legs")
    save(pd.concat(prog), "progress")

    # B. recognised days
    ev = bm.states(p)
    f = follow(p, ev["t"].to_numpy(), ev["col"].to_numpy(), ev["base"].to_numpy())
    e = pd.concat([ev, f, describe(p, ev)], axis=1)
    old = bm.features(p, ev, vol)
    e[["vol60", "r20", "er20", "te20", "spy_above"]] = old[["vol60", "r20", "er20", "te20", "spy_above"]]
    e["fifth"] = fifth[e["t"], e["col"]]
    e["cap_rank"] = p.cap_rank[e["t"], e["col"]] if p.cap_rank is not None else np.nan
    first = bm.forward(p, ev["t"].to_numpy(), ev["col"].to_numpy(), ev["base"].to_numpy())
    pull = e["state"] == "조정"
    e = e.join(after_pullback(p, e[pull]))
    for h in found:
        e[f"wave{h}"] = in_wave(ev, found[h])
    for st in STATES:
        g, o = e[e["state"] == st], first[(ev["state"] == st).to_numpy()]
        count = lambda x: int(np.asarray(x).sum())
        check += [{"item": f"{st}: 사건", "n": len(g), "of": len(g)}, {"item": f"{st}: 다음 날이 정상 거래일이 아니어서 시가를 기다림", "n": count(g["delay"] > 0), "of": len(g)},
                  {"item": f"{st}: {WAIT}거래일 안에 정상 시가 없음", "n": count(g["entry"] < 0), "of": len(g)}, {"item": f"{st}: 자료 끝이라 60일이 모자람", "n": count((g["entry"] >= 0) & ~g["ok"]), "of": len(g)}]
        k = g[g["ok"]]
        for h in WINDOWS:
            check += [{"item": f"{st}: {h}일 안에 시계열이 끝남 (마지막 종가 사용, 상장폐지 수익 포함)", "n": count(k[f"ended{h}"]), "of": len(k)},
                      {"item": f"{st}: {h}일 안에 빈 종가가 있음", "n": count(k[f"hole{h}"]), "of": len(k)}]
        both = (g["ok"] & o["ok"].to_numpy()).to_numpy()
        check.append({"item": f"{st}: C-03 계산에서 20일 수익률이 비었던 것", "n": count(o["ret20"].isna() & o["ok"]), "of": count(o["ok"])})
        for c in ("ret20", "ret60", "big", "fall"):
            check.append({"item": f"{st}: {c} 평균, C-03 방식", "value": o.loc[o["ok"], c].astype(float).mean()})
            check.append({"item": f"{st}: {c} 평균, 이번 방식", "value": k[c].astype(float).mean()})
        check.append({"item": f"{st}: 결과 분류가 C-03과 같음", "n": count((g["result"].to_numpy() == o["result"].to_numpy())[both]), "of": count(both)})
    save(check, "check")

    e = e[e["ok"]].drop(columns="ok").reset_index(drop=True)
    e["outcome"], e["era"] = e["result"].map(RESULTS), bm.era(p.dates[e["t"]])
    e["year"], e["month"] = p.dates[e["t"]].year, p.dates[e["t"]].month
    is_first = e["state"] == "초기"
    e.loc[is_first, "kind"] = kind_of(e[is_first])
    e.loc[is_first, "night_kind"] = np.where(e.loc[is_first, "overnight"] >= 0.5, "절반 이상", "절반 미만")
    e.loc[is_first, "kind_night"] = e["kind"] + " · 갭 " + e["night_kind"]
    e.loc[is_first, "similar"] = np.where(e.loc[is_first, "rise"] < 0.25, e.loc[is_first, "kind"], None)    # nearly the same rise so far
    e["market"] = np.where(e["spy_above"].astype(bool), "SPY 200일선 위", "SPY 200일선 아래")
    e["size"] = np.where(e["cap_rank"].isna(), None, np.where(e["cap_rank"] <= 500, "1–500위", np.where(e["cap_rank"] <= 1500, "501–1500위", "1501위 이하")))
    e.assign(symbol=p.symbols[e["col"]], date=p.dates[e["t"]]).to_parquet(private / "events.parquet")
    m = e.merge(pairs(p, e, fifth), on=["root", "state"])
    log(f"상태 {len(e):,}건, 짝 {len(m):,}건 {time.time() - t0:.0f}s")

    clock, versus, who = [], [], []
    for st in STATES:
        g, x = e[e["state"] == st], m[m["state"] == st]
        b = x[[c for c in x if c.endswith("_b")]].rename(columns=lambda c: c[:-2])
        groups = [("전체", g), *[(o, g[g["outcome"] == o]) for o in RESULTS.values()], ("무작위", b)]
        groups += [(f"{h}일 파동 안", g[g[f"wave{h}"]]) for h in found] + [("60일 파동 밖", g[~g["wave60"]])] if 60 in found else []
        groups.append(("전체, 60일을 다 채운 종목만", g[~g["ended60"]]))
        for name, d in groups:
            clock += spread(d, ["gap", *MEASURES], state=st, group=name)
            who.append({"state": st, "group": name, "n": len(d), "share": len(d) / len(g), "big": d["big"].mean(), "fall": d["fall"].mean(), "up_first": d["up_first"].mean(),
                        "down_first": d["down_first"].mean(), "ended60": d["ended60"].mean()})
        splits = ["all", "era", "market", "size", "fifth", *(["kind", "night_kind", "kind_night", "similar"] if st == "초기" else []), *NEW_FEATURES[st]]
        for s in splits:
            v = pd.Series("전체", index=x.index) if s == "all" else thirds(x[s]) if s in NEW_FEATURES[st] else x[s]
            for value in (["낮음", "가운데", "높음"] if s in NEW_FEATURES[st] else sorted(v.dropna().unique())):
                d = x[v == value]
                row = {"state": st, "split": s, "value": value, "label": NEW_FEATURES[st].get(s, s), "feature_median": d[s].median() if s in NEW_FEATURES[st] else np.nan}
                versus.append({**row, **compare(d, quarters(p, d["t"])), **{o: (d["outcome"] == o).mean() for o in RESULTS.values()}, **({"wave60": d["wave60"].mean()} if 60 in found else {})})
    log(f"무작위 비교 {time.time() - t0:.0f}s")

    # the first ten sessions after the entry, then the same clock again
    for name, d, t10 in (("첫 반응", m[m["state"] == "초기"], "entry"), ("첫 반응 (무작위 종목)", m[m["state"] == "초기"], "entry_b")):
        c = d["col" if t10 == "entry" else "col_b"].to_numpy()
        t = d[t10].to_numpy() + REACT - 1
        start = p.open[d[t10].to_numpy(), c].astype("float64")
        now = p.close[t, c].astype("float64") / start - 1.0
        q = pd.DataFrame({"root": d["root"].to_numpy(), "state": name, "t": t, "col": c, "react": np.where(now >= 0.10, "+10% 이상", np.where(now <= -0.10, "−10% 이하", "그 사이"))})
        q = q[np.isfinite(now) & p.eligible[t, c]].reset_index(drop=True)
        q = pd.concat([q, follow(p, q["t"].to_numpy(), q["col"].to_numpy())], axis=1)
        q = q[q["ok"]].drop(columns="ok").merge(pairs(p, q, fifth), on=["root", "state"])
        for value in ("−10% 이하", "그 사이", "+10% 이상"):
            g = q[q["react"] == value]
            versus.append({"state": name, "split": "react", "value": value, "label": "확인 뒤 첫 10거래일", **compare(g, quarters(p, g["t"]))})
    save(versus, "versus_random")
    save(clock, "clock")
    save(who, "groups")

    # other recognition levels, all names against matched random ones
    rungs = []
    for rung in (0.30, 0.50):
        r = bm.states(p, rung)
        r = r[r["state"] == "초기"].reset_index(drop=True)
        r = pd.concat([r, follow(p, r["t"].to_numpy(), r["col"].to_numpy())], axis=1)
        r = r[r["ok"]].merge(pairs(p, r[r["ok"]], fifth), on=["root", "state"])
        rungs.append({"rung": rung, **compare(r, quarters(p, r["t"]))})
        for name, d in (("상태", r), ("무작위", r[[c for c in r if c.endswith("_b")]].rename(columns=lambda c: c[:-2]))):
            clock += spread(d, MEASURES, state=f"+{int(100 * rung)}% 확인", group=name)
    save(rungs, "rungs")
    save(clock, "clock")

    # pullbacks
    d = e[e["state"] == "조정"]
    rows = []
    cuts = {"전체": pd.Series("전체", index=d.index), "하락 속도": pd.cut(d["drop_days"], [0, 2, 5, 10, 999], labels=["1–2일", "3–5일", "6–10일", "11일 이상"]),
            "조정 전 오른 폭": pd.cut(d["rise"], [0, 0.3, 0.5, 1, 99], labels=["30% 미만", "30–50%", "50–100%", "100% 이상"]), "하락 때 거래량 / 상승 때": thirds(d["drop_volume"]),
            "하락 중 밤사이 갭의 몫": thirds(d["drop_night"]), "앞 상승의 최대 하루 몫": thirds(d["up_jump"]), "시장": d["market"], "시총": d["size"]}
    for split, v in cuts.items():
        for value, g in d.groupby(v, observed=True):
            rows.append({"split": split, "value": value, "n": len(g), "recovered": g["recovered"].mean(), "returned": g["returned"].mean(), "neither": 1 - g["recovered"].mean() - g["returned"].mean(),
                         "won_of_decided": g["recovered"].sum() / max(g["recovered"].sum() + g["returned"].sum(), 1), "driftless": g["even"].mean(),
                         "recover_days_median": g["recover_days"].median(), "extra_depth_median": g["extra_depth"].median(), "retrace_median": g["retrace"].median()})
    save(rows, "pullbacks")
    values = []
    for st in STATES:
        for o, g in e[e["state"] == st].groupby("outcome"):
            values += spread(g, NEW_FEATURES[st], state=st, outcome=o)
    save(values, "features_by_outcome")
    save(pd.concat([bm.table_auc(e[e["state"] == st], e["era"].nunique() > 1, NEW_FEATURES[st]) for st in STATES]), "auc")
    save(profile(p, e), "profile")
    log(f"조정 · 특징 · 경로 {time.time() - t0:.0f}s")

    meta = {**label, "first": str(p.dates[0].date()), "last": str(p.dates[-1].date()), "symbols_read": len(p.symbols), "start": bm.START, "end": bm.END, "floors": {str(k): v for k, v in p.floors.items()},
            "windows": WINDOWS, "wait": WAIT, "leg": PULLBACK, "react": REACT, "shuffles": SHUFFLES, "seed": SEED, "seconds": round(time.time() - t0)}
    (public / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        write_figures(public)
        if cases:
            for h in [k for k in found if k >= 20]:
                draw_waves(p, found[h], private / "cases" / f"waves_{h}.png", rng)
            note = lambda r: (f"저점 뒤 {int(r['speed'])}일 +{100 * r['rise']:.0f}%  최대 하루 몫 {100 * r['jump']:.0f}%  밤사이 몫 {100 * r['overnight']:.0f}%  거래량 {r['rel_volume']:.1f}배"
                              f"   →  60일 최고 {100 * r['up60']:+.0f}% 최저 {100 * r['down60']:+.0f}%")
            for i, (kind, d) in enumerate(pick_cases(p, e, cases, rng).items(), 1):
                draw_paths(p, d, private / "cases" / f"kind_{i}.png", note)
    except ImportError:
        log("matplotlib이 없어 그림은 건너뜁니다. 표는 모두 있습니다.")
    log(f"끝 {time.time() - t0:.0f}s → {public}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="상승이 만들어지는 경로 관찰")
    ap.add_argument("--panel", type=Path)
    ap.add_argument("--eligible", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--etf", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    if a.dry:
        return run(bm.dry_prices(), a.out, {"source": "synthetic"})
    if a.etf:
        return run(bm.load_etf(), a.out, {"source": "ETF snapshot (survivors)"})
    if not a.panel or not a.eligible:
        ap.error("--panel 과 --eligible 이 필요합니다 (또는 --etf, --dry)")
    run(bm.load_crsp(a.panel, a.eligible, 0), a.out, {"source": "CRSP panel_daily3000", "sample": "group 0 of 10"})


if __name__ == "__main__":
    main()
