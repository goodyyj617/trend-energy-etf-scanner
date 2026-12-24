"""비범한 상승의 형성 과정 관찰 (C-03 개정 1). Observation only: no strategy, no exit rule, no cost, no pass mark.

    python -m lab.bigmove_study --panel DIR --eligible FILE --out DIR [--tenth 0 | --all]
    python -m lab.bigmove_study --etf --out DIR            # the ETF snapshot in the repository
    python -m lab.bigmove_study --dry --out DIR            # synthetic prices, checks the pipeline

Two readings of the same prices, kept apart on purpose:

A. Backward (outcome known). Big rises are extracted from every eligible name by a fixed rule: the
   h-session return from an eligible day is in the top 1% of that day's eligible names AND at least an
   absolute floor. Overlapping windows of one symbol are one wave (start = lowest close before the peak,
   peak = highest close of the merged span). This tells how such rises were built. It says nothing about
   whether they could have been picked.
B. Forward (outcome unknown). Every eligible name that reaches a state visible at that day's close is
   followed, whatever came next: 초기 (first close 20% above its lowest close of the last 60 sessions),
   조정 (first close 10% below the highest close since), 회복 (first close above that high again). This
   gives the failures and the ordinary cases, and the base rate.

Forward measures start at the open of the next session and use closes only, so the order of two touches is
never ambiguous. The baseline of a state is an eligible name drawn on the same day from the same fifth of
60-day volatility. Nothing after END is read; the last events leave HORIZON sessions of room.

Sampling: symbols are split into ten fixed groups by a hash of the identifier. The pilot reads one group;
the other nine stay unread for a later check. (The daily top-1% line uses the closes of all symbols: it is one
number per day.)

Known limits of these tables, measured in lab/path_study.py (check.csv): an open the day after a state can be a
no-trade midpoint or the delisting bar; ret20 is empty when the 20th close is missing; `left` is 0 both when the
peak was the recognition day and when no open followed.

Output: out/public = counts, shares, quantiles (no symbol). out/private = per-stock rows and price charts made
from CRSP: they stay on the user's own drive and are never committed or pasted anywhere.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .data import BENCHMARK

START, END = "1994-01-01", "2023-12-31"
FLOORS = {5: 0.20, 20: 0.30, 60: 0.50}        # absolute floor of a big rise, per horizon (stocks)
FLOORS_ETF = {5: 0.08, 20: 0.15, 60: 0.25}
TOP_SHARE = 0.01                              # and in the top 1% of the day's eligible names
VOL_Z = 3.0                                   # the volatility-scaled lens, for comparison only
LOW_WINDOW, RUNGS, RUNG = 60, (0.10, 0.20, 0.30, 0.50), 0.20
PULLBACK = 0.10
HORIZON, GAP = 60, 20
UP, DOWN = 0.30, -0.20                        # what counts as a big rise / a big fall after a state
PAST = 252
SEED = 20261222
CHUNK = 500
STATES = ("초기", "조정", "회복")
FEATURES = {"vol60": "60일 변동성", "r20": "20일 수익률 r", "er20": "ER20", "te20": "TE20", "speed": "저점 뒤 걸린 일수",
            "jump": "최대 하루 상승의 몫", "overnight": "밤사이 갭의 몫", "rel20": "SPY 대비 20일 강도",
            "pre120": "저점 이전 120일 수익률", "dist_high": "52주 고가까지 거리", "contraction": "저점 이전 변동성 수축(20일/60일)",
            "rel_volume": "저점 뒤 거래량 / 이전 50일", "breadth": "그날 같은 상태인 종목 비율", "spy20": "SPY 20일 수익률",
            "cap_rank": "시총 순위"}
MARKET_LEVEL = ("breadth", "spy20")           # one value per day


@dataclass
class Prices:
    dates: pd.DatetimeIndex
    symbols: np.ndarray
    open: np.ndarray            # float32, sessions x symbols
    close: np.ndarray
    volume: np.ndarray
    eligible: np.ndarray        # bool
    line: dict                  # horizon -> top-1% return line per start day
    spy: np.ndarray
    cap_rank: np.ndarray | None = None
    names: dict = field(default_factory=dict)
    merged: dict = field(default_factory=dict)   # symbol -> delisting code
    floors: dict = field(default_factory=lambda: dict(FLOORS))


# --------------------------------------------------------------------------- reading

def group_of(symbol: str) -> int:
    return int(hashlib.sha1(f"{SEED}:{symbol}".encode()).hexdigest(), 16) % 10


def columns_of(path: Path) -> list[str]:
    import pyarrow.parquet as pq
    schema = pq.read_schema(path)
    index = {c for c in (schema.pandas_metadata or {}).get("index_columns", []) if isinstance(c, str)}
    return [n for n in schema.names if n not in index]


def read_wide(path: Path, symbols: list[str]) -> pd.DataFrame:
    t = pd.read_parquet(path, columns=symbols)
    return t.loc[t.index <= pd.Timestamp(END)]


def top_lines(close_of, eligible: np.ndarray, n_symbols: int, horizons=tuple(FLOORS), chunk: int = CHUNK) -> dict:
    """The day's 99th percentile of the h-session return over all eligible names that have a close h sessions
    later or whose series ended before that (last close). close_of(a, b) gives the closes of columns a..b."""
    T = eligible.shape[0]
    store = {h: [] for h in horizons}
    for a in range(0, n_symbols, chunk):
        b = min(a + chunk, n_symbols)
        c, e = close_of(a, b), eligible[:, a:b]
        filled = pd.DataFrame(c).ffill().to_numpy()
        for h in horizons:
            with np.errstate(divide="ignore", invalid="ignore"):   # a delisting at -100% leaves a zero price
                r = filled[h:] / c[:-h] - 1.0
            day, col = np.nonzero(e[:-h] & np.isfinite(r))
            store[h].append((day.astype("int32"), r[day, col].astype("float32")))
    out = {}
    for h, parts in store.items():
        day, r = np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
        line = np.full(T, np.nan)
        q = pd.Series(r).groupby(day).quantile(1 - TOP_SHARE)
        line[q.index.to_numpy()] = q.to_numpy()
        out[h] = line
    return out


def load_crsp(panel_dir: Path, eligible_file: Path, tenth: int | None, log=print) -> Prices:
    everyone = [s for s in columns_of(panel_dir / "close.parquet") if s != BENCHMARK]
    el = pd.read_parquet(eligible_file)
    dates = read_wide(panel_dir / "close.parquet", [BENCHMARK]).index
    el = el.reindex(index=dates, columns=everyone, fill_value=False).to_numpy(dtype=bool)
    log(f"종목 {len(everyone):,}개, 거래일 {len(dates):,}일 ({dates[0].date()} – {dates[-1].date()})")
    line = top_lines(lambda a, b: read_wide(panel_dir / "close.parquet", everyone[a:b]).to_numpy("float32"), el, len(everyone))
    log("날짜별 상위 1% 선 계산 끝")
    pick = np.array([i for i, s in enumerate(everyone) if tenth is None or group_of(s) == tenth])
    symbols = [everyone[i] for i in pick]
    get = lambda f: read_wide(panel_dir / f"{f}.parquet", symbols)[symbols].to_numpy("float32")
    info = pd.read_csv(panel_dir / "info.csv", dtype={"symbol": str, "name": str}).set_index("symbol")
    rank = get("extra_cap_rank") if (panel_dir / "extra_cap_rank.parquet").exists() else None
    log(f"이번에 읽은 종목 {len(symbols):,}개" + ("" if tenth is None else f" (열 묶음 중 {tenth}번)"))
    return Prices(dates, np.array(symbols), get("open"), get("close"), get("volume"), el[:, pick], line,
                  read_wide(panel_dir / "close.parquet", [BENCHMARK])[BENCHMARK].to_numpy("float64"), rank,
                  info["name"].to_dict(), info["delist_code"].dropna().to_dict())


def load_etf() -> Prices:
    """The frozen ETF snapshot (today's survivors, 2016-08 on), cut at END."""
    from .data import load_snapshot
    p = load_snapshot()
    keep = [s for s in p.close.columns if s != BENCHMARK]
    cut = p.close.index <= pd.Timestamp(END)
    get = lambda t: t.loc[cut, keep].to_numpy("float32")
    c = get(p.close)
    dollar = pd.DataFrame(c * get(p.volume)).rolling(21, min_periods=21).mean().to_numpy()
    seen = np.isfinite(c).cumsum(axis=0)
    el = np.isfinite(c) & (seen > 126) & (dollar >= 1e6) & (c >= 5)
    line = top_lines(lambda a, b: c[:, a:b], el, len(keep), tuple(FLOORS_ETF))
    names = p.info.set_index("symbol")["name"].to_dict()
    return Prices(p.close.index[cut], np.array(keep), get(p.open), c, get(p.volume), el, line,
                  p.close.loc[cut, BENCHMARK].to_numpy("float64"), None, names, {}, dict(FLOORS_ETF))


def dry_prices(n: int = 160, sessions: int = 1500) -> Prices:
    rng = np.random.default_rng(SEED)
    dates = pd.bdate_range("1996-01-02", periods=sessions)
    vol = rng.uniform(0.01, 0.04, n)
    close = 20 * np.exp(np.cumsum(rng.standard_t(4, (sessions, n)) * vol / np.sqrt(2), axis=0))
    open_ = np.vstack([close[:1], close[:-1]]) * np.exp(rng.normal(0, 0.003, (sessions, n)))
    for j in range(0, n, 16):
        close[900:, j] = open_[900:, j] = np.nan
    el = np.isfinite(close) & (np.arange(sessions)[:, None] > 130)
    line = top_lines(lambda a, b: close[:, a:b], el, n)
    return Prices(dates, np.array([f"S{i:03d}" for i in range(n)]), open_.astype("float32"), close.astype("float32"),
                  rng.lognormal(12, 0.4, (sessions, n)).astype("float32"), el, line, 100 * np.exp(np.cumsum(rng.normal(3e-4, 0.01, sessions))))


# --------------------------------------------------------------------------- volatility fifths

def volatility(p: Prices) -> tuple[np.ndarray, np.ndarray]:
    """(60-session daily volatility, the day's fifth among eligible names 1..5, 0 = none)."""
    vol = np.empty_like(p.close)
    for a in range(0, p.close.shape[1], CHUNK):
        with np.errstate(divide="ignore", invalid="ignore"):
            r = pd.DataFrame(np.log(p.close[:, a:a + CHUNK].astype("float64"))).diff()
        vol[:, a:a + CHUNK] = r.rolling(60, min_periods=40).std().to_numpy("float32")
    fifth = np.zeros(vol.shape, dtype="uint8")
    for t in range(vol.shape[0]):
        ok = np.flatnonzero(p.eligible[t] & np.isfinite(vol[t]))
        if len(ok) >= 5:
            order = vol[t, ok].argsort(kind="stable").argsort(kind="stable")
            fifth[t, ok] = 1 + (5 * order) // len(ok)
    return vol, fifth


# --------------------------------------------------------------------------- A. big rises, looking back

def merge_windows(days: np.ndarray, h: int) -> list[tuple[int, int]]:
    """Start days of qualifying windows -> spans [first start, last end]; windows that overlap are one span."""
    out: list[list[int]] = []
    for d in days:
        if out and d <= out[-1][1]:
            out[-1][1] = d + h
        else:
            out.append([d, d + h])
    return [(a, b) for a, b in out]


def waves(p: Prices, vol: np.ndarray, h: int, lens: str = "both") -> pd.DataFrame:
    T = p.close.shape[0]
    first = int(np.searchsorted(p.dates, pd.Timestamp(START)))
    rows = []
    for j in range(p.close.shape[1]):
        c = p.close[:, j].astype("float64")
        if not p.eligible[:, j].any():
            continue
        f = pd.Series(c).ffill().to_numpy()
        with np.errstate(invalid="ignore"):
            r = f[h:] / c[:-h] - 1.0
            hit = {"abs": r >= p.floors[h], "rank": r >= p.line[h][:-h],
                   "vol": np.log1p(r) >= VOL_Z * vol[:-h, j] * np.sqrt(h)}
        hit["both"] = hit["abs"] & hit["rank"]
        days = np.flatnonzero(hit[lens] & p.eligible[:-h, j])
        days = days[days >= first]
        last = int(np.flatnonzero(np.isfinite(c))[-1])
        for a, b in merge_windows(days, h):
            b = min(b, last)
            seg = c[a:b + 1]
            if len(seg) < 2 or not np.isfinite(seg).any():
                continue
            peak = a + int(np.nanargmax(seg))
            if peak == a:
                continue
            low = a + int(np.nanargmin(c[a:peak + 1]))
            if low == peak:
                continue
            rows.append({"col": j, "start": low, "peak": peak, "rise": c[peak] / c[low] - 1.0, "windows": int(((days >= a) & (days <= b)).sum()),
                         "ends_soon": last < T - 1 and last - peak <= 120})
    return pd.DataFrame(rows, columns=["col", "start", "peak", "rise", "windows", "ends_soon"])


def formation(p: Prices, w: pd.DataFrame, fifth: np.ndarray) -> pd.DataFrame:
    """How each wave was built, start -> peak, and what was left once its rise was visible (state 초기)."""
    rows = []
    for col, s, k in w[["col", "start", "peak"]].itertuples(index=False):
        c, o = p.close[:, col].astype("float64"), p.open[:, col].astype("float64")
        path = pd.Series(c[s:k + 1]).ffill().to_numpy()
        g = np.diff(np.log(path))
        total = np.log(path[-1] / path[0])
        prev = path[:-1]
        night = np.nansum(np.log(np.where(np.isfinite(o[s + 1:k + 1]), o[s + 1:k + 1], prev) / prev))
        high = np.maximum.accumulate(path)
        dd = path / high - 1.0
        under = dd < -PULLBACK
        starts = np.flatnonzero(under & ~np.r_[False, under[:-1]])
        spells = {int(np.flatnonzero(high == high[i])[0]) for i in starts}  # one per running high
        trough = int(dd.argmin())
        back = np.flatnonzero(path[trough:] >= high[trough])
        rec = {"days": k - s, "total": total, "top1": g.max() / total, "top3": np.sort(g)[-3:].sum() / total, "night": night / total,
               "max_dd": dd.min(), "pullbacks": len(spells), "recover_days": int(back[0]) if len(back) and dd.min() < 0 else 0,
               "first_half": np.log(path[len(path) // 2] / path[0]) / total, "fifth": int(fifth[s, col])}
        lo = np.array([np.nanmin(c[max(0, d - LOW_WINDOW + 1):d + 1]) if np.isfinite(c[max(0, d - LOW_WINDOW + 1):d + 1]).any() else np.nan
                       for d in range(s, k + 1)])
        x = path / lo - 1.0
        for rung in RUNGS:
            tag = f"{int(100 * rung)}"
            seen = np.flatnonzero((x >= rung) & (np.arange(len(x)) > 0))
            if not len(seen):
                continue
            d = s + int(seen[0])
            rec[f"seen{tag}"] = d - s
            entry = o[d + 1] if d + 1 < len(o) else np.nan
            if d < k and np.isfinite(entry) and entry > 0:
                rest = c[d + 1:k + 1]
                rec[f"left{tag}"] = c[k] / entry - 1.0
                rec[f"left_share{tag}"] = np.log(c[k] / entry) / total
                rec[f"against{tag}"] = min(np.nanmin(rest) / entry - 1.0, 0.0)
                rec[f"left_days{tag}"] = k - d
            else:
                rec[f"left{tag}"] = 0.0
                rec[f"left_share{tag}"] = 0.0
        rows.append(rec)
    return pd.concat([w.reset_index(drop=True), pd.DataFrame(rows)], axis=1)


# --------------------------------------------------------------------------- B. visible states, looking forward

def spaced(days: np.ndarray, gap: int = GAP) -> list[int]:
    out: list[int] = []
    for d in days:
        if not out or d - out[-1] > gap:
            out.append(int(d))
    return out


def states(p: Prices, rung: float = RUNG, least: int = 40) -> pd.DataFrame:
    """Every 초기 event and the 조정 / 회복 that followed it (each its own row, linked by `root`)."""
    first = int(np.searchsorted(p.dates, pd.Timestamp(START)))
    rows, root = [], 0
    for j in range(p.close.shape[1]):
        if not p.eligible[:, j].any():
            continue
        c = p.close[:, j].astype("float64")
        s = pd.Series(c)
        with np.errstate(invalid="ignore"):
            x = (s / s.rolling(LOW_WINDOW, min_periods=least).min() - 1.0).to_numpy()
            cross = (x >= rung) & ~(np.r_[np.nan, x[:-1]] >= rung) & p.eligible[:, j]
        for d in spaced(np.flatnonzero(cross & (np.arange(len(c)) >= first))):
            root += 1
            low = max(0, d - LOW_WINDOW + 1) + int(np.nanargmin(c[max(0, d - LOW_WINDOW + 1):d + 1]))
            base = float(c[low])
            rows.append((root, "초기", j, d, base, c[d], low, d))
            high, top, stage, stop = c[d], d, "초기", min(d + HORIZON, len(c) - 1)
            t = d + 1
            while t <= stop:
                if np.isfinite(c[t]):
                    if stage == "초기":
                        if c[t] <= (1 - PULLBACK) * high:
                            rows.append((root, "조정", j, t, base, high, low, top))
                            stage, stop = "조정", min(t + HORIZON, len(c) - 1)
                        if c[t] > high:
                            high, top = c[t], t
                    elif c[t] > high:
                        rows.append((root, "회복", j, t, base, high, low, top))
                        break
                    elif c[t] <= base:
                        break
                t += 1
    ev = pd.DataFrame(rows, columns=["root", "state", "col", "t", "base", "high", "low_day", "top_day"])
    ok = p.eligible[ev["t"].to_numpy(), ev["col"].to_numpy()]
    return ev[ok].reset_index(drop=True)


def matched_random(p: Prices, ev: pd.DataFrame, fifth: np.ndarray) -> pd.DataFrame:
    """One eligible name per event: same day, same volatility fifth, not the event's own symbol."""
    rng = np.random.default_rng(SEED)
    t, col = ev["t"].to_numpy(), ev["col"].to_numpy()
    out = np.full(len(ev), -1)
    f = fifth[t, col]
    for (day, q), idx in pd.Series(np.arange(len(ev))).groupby([t, f]):
        pool = np.flatnonzero(fifth[day] == q)
        if q and len(pool) > 1:
            i = idx.to_numpy()
            pick = rng.integers(0, len(pool) - 1, len(i))
            own = np.searchsorted(pool, col[i])
            out[i] = pool[pick + (pick >= own)]
    b = ev[["root", "state", "t"]].copy()
    b["col"] = out
    return b[b["col"] >= 0].reset_index(drop=True)


def forward(p: Prices, t: np.ndarray, col: np.ndarray, base: np.ndarray | None = None) -> pd.DataFrame:
    """Closes of the HORIZON sessions after t against the open of t + 1. `full` = the window lies inside the data."""
    T = p.close.shape[0]
    out = []
    for a in range(0, len(t), 50_000):
        tt, cc = t[a:a + 50_000], col[a:a + 50_000]
        idx = tt[:, None] + 1 + np.arange(HORIZON)
        inside = idx < T
        c = np.where(inside, p.close[np.minimum(idx, T - 1), cc[:, None]], np.nan).astype("float64")
        entry = np.where(tt + 1 < T, p.open[np.minimum(tt + 1, T - 1), cc], np.nan).astype("float64")
        ok = np.isfinite(entry) & (entry > 0) & np.isfinite(c).any(axis=1)
        entry = np.where(ok, entry, np.nan)
        r = c / entry[:, None] - 1.0
        hi, lo = np.where(np.isfinite(r), r, -np.inf), np.where(np.isfinite(r), r, np.inf)
        rows = np.arange(len(tt))
        best = hi.argmax(axis=1)
        valid = np.isfinite(c)
        last = np.where(valid.any(axis=1), HORIZON - 1 - valid[:, ::-1].argmax(axis=1), 0)
        before = np.where(np.arange(HORIZON)[None, :] <= best[:, None], lo, np.inf).min(axis=1)
        d = pd.DataFrame({"ok": ok, "full": inside[:, -1], "gap": entry / p.close[tt, cc] - 1.0, "up": hi[rows, best], "down": lo.min(axis=1),
                          "against": np.minimum(before, 0.0), "peak_day": best + 1, "ret20": r[rows, np.minimum(last, 19)], "ret60": r[rows, last]})
        hit_up = np.where((r >= UP).any(axis=1), (r >= UP).argmax(axis=1), HORIZON)
        hit_dn = np.where((r <= DOWN).any(axis=1), (r <= DOWN).argmax(axis=1), HORIZON)
        d["big"], d["fall"] = hit_up < HORIZON, hit_dn < HORIZON
        d["up_first"], d["down_first"] = hit_up < hit_dn, hit_dn < hit_up
        if base is not None:
            b = base[a:a + 50_000]
            hit_base = np.where((c <= b[:, None]).any(axis=1), (c <= b[:, None]).argmax(axis=1), HORIZON)
            d["result"] = np.where(hit_up < hit_base, "큰 상승", np.where(hit_base < HORIZON, "출발점 복귀", "평범"))
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    d["ok"] &= d["full"]
    return d


def features(p: Prices, ev: pd.DataFrame, vol: np.ndarray) -> pd.DataFrame:
    """What was visible at the close of t (nothing later is read)."""
    spy = pd.Series(p.spy)
    spy20 = (spy / spy.shift(20) - 1.0).to_numpy()
    above = (spy > spy.rolling(200, min_periods=200).mean()).to_numpy()
    n_el = p.eligible.sum(axis=1)
    frames = []
    for a in range(0, len(ev), 20_000):
        e = ev.iloc[a:a + 20_000]
        t, col = e["t"].to_numpy(), e["col"].to_numpy()
        idx = t[:, None] - np.arange(PAST - 1, -1, -1)
        cc = col[:, None]
        c = np.where(idx >= 0, p.close[np.maximum(idx, 0), cc], np.nan).astype("float64")
        o = np.where(idx >= 0, p.open[np.maximum(idx, 0), cc], np.nan).astype("float64")
        v = np.where(idx >= 0, p.volume[np.maximum(idx, 0), cc], np.nan).astype("float64")
        rows, L = np.arange(len(t)), PAST - 1
        w = np.where(np.isfinite(c[:, -LOW_WINDOW:]), c[:, -LOW_WINDOW:], np.inf)
        low = L - (LOW_WINDOW - 1 - w.argmin(axis=1))
        pos = np.arange(PAST)[None, :]
        after, prior = pos > low[:, None], pos <= low[:, None]
        with np.errstate(all="ignore"):
            g = np.log(c[:, 1:] / c[:, :-1])
            g = np.c_[np.full(len(t), np.nan), g]
            night = np.c_[np.full(len(t), np.nan), np.log(o[:, 1:] / c[:, :-1])]
            rise = np.log(c[:, L] / c[rows, low])
            r20 = c[:, L] / c[:, L - 20] - 1.0
            path = np.abs(np.diff(c[:, L - 20:], axis=1)).sum(axis=1)
            er = np.maximum(c[:, L] - c[:, L - 20], 0) / np.where(path > 0, path, np.nan)
            back = lambda k: np.where((pos > low[:, None] - k) & prior, g, np.nan)
            vb = np.where((pos > low[:, None] - 50) & prior, v, np.nan)
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                f = pd.DataFrame({
                    "vol60": vol[t, col], "r20": r20, "er20": er, "te20": r20 * er, "speed": L - low,
                    "jump": np.nanmax(np.where(after, g, np.nan), axis=1) / rise,
                    "overnight": np.nansum(np.where(after, night, 0.0), axis=1) / rise,
                    "rel20": r20 - spy20[t], "pre120": c[rows, low] / c[rows, np.maximum(low - 120, 0)] - 1.0,
                    "dist_high": c[:, L] / np.nanmax(c, axis=1) - 1.0,
                    "contraction": np.nanstd(back(20), axis=1) / np.nanstd(back(60), axis=1),
                    "rel_volume": np.nanmean(np.where(after, v, np.nan), axis=1) / np.nanmean(vb, axis=1),
                    "spy20": spy20[t]})
        f["spy_above"] = above[t]
        if p.cap_rank is not None:
            f["cap_rank"] = p.cap_rank[t, col]
        frames.append(f)
    f = pd.concat(frames, ignore_index=True).replace([np.inf, -np.inf], np.nan)
    recent = np.zeros((len(p.dates) + 1,))
    for st in STATES:  # share of eligible names that entered the same state in the last five sessions
        m = (ev["state"] == st).to_numpy()
        recent = np.bincount(ev.loc[m, "t"], minlength=len(p.dates)).astype(float)
        five = pd.Series(recent).rolling(5, min_periods=1).sum().to_numpy() / np.maximum(n_el, 1)
        f.loc[m, "breadth"] = five[ev.loc[m, "t"].to_numpy()]
    return f


# --------------------------------------------------------------------------- tables

def pair_counts(x: pd.Series, y: pd.Series, stratum: pd.Series) -> pd.DataFrame:
    """Per stratum: `pairs` (with outcome x without) and `won`, the pairs in which the one with the outcome is higher."""
    d = pd.DataFrame({"x": x, "y": y.astype(float), "s": stratum}).dropna()
    d["rank"] = d.groupby("s")["x"].rank()
    d["ry"] = d["rank"] * d["y"]
    g = d.groupby("s").agg(n=("y", "size"), n1=("y", "sum"), r1=("ry", "sum"))
    g["pairs"] = g["n1"] * (g["n"] - g["n1"])
    g["won"] = np.where(g["pairs"] > 0, g["r1"] - g["n1"] * (g["n1"] + 1) / 2, 0.0)
    return g[["pairs", "won"]]


def auc(x: pd.Series, y: pd.Series, stratum: pd.Series) -> float:
    """Chance that an event with the outcome has the higher value than one without, inside the same stratum
    (0.5 = no difference). Strata are weighted by their number of pairs."""
    g = pair_counts(x, y, stratum).sum()
    return float(g["won"] / g["pairs"]) if g["pairs"] > 0 else np.nan


def auc_interval(x: pd.Series, y: pd.Series, stratum: pd.Series, block: pd.Series, boot: int = 500) -> tuple[float, float]:
    """95% interval of auc(), resampling whole blocks (calendar quarters). A stratum lies inside one block."""
    g = pair_counts(x, y, stratum)
    b = g.groupby(pd.Series(block.to_numpy(), index=stratum.to_numpy()).groupby(level=0).first().reindex(g.index)).sum().to_numpy()
    if not len(b) or b[:, 0].sum() == 0:
        return np.nan, np.nan
    s = b[np.random.default_rng(SEED).integers(0, len(b), (boot, len(b)))].sum(axis=1)
    s = s[s[:, 0] > 0]
    lo, hi = np.quantile(s[:, 1] / s[:, 0], [0.025, 0.975])
    return float(lo), float(hi)


def era(dates: pd.DatetimeIndex) -> np.ndarray:
    y = np.asarray(dates.year)
    return np.where(y <= 2003, "1994–2003", np.where(y <= 2013, "2004–2013", "2014–2023"))


def quantiles(d: pd.DataFrame, cols: list[str], **key) -> list[dict]:
    out = []
    for c in cols:
        v = d[c].dropna().astype(float)
        if len(v):
            q = v.quantile([0.1, 0.25, 0.5, 0.75, 0.9]).to_numpy()
            out.append({**key, "measure": c, "n": len(v), "mean": v.mean(), "q10": q[0], "q25": q[1], "median": q[2], "q75": q[3], "q90": q[4]})
    return out


def table_lenses(p: Prices, vol, fifth) -> pd.DataFrame:
    rows = []
    for h in p.floors:
        for lens in ("abs", "rank", "vol", "both"):
            w = waves(p, vol, h, lens)
            if w.empty:
                continue
            y = pd.Series(p.dates[w["start"]].year).value_counts()
            q = fifth[w["start"], w["col"]]
            rows.append({"h": h, "lens": lens, "windows": int(w["windows"].sum()), "waves": len(w), "symbols": w["col"].nunique(),
                         "median_rise": w["rise"].median(), "median_days": (w["peak"] - w["start"]).median(), "top3_years": y.head(3).sum() / len(w),
                         "busiest_years": " ".join(str(v) for v in sorted(y.head(3).index)), "top_vol_fifth": (q == 5).sum() / max((q > 0).sum(), 1),
                         "low_vol_two_fifths": np.isin(q, (1, 2)).sum() / max((q > 0).sum(), 1), "ends_soon": w["ends_soon"].mean()})
    return pd.DataFrame(rows)


def shares(d: pd.DataFrame, key: dict) -> dict:
    touched = d["up_first"].sum() + d["down_first"].sum()
    return {**key, "n": len(d), "big": d["big"].mean(), "fall": d["fall"].mean(), "up_first": d["up_first"].mean(), "down_first": d["down_first"].mean(),
            "up_of_touched": d["up_first"].sum() / touched if touched else np.nan, "ret20_mean": d["ret20"].mean(), "ret60_mean": d["ret60"].mean(),
            "ret60_median": d["ret60"].median(), "up_median": d["up"].median(), "down_median": d["down"].median(), "against_median": d["against"].median(),
            "gap_median": d["gap"].median()}


def difference(e: pd.DataFrame, b: pd.DataFrame, dates: pd.DatetimeIndex, boot: int = 1000) -> list[dict]:
    """State minus matched random, paired by event; 95% interval from resampling calendar quarters."""
    m = e.merge(b, on=["root", "state"], suffixes=("", "_b"))
    quarter = pd.PeriodIndex(dates[m["t"]], freq="Q")
    rng = np.random.default_rng(SEED)
    out = []
    for c in ("big", "fall", "ret20", "ret60"):
        d = m[c].astype(float) - m[f"{c}_b"].astype(float)
        g = d.groupby(np.asarray(quarter.astype(str))).agg(["sum", "size"]).to_numpy()
        i = rng.integers(0, len(g), (boot, len(g)))
        s = g[i].sum(axis=1)
        lo, hi = np.quantile(s[:, 0] / s[:, 1], [0.025, 0.975])
        out.append({"measure": c, "n": len(d), "state_mean": m[c].astype(float).mean(), "random_mean": m[f"{c}_b"].astype(float).mean(),
                    "difference": d.mean(), "ci_low": lo, "ci_high": hi})
    return out


def table_auc(e: pd.DataFrame, by_era: bool, features: dict | None = None) -> pd.DataFrame:
    """Which stock-level features separate the outcomes, inside the same day and volatility fifth.

    Strata must not span days: two events of one month share the market move between them, which lowers the later one's
    remaining return and raises its past return, so any feature that contains the market's past return looks
    informative on a pure random walk (AUC about 0.43 for the market's 20-day return; see the test). Market-level
    features are equal inside a day and only get the unstratified column."""
    features = features or FEATURES
    rows = []
    for st in STATES:
        d = e[e["state"] == st]
        if d.empty:
            continue
        touched = d["up_first"] | d["down_first"]
        w = d[touched]                                       # only events that moved far: which side came first
        same = d["t"].astype(str) + "/" + d["fifth"].astype(str)
        quarter = d["year"] * 10 + (d["month"] - 1) // 3
        for f in [k for k in features if k in d]:
            row = {"state": st, "feature": f, "label": features[f], "n": int(d[f].notna().sum()), "big_median": d.loc[d["big"], f].median(),
                   "other_median": d.loc[~d["big"], f].median()}
            for name, x in (("big", d), ("fall", d), ("direction", w)):
                y = x["up_first" if name == "direction" else name]
                row[f"{name}_raw"] = auc(x[f], y, pd.Series("all", index=x.index))
                if f in MARKET_LEVEL:
                    continue
                row[f"{name}_pairs"] = pair_counts(x[f], y, same[x.index])["pairs"].sum()
                row[f"{name}_same"] = auc(x[f], y, same[x.index])
                row[f"{name}_low"], row[f"{name}_high"] = auc_interval(x[f], y, same[x.index], quarter[x.index])
                if by_era:
                    for label, g in x.groupby("era"):
                        row[f"{name}_same {label}"] = auc(g[f], y[g.index], same[g.index])
            rows.append(row)
    return pd.DataFrame(rows)


def mean_paths(p: Prices, e: pd.DataFrame, before: int = 120, after: int = HORIZON) -> pd.DataFrame:
    """Median path of the 초기 events by later result, close of the state day = 100."""
    rows = []
    k = np.arange(-before, after + 1)
    T = p.close.shape[0]
    d = e[(e["state"] == "초기") & (e["t"] >= before)]
    for name, g in d.groupby("result"):
        g = g.sample(min(len(g), 20_000), random_state=SEED)
        idx = g["t"].to_numpy()[:, None] + k
        c = np.where(idx < T, p.close[np.minimum(idx, T - 1), g["col"].to_numpy()[:, None]], np.nan).astype("float64")
        x = pd.DataFrame(100 * c / p.close[g["t"], g["col"]][:, None].astype("float64"))
        q = x.quantile([0.25, 0.5, 0.75]).to_numpy()
        rows += [{"result": name, "n": len(g), "day": int(kk), "q25": a, "median": b, "q75": c3} for kk, a, b, c3 in zip(k, *q)]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- charts of single cases (private for CRSP)

def choose_cases(p: Prices, e: pd.DataFrame, per_era: int = 3) -> pd.DataFrame:
    """Random 초기 events that became a big rise (one per calendar quarter, so one market rebound cannot fill the page), and for each the event of another name within ten sessions, in the same
    volatility fifth, with the closest r20 and ER20 that day, that did not (returned to its start, or ordinary)."""
    rng = np.random.default_rng(SEED)
    d = e[(e["state"] == "초기") & (e["t"] >= 120)].dropna(subset=["r20", "er20"])
    z = d[["r20", "er20"]].rank(pct=True)
    rows, pair = [], 0
    for name, g in d[d["result"] == "큰 상승"].groupby("era"):
        g = g.loc[rng.permutation(g.index.to_numpy())]
        g = g[~pd.Series(p.dates[g["t"]].to_period("Q"), index=g.index).duplicated()]
        for i in g.index[:per_era]:
            a = d.loc[i]
            pool = d[(d["result"] != "큰 상승") & ((d["t"] - a["t"]).abs() <= 10) & (d["fifth"] == a["fifth"]) & (d["col"] != a["col"])]
            if pool.empty:
                continue
            j = ((z.loc[pool.index] - z.loc[i]) ** 2).sum(axis=1).idxmin()
            pair += 1
            rows += [{"pair": pair, "side": "큰 상승", **a}, {"pair": pair, "side": "닮은 출발, 다른 결과", **d.loc[j]}]
    return pd.DataFrame(rows)


def use_fonts():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:
        import koreanize_matplotlib  # noqa: F401
    except ImportError:
        from . import figures
        figures._plt()
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#e6e6e6",
                         "grid.linewidth": 0.6, "axes.axisbelow": True, "font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold"})
    return plt


BLUE, ORANGE, GREY, INK = "#257de0", "#f47230", "#b8b8b8", "#191919"


def draw_cases(p: Prices, cases: pd.DataFrame, folder: Path, per_page: int = 3) -> None:
    plt = use_fonts()
    from matplotlib.ticker import MaxNLocator, NullLocator
    folder.mkdir(parents=True, exist_ok=True)
    pairs = sorted(cases["pair"].unique())
    for page in range(0, len(pairs), per_page):
        some = pairs[page:page + per_page]
        fig, axes = plt.subplots(len(some), 2, figsize=(12.5, 3.3 * len(some)), squeeze=False, sharey="row")
        for ax_row, k in zip(axes, some):
            for ax, (_, r) in zip(ax_row, cases[cases["pair"] == k].iterrows()):
                t, col = int(r["t"]), int(r["col"])
                a, b = t - 120, min(t + HORIZON, len(p.dates) - 1)
                y = 100 * p.close[a:b + 1, col] / p.close[t, col]
                x = np.arange(a, b + 1) - t
                color = BLUE if r["side"] == "큰 상승" else ORANGE
                ax.plot(x[x <= 0], y[x <= 0], color=INK, linewidth=1.4)
                ax.plot(x[x >= 0], y[x >= 0], color=color, linewidth=1.8)
                ax.axvline(0, color=GREY, linewidth=1)
                ax.axhline(100 * r["base"] / p.close[t, col], color=GREY, linewidth=1, linestyle=":")
                ax.set_yscale("log")
                ax.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))
                ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
                ax.yaxis.set_minor_locator(NullLocator())
                name = str(p.names.get(p.symbols[col], "") or "")
                ax.set_title(f"{k}. {r['side']} · {p.symbols[col]} {name[:34]} · {p.dates[t].date()}", loc="left", pad=18)
                ax.text(0, 1.02, f"r20 {100 * r['r20']:+.0f}%  ER20 {r['er20']:.2f}  60일 최대 {100 * r['up']:+.0f}%  60일 최저 {100 * r['down']:+.0f}%",
                        transform=ax.transAxes, va="bottom", fontsize=8, color="#666666")
                ax.set_xlabel("상태 확인일로부터의 거래일 (세로선 = 확인일 종가 = 100)")
        fig.tight_layout()
        fig.savefig(folder / f"cases_{page // per_page + 1:02d}.png", dpi=110)
        plt.close(fig)


def draw_stages(p: Prices, e: pd.DataFrame, folder: Path, each: int = 3) -> pd.DataFrame:
    """Random 초기 -> 조정 -> 회복 sequences, half that ended as a big rise and half that did not, with the days marked."""
    plt = use_fonts()
    from matplotlib.ticker import MaxNLocator, NullLocator
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + 1)
    t = e.pivot_table(index="root", columns="state", values="t", aggfunc="first").reindex(columns=list(STATES)).dropna().astype(int)
    d = e[e["state"] == "회복"].set_index("root").loc[lambda x: x.index.isin(t.index)]
    picked = []
    for big in (True, False):
        g = d[(d["up_first"] if big else ~d["big"])]
        g = g.loc[rng.permutation(g.index.to_numpy())]
        g = g[~pd.Series(p.dates[g["t"]].to_period("Q"), index=g.index).duplicated()]
        picked += [(r, "회복 뒤 +30% 도달" if big else "회복 뒤 +30% 미도달") for r in g.index[:each]]
    if not picked:
        return pd.DataFrame()
    n = (len(picked) + 1) // 2
    fig, axes = plt.subplots(n, 2, figsize=(12.5, 3.3 * n), squeeze=False)
    order = [x for pair in zip(picked[:each], picked[each:]) for x in pair] if len(picked) == 2 * each else picked
    for ax, (root, name) in zip(axes.ravel(), order):
        r, days = d.loc[root], t.loc[root]
        col, t0 = int(r["col"]), int(days["초기"])
        a, b = max(t0 - 60, 0), min(int(days["회복"]) + HORIZON, len(p.dates) - 1)
        y = 100 * p.close[a:b + 1, col] / p.close[t0, col]
        x = np.arange(a, b + 1) - t0
        seen = x <= days["회복"] - t0
        color = BLUE if name == "회복 뒤 +30% 도달" else ORANGE
        ax.plot(x[seen], y[seen], color=INK, linewidth=1.4)
        ax.plot(x[x >= days["회복"] - t0], y[x >= days["회복"] - t0], color=color, linewidth=1.8)
        for st in STATES:
            k = int(days[st])
            v = 100 * p.close[k, col] / p.close[t0, col]
            ax.plot(k - t0, v, "o", color=INK, markersize=5)
            ax.annotate(st, (k - t0, v), xytext=(0, -13 if st == "조정" else 8), textcoords="offset points", ha="center", fontsize=8.5)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(MaxNLocator(6, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}")
        ax.yaxis.set_minor_locator(NullLocator())
        ax.margins(y=0.12)
        ax.set_title(f"{name} · {p.symbols[col]} {str(p.names.get(p.symbols[col], '') or '')[:30]} · 초기 {p.dates[t0].date()}", loc="left")
        ax.set_xlabel("'초기' 확인일로부터의 거래일 (그날 종가 = 100)")
    for ax in axes.ravel()[len(order):]:
        ax.set_visible(False)
    fig.tight_layout()
    fig.savefig(folder / "stages.png", dpi=110)
    plt.close(fig)
    return pd.DataFrame(order, columns=["root", "side"])


# --------------------------------------------------------------------------- figures from the public tables only

def write_figures(public: Path, folder: Path | None = None) -> None:
    plt = use_fonts()
    folder = folder or public / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    read = lambda n: pd.read_csv(public / f"{n}.csv")

    lens = read("lenses")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.6))
    names = {"abs": "절대 상승률만", "rank": "그날 상위 1%만", "vol": "변동성 대비 3배", "both": "둘 다 (제안)"}
    hs = sorted(lens["h"].unique())
    for ax, col, title in ((axes[0], "top3_years", "가장 많은 세 해에 몰린 비율"), (axes[1], "top_vol_fifth", "변동성 상위 1/5 종목의 비율")):
        for i, (key, name) in enumerate(names.items()):
            d = lens[lens["lens"] == key].set_index("h").reindex(hs)
            bars = ax.bar(np.arange(len(hs)) + (i - 1.5) * 0.2, 100 * d[col], 0.18, label=name, color=("#f2a600", "#00b894", GREY, BLUE)[i])
            ax.bar_label(bars, fmt="%.0f", fontsize=7.5, color="#666666")
        ax.set_xticks(range(len(hs)), [f"{h}거래일" for h in hs])
        ax.set_ylabel("%")
        ax.set_title(title, loc="left")
        ax.margins(y=0.15)
    axes[1].legend(frameon=False, fontsize=8, loc="upper center", ncol=4, bbox_to_anchor=(-0.1, -0.1))
    fig.savefig(folder / "lenses.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    a = read("auc").dropna(subset=["big_same", "fall_same"])
    fig, axes = plt.subplots(1, len(STATES), figsize=(13, 5.2), sharey=True, sharex=True)
    order = a[a["state"] == STATES[0]].sort_values("direction_same")["label"].tolist()
    marks = (("fall_same", "-20% 하락을 겪었나", ORANGE, "o"), ("big_same", "+30% 상승이 나왔나", BLUE, "o"), ("direction_same", "크게 움직인 것 중 위가 먼저였나 (가는 선 = 95% 구간)", INK, "D"))
    for ax, st in zip(axes, STATES):
        d = a[a["state"] == st].set_index("label").reindex(order)
        y = np.arange(len(order))
        ax.hlines(y, d[["big_same", "fall_same"]].min(axis=1), d[["big_same", "fall_same"]].max(axis=1), color="#dddddd", linewidth=3, zorder=1)
        ax.hlines(y, d["direction_low"], d["direction_high"], color=INK, linewidth=0.9, zorder=2)
        for col, name, color, marker in marks:
            ax.scatter(d[col], y, color=color, marker=marker, s=34 if marker == "o" else 26, zorder=3, label=name)
        ax.axvline(0.5, color=GREY, linewidth=1)
        ax.set_yticks(y, order)
        ax.set_title(st, loc="left")
        ax.set_xlabel("같은 날 · 같은 변동성 구간 안 AUC (0.5 = 구분 못 함)")
    axes[1].legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
    fig.savefig(folder / "auc_updown.png", dpi=130, bbox_inches="tight")
    plt.close(fig)

    left, after = read("remaining"), read("after_state")
    bars = [(f"{h}거래일 큰 상승으로 끝난 것만 골라 본 경우", left[(left["h"] == h) & (left["kind"] == "전체") & (left["measure"] == f"left{int(100 * RUNG)}")], ORANGE)
            for h in sorted(left["h"].unique())]
    bars += [("같은 '초기' 상태에 이른 모든 종목", after[(after["state"] == "초기") & (after["who"] == "상태") & (after["measure"] == "up")], BLUE),
             ("같은 날 · 같은 변동성 무작위 종목", after[(after["state"] == "초기") & (after["who"] == "무작위") & (after["measure"] == "up")], GREY)]
    fig, ax = plt.subplots(figsize=(10, 3.4))
    for y, (name, d, color) in enumerate(bars):
        if d.empty:
            continue
        r = 100 * d.iloc[0][["q10", "q25", "median", "q75", "q90"]].astype(float)
        ax.hlines(y, r["q10"], r["q90"], color=color, linewidth=2)
        ax.hlines(y, r["q25"], r["q75"], color=color, linewidth=9, alpha=0.45)
        ax.plot(r["median"], y, "o", color=color, markersize=8, markeredgecolor="white")
        ax.annotate(f"{r['median']:+.0f}%", (r["median"], y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5)
    ax.set_yticks(range(len(bars)), [b[0] for b in bars])
    ax.invert_yaxis()
    ax.margins(y=0.15)
    ax.set_xlabel("다음 날 시가부터 (위: 파동 고점까지 / 아래: 60거래일 안 최고 종가까지) 상승률 (%). 점 = 중앙값, 굵은 띠 = 25-75%, 선 = 10-90%")
    ax.set_title(f"저점 대비 +{int(100 * RUNG)}%를 확인한 뒤 남은 상승: 결과로 골라 보면 커 보인다", loc="left")
    fig.tight_layout()
    fig.savefig(folder / "hindsight.png", dpi=130)
    plt.close(fig)

    m = read("median_paths")
    fig, ax = plt.subplots(figsize=(9, 4.2))
    for name, color in (("큰 상승", BLUE), ("평범", GREY), ("출발점 복귀", ORANGE)):
        d = m[m["result"] == name]
        if len(d):
            ax.plot(d["day"], d["median"], color=color, linewidth=2, label=f"{name} ({int(d['n'].iloc[0]):,}건)")
            ax.fill_between(d["day"], d["q25"], d["q75"], color=color, alpha=0.12, linewidth=0)
    ax.axvline(0, color=INK, linewidth=0.8)
    ax.set_xlabel("'초기' 상태 확인일로부터의 거래일")
    ax.set_ylabel("가격 (확인일 종가 = 100)")
    ax.set_title("결과별 중앙 경로 (띠 = 25–75%). 오른쪽은 결과로 나눈 것이라 갈라지는 것이 당연함", loc="left")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(folder / "median_paths.png", dpi=130)
    plt.close(fig)

    s = read("states")
    d = s[s["split"] == "전체"]
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    y = 0
    ticks = []
    for st in STATES:
        for who in ("상태", "무작위"):
            r = d[(d["state"] == st) & (d["who"] == who)]
            if r.empty:
                continue
            r = r.iloc[0]
            ax.barh(y, 100 * r["big"], color=BLUE if who == "상태" else "#a9cdf5", height=0.7)
            ax.barh(y, -100 * r["fall"], color=ORANGE if who == "상태" else "#fbc7ab", height=0.7)
            ax.text(100 * r["big"] + 0.5, y, f"{100 * r['big']:.1f}%", va="center", fontsize=8)
            ax.text(-100 * r["fall"] - 0.5, y, f"{100 * r['fall']:.1f}%", va="center", ha="right", fontsize=8)
            ticks.append((y, f"{st} · {'상태' if who == '상태' else '같은 날 · 같은 변동성 무작위'}"))
            y += 1
        y += 0.5
    ax.set_yticks([v for v, _ in ticks], [n for _, n in ticks])
    ax.invert_yaxis()
    ax.margins(x=0.15)
    ax.set_xlabel("60거래일 안에 -20% 이하로 내려간 비율  ←   →  +30% 이상으로 올라간 비율 (%)")
    ax.set_title("상태를 확인한 다음 날 시가부터", loc="left")
    fig.tight_layout()
    fig.savefig(folder / "states.png", dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- run

def run(p: Prices, out: Path, label: dict, log=print, cases: bool = True) -> None:
    public, private = out / "public", out / "private"
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    save = lambda d, n: d.to_csv(public / f"{n}.csv", index=False, encoding="utf-8")
    t0 = time.time()
    vol, fifth = volatility(p)
    log(f"변동성 구간 {time.time() - t0:.0f}s")

    save(table_lenses(p, vol, fifth), "lenses")
    q_rows, left_rows, year_rows = [], [], []
    for h in p.floors:
        w = waves(p, vol, h)
        if w.empty:
            continue
        w = formation(p, w, fifth)
        w["date"], w["symbol"] = p.dates[w["start"]], p.symbols[w["col"]]
        w.to_parquet(private / f"waves_{h}.parquet")
        w["kind"] = np.where(w["top1"] >= 0.5, "하루에 절반 이상", "여러 날에 걸침")
        measures = ["rise", "days", "top1", "top3", "night", "first_half", "max_dd", "pullbacks", "recover_days"]
        for name, g in [("전체", w), *w.groupby("kind")]:
            q_rows += quantiles(g, measures, h=h, kind=name)
            q_rows.append({"h": h, "kind": name, "measure": "share", "n": len(g), "mean": len(g) / len(w)})
            q_rows.append({"h": h, "kind": name, "measure": "any_pullback", "n": len(g), "mean": (g["pullbacks"] > 0).mean()})
            q_rows.append({"h": h, "kind": name, "measure": "ends_soon", "n": len(g), "mean": g["ends_soon"].mean()})
            for rung in RUNGS:
                tag = int(100 * rung)
                if f"seen{tag}" in g:
                    s = g.dropna(subset=[f"seen{tag}"])
                    left_rows += [{**r, "reached": len(s) / len(g)} for r in
                                  quantiles(s, [c for c in (f"seen{tag}", f"left{tag}", f"left_share{tag}", f"against{tag}") if c in s], h=h, kind=name, rung=rung)]
        y = pd.Series(p.dates[w["start"]].year).value_counts().sort_index()
        year_rows += [{"h": h, "year": int(a), "waves": int(b)} for a, b in y.items()]
        log(f"{h}거래일 상승 파동 {len(w):,}개 {time.time() - t0:.0f}s")
    save(pd.DataFrame(q_rows), "formation")
    save(pd.DataFrame(left_rows), "remaining")
    save(pd.DataFrame(year_rows), "waves_by_year")

    ev = states(p)
    log(f"상태 {len(ev):,}건 {time.time() - t0:.0f}s")
    e = pd.concat([ev, forward(p, ev["t"].to_numpy(), ev["col"].to_numpy(), ev["base"].to_numpy()), features(p, ev, vol)], axis=1)
    e["fifth"] = fifth[e["t"], e["col"]]
    b = matched_random(p, ev, fifth)
    b = pd.concat([b, forward(p, b["t"].to_numpy(), b["col"].to_numpy())], axis=1)
    b["spy_above"], b["fifth"] = b[["root", "state"]].merge(e[["root", "state", "spy_above", "fifth"]], on=["root", "state"], how="left")[["spy_above", "fifth"]].to_numpy().T
    flow = [{"step": s, "n": int((e["state"] == s).sum())} for s in STATES]
    roots = e[(e["state"] == "초기") & e["ok"]]
    follow = ev.pivot_table(index="root", columns="state", values="t", aggfunc="first").reindex(roots["root"])
    has = lambda s: follow[s].notna().to_numpy() if s in follow else np.zeros(len(follow), bool)
    flow += [{"step": "초기 → 조정", "n": int(has("조정").sum()), "share": has("조정").mean()},
             {"step": "조정 → 회복", "n": int(has("회복").sum()), "share": has("회복").sum() / max(has("조정").sum(), 1)}]
    for name, g in roots.groupby("result"):
        flow.append({"step": f"초기의 결과: {name}", "n": len(g), "share": len(g) / len(roots)})
    save(pd.DataFrame(flow), "flow")

    e, b = e[e["ok"]].reset_index(drop=True), b[b["ok"]].reset_index(drop=True)
    for d in (e, b):
        d["year"], d["month"], d["era"] = p.dates[d["t"]].year, p.dates[d["t"]].month, era(p.dates[d["t"]])
        d["market"] = np.where(d["spy_above"].astype(bool), "SPY 200일선 위", "SPY 200일선 아래")
        d["vol_group"] = d["fifth"].map(lambda x: f"변동성 {int(x)}/5" if x == x else "없음")
    e["symbol"], e["date"] = p.symbols[e["col"]], p.dates[e["t"]]
    e.to_parquet(private / "states.parquet")
    rows, diff, spread = [], [], []
    for st in STATES:
        for who, d in (("상태", e), ("무작위", b)):
            g = d[d["state"] == st]
            if g.empty:
                continue
            spread += quantiles(g, ["up", "down", "against", "peak_day", "ret20", "ret60"], state=st, who=who)
            rows.append(shares(g, {"state": st, "who": who, "split": "전체", "value": "전체"}))
            for split in ("era", "market", "vol_group"):
                rows += [shares(x, {"state": st, "who": who, "split": split, "value": v}) for v, x in g.groupby(split)]
        if (e["state"] == st).any() and (b["state"] == st).any():
            diff += [{"state": st, **r} for r in difference(e[e["state"] == st], b[b["state"] == st], p.dates)]
    save(pd.DataFrame(rows), "states")
    save(pd.DataFrame(diff), "vs_random")
    save(pd.DataFrame(spread), "after_state")
    per_day = e[e["state"] == "초기"].groupby("t").size().reindex(range(int(e["t"].min()), int(e["t"].max()) + 1), fill_value=0)
    save(table_auc(e, by_era=e["era"].nunique() > 1), "auc")
    save(mean_paths(p, e), "median_paths")
    results = [r for name, g in e[e["state"] == "초기"].groupby("result") for r in quantiles(g, [f for f in FEATURES if f in g], result=name)]
    save(pd.DataFrame(results), "features_by_result")
    log(f"집계 {time.time() - t0:.0f}s")

    meta = {**label, "first": str(p.dates[0].date()), "last": str(p.dates[-1].date()), "symbols_read": len(p.symbols), "start": START, "end": END,
            "floors": {str(k): v for k, v in p.floors.items()}, "top_share": TOP_SHARE, "low_window": LOW_WINDOW, "rung": RUNG, "pullback": PULLBACK,
            "horizon": HORIZON, "episode_gap": GAP, "up": UP, "down": DOWN, "seed": SEED, "eligible_per_day_median": float(np.median(p.eligible.sum(axis=1))),
            "early_states_per_day_median": float(per_day.median()), "early_states_per_day_max": int(per_day.max()), "seconds": round(time.time() - t0)}
    (public / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    try:
        write_figures(public)
        if cases:
            chosen = choose_cases(p, e, 3 if e["era"].nunique() > 1 else 6)
            chosen.to_csv(private / "cases.csv", index=False, encoding="utf-8-sig")
            draw_cases(p, chosen, private / "cases")
            draw_stages(p, e, private / "cases")
    except ImportError:
        log("matplotlib이 없어 그림은 건너뜁니다. 표는 모두 있습니다.")
    log(f"끝 {time.time() - t0:.0f}s → {public}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="비범한 상승의 형성 과정 관찰")
    ap.add_argument("--panel", type=Path)
    ap.add_argument("--eligible", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tenth", type=int, default=0, help="열 묶음 중 읽을 묶음 (0–9)")
    ap.add_argument("--all", action="store_true", help="모든 종목 (공통 기준을 정한 뒤에)")
    ap.add_argument("--etf", action="store_true")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    if a.dry:
        return run(dry_prices(), a.out, {"source": "synthetic"})
    if a.etf:
        return run(load_etf(), a.out, {"source": "ETF snapshot (survivors)"})
    if not a.panel or not a.eligible:
        ap.error("--panel 과 --eligible 이 필요합니다 (또는 --etf, --dry)")
    tenth = None if a.all else a.tenth
    run(load_crsp(a.panel, a.eligible, tenth), a.out, {"source": "CRSP panel_daily3000", "sample": "all" if a.all else f"group {tenth} of 10"})


if __name__ == "__main__":
    main()
