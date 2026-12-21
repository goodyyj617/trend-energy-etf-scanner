"""사건 차트북 1호 (DECISIONS 106): what happened after a visible price event, seen from the first
moment one could have acted. Observation only: no strategy, no account, no cost, no pass mark.

    python -m lab.chartbook_study --panel DIR --eligible FILE --out DIR [--stage detect,measure,report,cards]
    python -m lab.chartbook_study --dry --out DIR          # synthetic panel, checks the pipeline

Events are the registered Stage G-2 blocks (lab/blocks.py), value fixed before any result:
V2 `g_ret_z5` z = 2.5 (5일 급등) and V6 `g_contraction_break` q = 20 (수축 뒤 돌파), first day only,
on a name that passes the stored daily eligible list that day. The event is defined by the state at
the close of day t and by nothing later. Every measure starts at the open of day t + 1 (a reference
point for measuring, not a trading rule). Dates 1994-01-03 .. 2023; nothing after 2023-12-31 is read,
so the last event day leaves POST sessions of room.

Stages (each keeps its files, a rerun skips what is done):
  detect   raw first-day events per symbol chunk                        -> _work/d_*.parquet
  measure  episodes (same symbol and event within EPISODE_GAP sessions = one), a date-matched random
           eligible name per episode as the baseline, features at t, paths after t + 1
                                                                        -> private/events.parquet
  report   aggregate tables and figures, no symbol in any of them       -> public/
  cards    about 40 chart cards, a blind book (nothing after t, no name, no date, price indexed to
           100 at t) and a revealed book                                -> private/

`private/` holds per-stock rows and price charts made from CRSP: it stays on the user's Drive and is
never committed. `public/` holds counts, shares and quantiles only.

Same-day rule for 'which came first' (daily bars cannot order two touches inside one day): when the
up level and the down level are both reached on the same day, the day's open decides if it is already
beyond one of them; otherwise the event is counted as `same_day` (순서 불명), its own class.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import blocks
from .data import BENCHMARK, FIELDS, Panel

# ---- registered before any result (DECISIONS 106)
EVENTS = {"V2": ("g_ret_z5", 2.5, "5일 급등"), "V6": ("g_contraction_break", 20, "수축 뒤 돌파")}
START, END = "1994-01-01", "2023-12-31"
PRE, POST = 120, 60
HORIZONS = (5, 20, 60)
TOUCH = {"t60": (60, 0.20, -0.10), "t20": (20, 0.10, -0.05)}  # sessions, up level, down level
EPISODE_GAP = 20
OVERLAP_DAYS = 5
SEED = 20261221
CHUNK = 400
N_RANDOM, N_PAIRS = 8, 6
TE_WINDOWS = (20, 63)
BOOT = 1000
MIN_CELL = 50  # r-ER 지도에서 이보다 적은 칸은 비운다
G2_COUNTS = {"V2": 127_856, "V6": 250_509}  # Stage G-2 memo, 1993-2023, adjusted-price list
CLASSES = ["up_first", "down_first", "same_day", "neither"]
CLASS_KO = {"up_first": "상승 기준 먼저", "down_first": "하락 기준 먼저", "same_day": "같은 날 (순서 불명)",
            "neither": "둘 다 닿지 않음"}
FEATURES = ["r20", "r63", "er20", "er63", "te20", "te63", "dist_high252", "rel_volume", "cap_rank", "spy_above_200"]

# colours: the dataviz reference palette (light surface), by role
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, MUTED, GRID, NEUTRAL, SURFACE = "#191919", "#666666", "#e6e6e6", "#b8b8b8", "#ffffff"


# --------------------------------------------------------------------------- reading the panel

def panel_symbols(panel_dir: Path) -> list[str]:
    import pyarrow.parquet as pq
    schema = pq.read_schema(panel_dir / "close.parquet")
    index = {c for c in (schema.pandas_metadata or {}).get("index_columns", []) if isinstance(c, str)}
    return [n for n in schema.names if n not in index]


def read_fields(panel_dir: Path, symbols: list[str], end: str = END, extra: tuple[str, ...] = ()) -> dict:
    """Wide tables of the given symbols, rows up to `end` only (nothing later is ever loaded)."""
    out = {}
    for f in FIELDS + tuple(f"extra_{k}" for k in extra):
        path = panel_dir / f"{f}.parquet"
        if not path.exists():
            continue
        t = pd.read_parquet(path, columns=symbols)
        out[f] = t.loc[t.index <= pd.Timestamp(end)].astype("float64")
    return out


def chunk_panel(tables: dict) -> Panel:
    return Panel(*(tables[f] for f in FIELDS))


# --------------------------------------------------------------------------- events, features

def event_masks(tables: dict, eligible: pd.DataFrame) -> dict[str, np.ndarray]:
    """First-day event AND eligible that day, per event key (dates x symbols, numpy bool)."""
    p = chunk_panel(tables)
    ok = eligible.reindex(index=p.close.index, columns=p.close.columns, fill_value=False).to_numpy(dtype=bool)
    out = {}
    for key, (block, value, _) in EVENTS.items():
        sig = blocks.ALL_BLOCKS[block].compute(p, value)
        out[key] = sig.to_numpy(dtype=bool) & ok
    return out


def trend_energy(close: pd.DataFrame, n: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """r, ER, TE over n sessions, the formulas of src/features.py on a wide table:
    r = C / C[-n] - 1, ER = max(C - C[-n], 0) / sum|dC| (NaN when the path is 0), TE = r x ER."""
    r = close / close.shift(n) - 1.0
    path = close.diff().abs().rolling(n).sum()
    er = (close - close.shift(n)).clip(lower=0) / path.replace(0, np.nan)
    return r, er, r * er


def feature_tables(tables: dict) -> dict[str, np.ndarray]:
    c, h, v = tables["close"], tables["high"], tables["volume"]
    out = {}
    for n in TE_WINDOWS:
        r, er, te = trend_energy(c, n)
        out[f"r{n}"], out[f"er{n}"], out[f"te{n}"] = r.to_numpy(), er.to_numpy(), te.to_numpy()
    out["dist_high252"] = (c / h.rolling(252, min_periods=200).max() - 1.0).to_numpy()
    out["rel_volume"] = (v / v.shift(1).rolling(50, min_periods=50).mean().replace(0, np.nan)).to_numpy()
    if "extra_cap_rank" in tables:
        out["cap_rank"] = tables["extra_cap_rank"].to_numpy()
    return out


# --------------------------------------------------------------------------- paths after t + 1

def first_touch(o: np.ndarray, hi: np.ndarray, lo: np.ndarray, entry: np.ndarray, up: float, down: float) -> np.ndarray:
    """Class per row over the given window (rows x sessions, session 0 = entry day)."""
    with np.errstate(invalid="ignore"):
        hit_up = hi >= (entry * (1.0 + up))[:, None]
        hit_dn = lo <= (entry * (1.0 + down))[:, None]
        n = hi.shape[1]
        d_up = np.where(hit_up.any(axis=1), hit_up.argmax(axis=1), n)
        d_dn = np.where(hit_dn.any(axis=1), hit_dn.argmax(axis=1), n)
        out = np.full(len(entry), "neither", dtype=object)
        out[d_up < d_dn] = "up_first"
        out[d_dn < d_up] = "down_first"
        both = (d_up == d_dn) & (d_up < n)
        day_open = o[np.arange(len(entry)), np.minimum(d_up, n - 1)]
        open_up = both & (day_open >= entry * (1.0 + up))
        open_dn = both & (day_open <= entry * (1.0 + down))
    out[both] = "same_day"
    out[open_up] = "up_first"
    out[open_dn] = "down_first"
    return out


def measure(tables: dict, t: np.ndarray, col: np.ndarray) -> pd.DataFrame:
    """Path measures of the (day index t, column) pairs: entry reference = open of t + 1."""
    O, H, L, C = (tables[f].to_numpy() for f in ("open", "high", "low", "close"))
    n = C.shape[0]
    idx = np.minimum(t[:, None] + 1 + np.arange(POST), n - 1)
    cols = col[:, None]
    o, c = O[idx, cols], C[idx, cols]
    hi = np.fmax(H[idx, cols], np.fmax(o, c))
    lo = np.fmin(L[idx, cols], np.fmin(o, c))
    inside = (t[:, None] + 1 + np.arange(POST)) <= n - 1
    for a in (o, c, hi, lo):
        a[~inside] = np.nan
    entry = o[:, 0]
    close_t = C[t, col]
    out = pd.DataFrame({"entry_ok": np.isfinite(entry) & (entry > 0) & np.isfinite(close_t)})
    with np.errstate(invalid="ignore", divide="ignore", all="ignore"):
        out["gap"] = entry / close_t - 1.0
        for hz in HORIZONS:
            hh, ll, cc = hi[:, :hz], lo[:, :hz], c[:, :hz]
            valid = np.isfinite(cc)
            last = np.where(valid.any(axis=1), hz - 1 - valid[:, ::-1].argmax(axis=1), 0)
            rows = np.arange(len(t))
            out[f"ret{hz}"] = cc[rows, last] / entry - 1.0
            peak = np.where(np.isfinite(hh).any(axis=1), np.nanargmax(np.where(np.isfinite(hh), hh, -np.inf), axis=1), 0)
            out[f"up{hz}"] = hh[rows, peak] / entry - 1.0
            out[f"down{hz}"] = np.nanmin(np.where(np.isfinite(ll), ll, np.inf), axis=1) / entry - 1.0
            out[f"peak_day{hz}"] = peak + 1
            before = np.where(np.arange(hz)[None, :] <= peak[:, None], ll, np.inf)
            out[f"down_before_peak{hz}"] = np.nanmin(np.where(np.isfinite(before), before, np.inf), axis=1) / entry - 1.0
            out[f"ended{hz}"] = ~valid[:, -1]
        for name, (hz, up, down) in TOUCH.items():
            out[name] = first_touch(o[:, :hz], hi[:, :hz], lo[:, :hz], entry, up, down)
    bad = ~out["entry_ok"].to_numpy()
    num = [k for k in out.columns if k not in ("entry_ok", *TOUCH) and not k.startswith("ended")]
    out.loc[bad, num] = np.nan
    for name in TOUCH:
        out.loc[bad, name] = "no_entry"
    return out


# --------------------------------------------------------------------------- episodes, baseline

def episodes(raw: pd.DataFrame, gap: int = EPISODE_GAP) -> pd.DataFrame:
    """Keep an event only when the same symbol's last kept event of that kind is more than `gap` sessions back."""
    raw = raw.sort_values(["kind", "symbol", "t"], kind="stable").reset_index(drop=True)
    keep = np.zeros(len(raw), dtype=bool)
    last_key, last_t = None, -10**9
    for i, (k, s, t) in enumerate(zip(raw["kind"].to_numpy(), raw["symbol"].to_numpy(), raw["t"].to_numpy())):
        if (k, s) != last_key or t - last_t > gap:
            keep[i] = True
            last_key, last_t = (k, s), t
    return raw.loc[keep].reset_index(drop=True)


def draw_baseline(eps: pd.DataFrame, eligible: pd.DataFrame, dates: pd.DatetimeIndex, seed: int = SEED) -> pd.DataFrame:
    """One random eligible name on the same day for every episode (kind 'B_<event>')."""
    rng = np.random.default_rng(seed)
    el = eligible.reindex(index=dates, fill_value=False)
    names = np.array([str(c) for c in el.columns])
    names_ok = names != BENCHMARK
    rows = []
    for (kind, t), n in eps.groupby(["kind", "t"], sort=True).size().items():
        pool = names[el.iloc[int(t)].to_numpy(dtype=bool) & names_ok]
        if len(pool):
            rows += [(f"B_{kind}", s, int(t)) for s in rng.choice(pool, size=int(n), replace=True)]
    return pd.DataFrame(rows, columns=["kind", "symbol", "t"])


def overlap_share(eps: pd.DataFrame, raw: pd.DataFrame, a: str, b: str, days: int = OVERLAP_DAYS) -> float:
    """Share of event a's episodes with a raw event b of the same symbol within +-days sessions."""
    other = {s: np.sort(g["t"].to_numpy()) for s, g in raw[raw["kind"] == b].groupby("symbol")}
    mine = eps[eps["kind"] == a]
    if not len(mine):
        return float("nan")
    hit = 0
    for s, t in zip(mine["symbol"].to_numpy(), mine["t"].to_numpy()):
        ts = other.get(s)
        if ts is not None:
            i = np.searchsorted(ts, t - days)
            hit += bool(i < len(ts) and ts[i] <= t + days)
    return hit / len(mine)


# --------------------------------------------------------------------------- stages

def _chunks(symbols: list[str]) -> list[list[str]]:
    return [symbols[i:i + CHUNK] for i in range(0, len(symbols), CHUNK)]


def _limits(dates: pd.DatetimeIndex) -> tuple[int, int]:
    """Day-index range of event days: from START to the last day with POST sessions of room before END."""
    first = int(dates.searchsorted(pd.Timestamp(START)))
    last = len(dates) - 1 - POST - 1
    return first, last


def stage_detect(panel_dir: Path, eligible_path: Path, out: Path, log=print) -> None:
    work = out / "_work"
    work.mkdir(parents=True, exist_ok=True)
    symbols = [s for s in panel_symbols(panel_dir) if s != BENCHMARK]
    eligible = None
    for i, chunk in enumerate(_chunks(symbols)):
        part = work / f"d_{i:03d}.parquet"
        if part.exists():
            continue
        if eligible is None:
            eligible = pd.read_parquet(eligible_path)
            eligible.columns = eligible.columns.astype(str)
        t0 = time.time()
        tables = read_fields(panel_dir, chunk)
        first, last = _limits(tables["close"].index)
        rows = []
        for kind, mask in event_masks(tables, eligible).items():
            tt, cc = np.nonzero(mask)
            keep = (tt >= first) & (tt <= last)
            rows.append(pd.DataFrame({"kind": kind, "symbol": np.array(chunk, dtype=object)[cc[keep]], "t": tt[keep]}))
        pd.concat(rows, ignore_index=True).to_parquet(part)
        log(f"detect {i + 1}/{len(_chunks(symbols))}  {time.time() - t0:.0f}s")


def stage_measure(panel_dir: Path, eligible_path: Path, out: Path, log=print) -> None:
    work, private = out / "_work", out / "private"
    private.mkdir(parents=True, exist_ok=True)
    if (private / "events.parquet").exists():
        return
    symbols = [s for s in panel_symbols(panel_dir) if s != BENCHMARK]
    parts = sorted(work.glob("d_*.parquet"))
    if len(parts) != len(_chunks(symbols)):
        raise SystemExit("detect 단계가 끝나지 않았습니다. --stage detect부터 다시 실행하세요.")
    raw = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    raw["symbol"] = raw["symbol"].astype(str)
    eps = episodes(raw)
    spy = read_fields(panel_dir, [BENCHMARK])["close"][BENCHMARK]
    dates = spy.index
    eligible = pd.read_parquet(eligible_path)
    eligible.columns = eligible.columns.astype(str)
    base = draw_baseline(eps, eligible, dates)
    del eligible
    todo = pd.concat([eps, base], ignore_index=True)
    raw.to_parquet(private / "events_raw.parquet")
    spy_ok = (spy > spy.rolling(200, min_periods=200).mean()).to_numpy()
    for i, chunk in enumerate(_chunks(symbols)):
        part = work / f"m_{i:03d}.parquet"
        if part.exists():
            continue
        t0 = time.time()
        mine = todo[todo["symbol"].isin(set(chunk))].reset_index(drop=True)
        if len(mine):
            tables = read_fields(panel_dir, chunk, extra=("cap_rank",))
            col = pd.Index(chunk).get_indexer(mine["symbol"])
            t = mine["t"].to_numpy(dtype=int)
            feats = feature_tables(tables)
            for k in FEATURES:
                if k in feats:
                    mine[k] = feats[k][t, col]
            mine["spy_above_200"] = spy_ok[t]
            mine["date"] = dates[t]
            mine = pd.concat([mine, measure(tables, t, col)], axis=1)
        mine.to_parquet(part)
        log(f"measure {i + 1}/{len(_chunks(symbols))}  {len(mine):,}건  {time.time() - t0:.0f}s")
    ev = pd.concat([pd.read_parquet(p) for p in sorted(work.glob("m_*.parquet"))], ignore_index=True)
    ev.to_parquet(private / "events.parquet")
    log(f"사건 {len(eps):,}건(묶은 뒤), 기준선 {len(base):,}건 → {private / 'events.parquet'}")


# --------------------------------------------------------------------------- report (aggregates only)

def _q(s: pd.Series) -> dict:
    s = s.dropna()
    if not len(s):
        return {}
    q = s.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
    return {"n": len(s), "mean": s.mean(), "q10": q[0.1], "q25": q[0.25], "median": q[0.5], "q75": q[0.75], "q90": q[0.9]}


def table_counts(ev: pd.DataFrame, raw: pd.DataFrame, n_days: int) -> pd.DataFrame:
    rows = []
    for kind in EVENTS:
        e, r = ev[ev["kind"] == kind], raw[raw["kind"] == kind]
        per_day = e.groupby("t").size().reindex(range(int(ev["t"].min()), int(ev["t"].max()) + 1), fill_value=0)
        other = [k for k in EVENTS if k != kind]
        rows.append({
            "event": kind, "name": EVENTS[kind][2], "raw_first_day_signals": len(r), "episodes": len(e),
            "merged_share": 1 - len(e) / max(len(r), 1), "no_entry": int((~e["entry_ok"]).sum()),
            "ended_within_60": int(e.loc[e["entry_ok"], "ended60"].sum()),
            "per_day_mean": per_day.mean(), "per_day_median": per_day.median(), "per_day_q90": per_day.quantile(0.9),
            "per_day_max": per_day.max(), "days": n_days,
            **{f"overlap_with_{o}_within_{OVERLAP_DAYS}d": overlap_share(e, raw, kind, o) for o in other},
            "stage_g2_signals_1993_2023": G2_COUNTS.get(kind),
        })
    return pd.DataFrame(rows)


def table_paths(ev: pd.DataFrame) -> pd.DataFrame:
    rows = []
    ok = ev[ev["entry_ok"]]
    for kind, g in ok.groupby("kind"):
        rows.append({"kind": kind, "measure": "gap", **_q(g["gap"])})
        for hz in HORIZONS:
            for m in ("ret", "up", "down", "down_before_peak", "peak_day"):
                rows.append({"kind": kind, "measure": f"{m}{hz}", **_q(g[f"{m}{hz}"].astype(float))})
            rows.append({"kind": kind, "measure": f"share_ret{hz}_positive", "n": len(g), "mean": (g[f"ret{hz}"] > 0).mean()})
            rows.append({"kind": kind, "measure": f"share_ended{hz}", "n": len(g), "mean": g[f"ended{hz}"].mean()})
    return pd.DataFrame(rows)


def table_touch(ev: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    ok = ev[ev["entry_ok"]]
    keys = ["kind"] + ([by] if by else [])
    rows = []
    for key, g in ok.groupby(keys):
        key = key if isinstance(key, tuple) else (key,)
        for name, (hz, up, down) in TOUCH.items():
            share = g[name].value_counts(normalize=True)
            rows.append({**dict(zip(keys, key)), "rule": f"+{up:.0%} / {down:.0%} / {hz}일", "n": len(g),
                         **{c: float(share.get(c, 0.0)) for c in CLASSES}, "median_ret60": g["ret60"].median()})
    return pd.DataFrame(rows)


def bootstrap_vs_baseline(ev: pd.DataFrame, reps: int = BOOT, seed: int = SEED) -> pd.DataFrame:
    """Event mean minus the date-matched baseline mean, days resampled as blocks (events of a day move together)."""
    ok = ev[ev["entry_ok"]].copy()
    ok["up_first_t60"] = (ok["t60"] == "up_first").astype(float)
    ok["down_first_t60"] = (ok["t60"] == "down_first").astype(float)
    rng = np.random.default_rng(seed)
    rows = []
    for kind in EVENTS:
        e, b = ok[ok["kind"] == kind], ok[ok["kind"] == f"B_{kind}"]
        days = np.union1d(e["t"].unique(), b["t"].unique())
        if not len(days) or not len(b):
            continue
        pick = rng.integers(0, len(days), size=(reps, len(days)))
        for m in ("ret20", "ret60", "up_first_t60", "down_first_t60"):
            def per_day(g):
                s = g.groupby("t")[m].agg(["sum", "count"]).reindex(days, fill_value=0.0)
                return s["sum"].to_numpy(), s["count"].to_numpy()
            (se, ne), (sb, nb) = per_day(e), per_day(b)
            with np.errstate(invalid="ignore", divide="ignore"):
                d = se[pick].sum(axis=1) / ne[pick].sum(axis=1) - sb[pick].sum(axis=1) / nb[pick].sum(axis=1)
            rows.append({"event": kind, "measure": m, "event_mean": e[m].mean(), "baseline_mean": b[m].mean(),
                         "difference": e[m].mean() - b[m].mean(), "ci_low": np.nanpercentile(d, 2.5),
                         "ci_high": np.nanpercentile(d, 97.5), "days": len(days)})
    return pd.DataFrame(rows)


R_EDGES = [-np.inf, 0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.40, 0.60, np.inf]
ER_EDGES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0000001]


def table_rer_grid(ev: pd.DataFrame) -> pd.DataFrame:
    ok = ev[ev["entry_ok"] & ev["kind"].isin(list(EVENTS))].dropna(subset=["r20", "er20"]).copy()
    ok["r_bin"] = pd.cut(ok["r20"], R_EDGES, right=False, labels=False)
    ok["er_bin"] = pd.cut(ok["er20"], ER_EDGES, right=False, labels=False)
    g = ok.groupby(["kind", "r_bin", "er_bin"])
    out = g.agg(n=("ret60", "size"), median_ret60=("ret60", "median"),
                up_first=("t60", lambda s: (s == "up_first").mean()),
                down_first=("t60", lambda s: (s == "down_first").mean())).reset_index()
    return out


def table_deciles(ev: pd.DataFrame) -> pd.DataFrame:
    """Does a coordinate sort the outcomes? Deciles of each feature among one event's episodes."""
    rows = []
    ok = ev[ev["entry_ok"]]
    for kind in EVENTS:
        e = ok[ok["kind"] == kind]
        for f in ("r20", "er20", "te20", "r63", "er63", "te63"):
            v = e[f].dropna()
            if v.nunique() < 10:
                continue
            dec = pd.qcut(v.rank(method="first"), 10, labels=False) + 1
            for d, g in e.loc[v.index].groupby(dec):
                rows.append({"event": kind, "feature": f, "decile": int(d), "n": len(g), "feature_median": g[f].median(),
                             "median_ret60": g["ret60"].median(), "up_first": (g["t60"] == "up_first").mean(),
                             "down_first": (g["t60"] == "down_first").mean()})
    return pd.DataFrame(rows)


def table_er_within_r(ev: pd.DataFrame) -> pd.DataFrame:
    """ER terciles inside r terciles: what ER adds once the size of the move is held roughly fixed."""
    rows = []
    ok = ev[ev["entry_ok"]]
    for kind in EVENTS:
        e = ok[ok["kind"] == kind].dropna(subset=["r20", "er20"]).copy()
        if len(e) < 90:
            continue
        e["r_third"] = pd.qcut(e["r20"].rank(method="first"), 3, labels=["r 낮음", "r 중간", "r 높음"])
        for r_name, g in e.groupby("r_third", observed=True):
            g = g.assign(er_third=pd.qcut(g["er20"].rank(method="first"), 3, labels=["ER 낮음", "ER 중간", "ER 높음"]))
            for er_name, h in g.groupby("er_third", observed=True):
                rows.append({"event": kind, "r20": r_name, "er20": er_name, "n": len(h), "median_ret60": h["ret60"].median(),
                             "up_first": (h["t60"] == "up_first").mean(), "down_first": (h["t60"] == "down_first").mean()})
    return pd.DataFrame(rows)


WINDOW_FULL, WINDOW_ENDED = "60일 다 관찰", "60일째 종가 없음"


def table_window(ev: pd.DataFrame) -> pd.DataFrame:
    """Path measures split by whether the 60th day has a close (2026-12-22 check, same events, nothing re-measured).

    'ended60' is "no close on day 60": almost always a series that ended (the panel's delisting bar is its last
    close, so ret60 of such an event already holds the delisting return), rarely a single missing close."""
    ok = ev[ev["entry_ok"]]
    rows = []
    for (kind, window), g in ok.groupby(["kind", "window"]):
        rows.append({"kind": kind, "window": window, "n": len(g), "share_of_kind": len(g) / max((ok["kind"] == kind).sum(), 1),
                     "ret20_mean": g["ret20"].mean(), "ret60_mean": g["ret60"].mean(), "ret60_median": g["ret60"].median(),
                     "ret60_q10": g["ret60"].quantile(0.1), "ret60_q90": g["ret60"].quantile(0.9),
                     "up60_median": g["up60"].median(), "down60_median": g["down60"].median()})
    return pd.DataFrame(rows)


def write_window_summary(tables: dict, path: Path) -> None:
    w, tch, vs = tables["paths_by_window"], tables["touch_by_window"], tables["vs_baseline_complete"]
    who = lambda k: f"{k} {EVENTS[k][2]}" if k in EVENTS else f"{k[2:]} 같은 날 무작위"
    lines = ["# 60일을 다 관찰한 사건과 중간에 끝난 사건 (집계만)", "",
             "'60일째 종가 없음'은 대부분 60거래일 안에 가격 시계열이 끝난 사건입니다. 패널은 마지막 거래일 다음 날에 "
             "상장폐지 수익을 반영한 봉 하나를 두므로, 이 사건의 60일 수익률은 그 봉까지의 수익률입니다.", "",
             "| 대상 | 구분 | 건수 | 비율 | 20일 평균 | 60일 평균 | 60일 중앙 | 60일 하위 10% | 60일 상위 10% |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in w.iterrows():
        lines.append(f"| {who(r['kind'])} | {r['window']} | {int(r['n']):,} | {_share(r['share_of_kind'])} | {_pct(r['ret20_mean'])} | "
                     f"{_pct(r['ret60_mean'])} | {_pct(r['ret60_median'])} | {_pct(r['ret60_q10'])} | {_pct(r['ret60_q90'])} |")
    lines += ["", "## 무엇이 먼저 왔나", "", "| 대상 | 구분 | 기준 | 건수 | 상승 기준 먼저 | 하락 기준 먼저 | 같은 날 (순서 불명) | 둘 다 닿지 않음 | 닿은 것 중 상승 먼저 |",
              "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for _, r in tch.iterrows():
        touched = r["up_first"] + r["down_first"]
        lines.append(f"| {who(r['kind'])} | {r['window']} | {r['rule']} | {int(r['n']):,} | {_share(r['up_first'])} | {_share(r['down_first'])} | "
                     f"{_share(r['same_day'])} | {_share(r['neither'])} | {_share(r['up_first'] / touched if touched > 0 else np.nan)} |")
    lines += ["", "## 60일을 다 관찰한 사건만: 같은 날 무작위와의 차이 (날짜 단위 부트스트랩 95% 구간)", "",
              "| 사건 | 측정 | 사건 | 무작위 | 차이 | 95% 구간 |", "|---|---|---:|---:|---:|---|"]
    name = {"ret20": "20일 뒤 수익률 평균", "ret60": "60일 뒤 수익률 평균", "up_first_t60": "+20% 먼저 비율", "down_first_t60": "−10% 먼저 비율"}
    for _, r in vs.iterrows():
        lines.append(f"| {r['event']} | {name[r['measure']]} | {_pct(r['event_mean'])} | {_pct(r['baseline_mean'])} | {_pct(r['difference'], 2)}p | "
                     f"{_pct(r['ci_low'], 2)}p – {_pct(r['ci_high'], 2)}p |")
    lines += ["", "사건과 무작위 종목을 각각 '60일 다 관찰'로 좁힌 비교입니다. 끝까지 남았는지는 나중에야 아는 정보이므로 "
              "이 표는 민감도 확인용이고, 살 때 쓸 수 있는 조건이 아닙니다.", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def stage_report(out: Path, log=print) -> None:
    private, public = out / "private", out / "public"
    public.mkdir(parents=True, exist_ok=True)
    ev = pd.read_parquet(private / "events.parquet")
    raw = pd.read_parquet(private / "events_raw.parquet")
    n_days = int(ev["t"].max() - ev["t"].min() + 1)
    ev["decade"] = (pd.DatetimeIndex(ev["date"]).year // 10 * 10).astype(str) + "s"
    ev["regime"] = np.where(ev["spy_above_200"].astype(bool), "지수 200일선 위", "지수 200일선 아래")
    if "cap_rank" in ev:
        ev["size"] = pd.cut(ev["cap_rank"], [0, 500, 1500, np.inf], labels=["상위 500", "501–1500", "1501–3000"]).astype(str)
    tables = {"counts": table_counts(ev, raw, n_days), "paths": table_paths(ev), "touch": table_touch(ev),
              "touch_by_regime": table_touch(ev, "regime"), "touch_by_decade": table_touch(ev, "decade"),
              "vs_baseline": bootstrap_vs_baseline(ev), "rer_grid": table_rer_grid(ev), "deciles": table_deciles(ev),
              "er_within_r": table_er_within_r(ev)}
    if "size" in ev:
        tables["touch_by_size"] = table_touch(ev, "size")
    ev["window"] = np.where(ev["ended60"].astype(bool), WINDOW_ENDED, WINDOW_FULL)
    tables["paths_by_window"] = table_window(ev)
    tables["touch_by_window"] = table_touch(ev, "window")
    tables["vs_baseline_complete"] = bootstrap_vs_baseline(ev[~ev["ended60"].astype(bool)])
    per_year = ev[ev["kind"].isin(list(EVENTS))].assign(year=pd.DatetimeIndex(ev.loc[ev["kind"].isin(list(EVENTS)), "date"]).year)
    tables["counts_by_year"] = per_year.groupby(["kind", "year"]).size().unstack(0).fillna(0).astype(int).reset_index()
    for name, t in tables.items():
        t.to_csv(public / f"{name}.csv", index=False, encoding="utf-8-sig")
    meta = {"events": {k: {"block": v[0], "value": v[1], "name": v[2]} for k, v in EVENTS.items()}, "start": START,
            "end": END, "post": POST, "touch": TOUCH, "episode_gap": EPISODE_GAP, "seed": SEED,
            "first_event_day": str(pd.Timestamp(ev["date"].min()).date()), "last_event_day": str(pd.Timestamp(ev["date"].max()).date())}
    (public / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    write_summary(tables, meta, public / "summary.md")
    write_window_summary(tables, public / "summary_window.md")
    try:
        write_figures(ev, tables, public / "figures")
        direction_figure(public, public / "figures")
    except ImportError:  # 표와 요약은 matplotlib 없이도 나온다
        log("matplotlib이 없어 그림은 건너뜁니다.")
    log(f"집계표 {len(tables)}개, 그림, summary.md → {public}")


def _pct(x, digits=1) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:+.{digits}f}%"


def _share(x) -> str:
    return "–" if x is None or not np.isfinite(x) else f"{100 * x:.1f}%"


def write_summary(tables: dict, meta: dict, path: Path) -> None:
    c, p, tch, vs = tables["counts"], tables["paths"], tables["touch"], tables["vs_baseline"]
    lines = ["# 사건 차트북 1호 요약 (집계만, 종목 정보 없음)", "",
             f"사건일 {meta['first_event_day']} – {meta['last_event_day']}. 모든 수익률은 사건 다음 거래일 시가 기준이고 비용과 청산 규칙이 없는 경로 통계입니다. "
             "성과 검증이 아닙니다.", "", "## 사건 수와 하루 후보 수", "",
             "| 사건 | 첫날 신호 | 묶은 뒤 사건 | 묶인 비율 | 하루 평균 | 하루 중앙 | 하루 상위 10% | 하루 최대 | 다른 사건과 ±5일 겹침 | 진입가 없음 | 60일 안에 시계열 끝남 | G-2 기록(1993–2023) |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in c.iterrows():
        ov = [r[k] for k in c.columns if k.startswith("overlap_with_") and pd.notna(r[k])]
        lines.append(f"| {r['event']} {r['name']} | {r['raw_first_day_signals']:,} | {r['episodes']:,} | {_share(r['merged_share'])} | "
                     f"{r['per_day_mean']:.1f} | {r['per_day_median']:.0f} | {r['per_day_q90']:.0f} | {r['per_day_max']:.0f} | "
                     f"{_share(ov[0]) if ov else '–'} | {r['no_entry']:,} | {r['ended_within_60']:,} | {int(r['stage_g2_signals_1993_2023']):,} |")
    lines += ["", "G-2 기록은 수정주가 기준 적격 목록과 1993년 시작이라 이번 수(실제 가격 기준, 1994년 시작)와 정의가 조금 다릅니다.", "",
              "## 다음 날 시가까지의 갭, 그 뒤의 경로", "",
              "| 대상 | 측정 | 건수 | 평균 | 하위 10% | 하위 25% | 중앙 | 상위 25% | 상위 10% |", "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    label = {"gap": "갭 (사건일 종가 → 다음 날 시가)", **{f"ret{h}": f"{h}일 뒤 수익률" for h in HORIZONS},
             **{f"up{h}": f"{h}일 안 남아 있던 최대 상승" for h in HORIZONS}, **{f"down{h}": f"{h}일 안 최대 하락" for h in HORIZONS},
             "down_before_peak60": "60일 고점 전에 겪은 최대 하락"}
    for kind in [k for e in EVENTS for k in (e, f"B_{e}")]:
        who = f"{kind} {EVENTS[kind][2]}" if kind in EVENTS else f"{kind[2:]} 같은 날 무작위"
        for m, text in label.items():
            r = p[(p["kind"] == kind) & (p["measure"] == m)]
            if len(r) and np.isfinite(r.iloc[0].get("median", np.nan)):
                r = r.iloc[0]
                lines.append(f"| {who} | {text} | {int(r['n']):,} | {_pct(r['mean'])} | {_pct(r['q10'])} | {_pct(r['q25'])} | {_pct(r['median'])} | {_pct(r['q75'])} | {_pct(r['q90'])} |")
    lines += ["", "'남아 있던 최대 상승'은 사후에 본 고점입니다. 그 값에 팔 수 있었다는 뜻이 아닙니다.", "",
              "## 무엇이 먼저 왔나", "",
              "같은 날 두 기준에 모두 닿았고 그날 시가로도 순서를 알 수 없는 경우는 '같은 날 (순서 불명)'으로 따로 셉니다.", "",
              "| 대상 | 기준 | 건수 | 상승 기준 먼저 | 하락 기준 먼저 | 같은 날 (순서 불명) | 둘 다 닿지 않음 |", "|---|---|---:|---:|---:|---:|---:|"]
    for _, r in tch.iterrows():
        who = f"{r['kind']} {EVENTS[r['kind']][2]}" if r["kind"] in EVENTS else f"{r['kind'][2:]} 같은 날 무작위"
        lines.append(f"| {who} | {r['rule']} | {int(r['n']):,} | {_share(r['up_first'])} | {_share(r['down_first'])} | {_share(r['same_day'])} | {_share(r['neither'])} |")
    lines += ["", "## 같은 날 무작위 종목과의 차이 (날짜 단위 부트스트랩 95% 구간)", "",
              "| 사건 | 측정 | 사건 | 무작위 | 차이 | 95% 구간 |", "|---|---|---:|---:|---:|---|"]
    name = {"ret20": "20일 뒤 수익률 평균", "ret60": "60일 뒤 수익률 평균", "up_first_t60": "+20% 먼저 비율", "down_first_t60": "−10% 먼저 비율"}
    for _, r in vs.iterrows():
        lines.append(f"| {r['event']} | {name[r['measure']]} | {_pct(r['event_mean'])} | {_pct(r['baseline_mean'])} | {_pct(r['difference'], 2)}p | "
                     f"{_pct(r['ci_low'], 2)}p – {_pct(r['ci_high'], 2)}p |")
    lines += ["", "두 사건과 네 측정을 함께 봤으므로 구간 하나가 0을 벗어난 것만으로 결론을 내리지 않습니다.", "",
              "## 그림", "", "`figures/` 폴더: per_day.png, gap.png, ret20.png, ret60.png, touch.png, rer_map_V2.png, rer_map_V6.png, deciles_V2.png, deciles_V6.png", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


# --------------------------------------------------------------------------- figures

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    try:  # Colab has no Korean font: the notebook installs this package, which ships NanumGothic
        import koreanize_matplotlib  # noqa: F401
    except ImportError:
        from . import figures
        figures._plt()
    plt.rcParams.update({"axes.unicode_minus": False, "axes.edgecolor": NEUTRAL, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "ytick.color": MUTED, "text.color": INK, "axes.titlesize": 11,
                         "axes.titleweight": "bold", "font.size": 9, "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
                         "grid.linewidth": 0.6, "axes.axisbelow": True})
    return plt


def _save(fig, path: Path) -> None:
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def _hist_pair(ax, e: pd.Series, b: pd.Series, lo: float, hi: float, bins: int, title: str) -> None:
    edges = np.linspace(lo, hi, bins + 1)
    for s, color, name in ((b, NEUTRAL, "같은 날 무작위"), (e, BLUE, "사건")):
        v = (100 * s.dropna()).clip(lo, hi)
        if len(v):
            h, _ = np.histogram(v, bins=edges)
            ax.step(edges[:-1], 100 * h / len(v), where="post", color=color, linewidth=2, label=f"{name} (중앙 {v.median():+.1f}%)")
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_title(title, loc="left")
    ax.set_xlabel("수익률 % (양 끝은 그 밖의 값을 모은 칸)")
    ax.set_ylabel("비율 %")
    ax.legend(frameon=False, loc="upper right")


def write_figures(ev: pd.DataFrame, tables: dict, folder: Path) -> None:
    plt = _plt()
    from matplotlib.colors import LinearSegmentedColormap
    ok = ev[ev["entry_ok"]]
    kinds = list(EVENTS)

    fig, axes = plt.subplots(1, len(kinds), figsize=(5.2 * len(kinds), 3.6), squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        e = ev[ev["kind"] == kind]
        per_day = e.groupby("t").size().reindex(range(int(ev["t"].min()), int(ev["t"].max()) + 1), fill_value=0)
        top = max(int(per_day.quantile(0.99)), 5)
        ax.hist(per_day.clip(upper=top), bins=np.arange(-0.5, top + 1.5), color=BLUE, edgecolor=SURFACE, linewidth=0.6)
        ax.set_title(f"{kind} {EVENTS[kind][2]}: 하루 사건 수 (중앙 {per_day.median():.0f}, 평균 {per_day.mean():.1f})", loc="left")
        ax.set_xlabel("하루에 나온 사건 수 (오른쪽 끝은 그 이상)")
        ax.set_ylabel("거래일 수")
    _save(fig, folder / "per_day.png")

    for name, col, lo, hi, bins, text in (("gap", "gap", -10, 15, 50, "사건일 종가 → 다음 날 시가 갭"),
                                          ("ret20", "ret20", -50, 80, 52, "다음 날 시가 기준 20일 뒤 수익률"),
                                          ("ret60", "ret60", -70, 120, 57, "다음 날 시가 기준 60일 뒤 수익률")):
        fig, axes = plt.subplots(1, len(kinds), figsize=(5.6 * len(kinds), 3.8), squeeze=False)
        for ax, kind in zip(axes[0], kinds):
            _hist_pair(ax, ok.loc[ok["kind"] == kind, col], ok.loc[ok["kind"] == f"B_{kind}", col], lo, hi, bins,
                       f"{kind} {EVENTS[kind][2]}: {text}")
        _save(fig, folder / f"{name}.png")

    tch = tables["touch"]
    colors = {"up_first": BLUE, "down_first": ORANGE, "same_day": INK, "neither": GRID}
    rules = list(dict.fromkeys(tch["rule"]))
    fig, axes = plt.subplots(len(rules), 1, figsize=(9.5, 1.1 + 1.5 * len(rules) * 1.2), squeeze=False)
    for ax, rule in zip(axes[:, 0], rules):
        sub = tch[tch["rule"] == rule].set_index("kind").reindex([k for e in kinds for k in (e, f"B_{e}")]).dropna(how="all")
        names = [f"{k} {EVENTS[k][2]}" if k in EVENTS else f"{k[2:]} 같은 날 무작위" for k in sub.index]
        left = np.zeros(len(sub))
        for cls in CLASSES:
            w = 100 * sub[cls].to_numpy(dtype=float)
            ax.barh(names, w, left=left, color=colors[cls], edgecolor=SURFACE, linewidth=2, height=0.62, label=CLASS_KO[cls])
            for y, (x0, wi) in enumerate(zip(left, w)):
                if wi >= 4:
                    ax.text(x0 + wi / 2, y, f"{wi:.0f}%", ha="center", va="center", fontsize=8.5,
                            color=SURFACE if cls in ("up_first", "same_day") else INK)
            left += w
        ax.set_xlim(0, 100)
        ax.invert_yaxis()
        ax.grid(False)
        ax.set_title(f"무엇이 먼저 왔나: {rule}", loc="left")
        ax.set_xlabel("비율 %")
    axes[0, 0].legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(0, 1.18), fontsize=8.5)
    fig.tight_layout()
    _save(fig, folder / "touch.png")

    diverging = LinearSegmentedColormap.from_list("bo", [ORANGE, "#ececec", BLUE])
    sequential = LinearSegmentedColormap.from_list("b", ["#eaf2fc", BLUE, "#0f3f7a"])
    grid = tables["rer_grid"]
    r_lab = ["< 0", "0–5", "5–10", "10–15", "15–20", "20–30", "30–40", "40–60", "≥ 60"]
    er_lab = ["0–.1", ".1–.2", ".2–.3", ".3–.4", ".4–.5", ".5–.6", ".6–.8", ".8–1"]
    rng = np.random.default_rng(SEED)
    for kind in kinds:
        g = grid[grid["kind"] == kind]
        e = ok[ok["kind"] == kind].dropna(subset=["r20", "er20", "ret60"])
        fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))
        for ax, col, cmap, title, fmt, sym in ((axes[0], "median_ret60", diverging, "60일 뒤 수익률 중앙값 (%)", "{:+.0f}", True),
                                               (axes[1], "up_first", sequential, "+20%가 -10%보다 먼저 온 비율 (%)", "{:.0f}", False)):
            m = np.full((len(er_lab), len(r_lab)), np.nan)
            for _, row in g.iterrows():
                if row["n"] >= MIN_CELL:
                    m[int(row["er_bin"]), int(row["r_bin"])] = 100 * row[col]
            lim = np.nanmax(np.abs(m)) if np.isfinite(m).any() else 1.0
            im = ax.imshow(m, origin="lower", aspect="auto", cmap=cmap, vmin=-lim if sym else 0, vmax=lim)
            for (yy, xx), val in np.ndenumerate(m):
                if np.isfinite(val):
                    strong = abs(val) > 0.6 * lim
                    ax.text(xx, yy, fmt.format(val), ha="center", va="center", fontsize=8, color=SURFACE if strong else INK)
            ax.set_xticks(range(len(r_lab)), r_lab)
            ax.set_yticks(range(len(er_lab)), er_lab)
            ax.set_xlabel("사건일의 20일 수익률 r20 (%)")
            ax.set_ylabel("사건일의 효율 비율 ER20")
            ax.set_title(title + f" · {MIN_CELL}건 미만 칸은 비움", loc="left")
            ax.grid(False)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
        ax = axes[2]
        if len(e) >= 20:
            lo_cut, hi_cut = e["ret60"].quantile([0.1, 0.9])
            for sel, color, name in ((e[e["ret60"] <= lo_cut], ORANGE, "60일 결과 하위 10%"), (e[e["ret60"] >= hi_cut], BLUE, "60일 결과 상위 10%")):
                s = sel.iloc[rng.permutation(len(sel))[:1500]]
                ax.scatter(100 * s["r20"].clip(-0.3, 1.0), s["er20"], s=9, color=color, alpha=0.35, linewidths=0, label=name)
            ax.legend(frameon=False, loc="upper right", markerscale=2)
        ax.set_xlabel("사건일의 20일 수익률 r20 (%, -30과 100에서 자름)")
        ax.set_ylabel("사건일의 효율 비율 ER20")
        ax.set_title("결과 상위 10%와 하위 10%가 사건일에 있던 자리", loc="left")
        fig.suptitle(f"{kind} {EVENTS[kind][2]}: r–ER 지도 (TE20 = r20 × ER20, 오른쪽 위일수록 큼)", x=0.01, ha="left", fontsize=12, fontweight="bold")
        fig.tight_layout()
        _save(fig, folder / f"rer_map_{kind}.png")

    dec = tables["deciles"]
    feat = [("r20", "수익률 r20", BLUE), ("er20", "효율 ER20", ORANGE), ("te20", "TE20", AQUA), ("te63", "TE63", YELLOW)]
    for kind in kinds:
        d = dec[dec["event"] == kind] if len(dec) else dec
        base = ok[ok["kind"] == f"B_{kind}"]
        fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.2))
        for ax, col, cls, title in ((axes[0], "up_first", "up_first", "+20%가 먼저 온 비율"), (axes[1], "down_first", "down_first", "-10%가 먼저 온 비율")):
            for f, name, color in feat:
                s = d[d["feature"] == f].sort_values("decile") if len(d) else d
                if len(s):
                    ax.plot(s["decile"], 100 * s[col], color=color, linewidth=2, marker="o", markersize=4)
                    ax.annotate(name, (10, 100 * s[col].iloc[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5)
            if len(base):
                y = 100 * (base["t60"] == cls).mean()
                ax.axhline(y, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
                ax.annotate("같은 날 무작위", (5.5, y), xytext=(0, -11), ha="center", textcoords="offset points", fontsize=8, color=MUTED)
            ax.set_xticks(range(1, 11))
            ax.set_xlim(0.7, 11.6)
            ax.set_xlabel("사건일 값의 십분위 (1 = 가장 낮음, 10 = 가장 높음)")
            ax.set_ylabel("비율 %")
            ax.set_title(f"{kind} {EVENTS[kind][2]}: {title} (60일)", loc="left")
        fig.tight_layout()
        _save(fig, folder / f"deciles_{kind}.png")


def direction_figure(public: Path, folder: Path) -> None:
    """Of the events that reached either level (t60), the share that reached the upper one first, by decile of
    each event-day coordinate. Reads the public tables only, so it can be redrawn from the committed copies.
    A path with no drift gives lower/(upper + lower) = 1/3 for +20% / -10%, drawn as the reference."""
    plt = _plt()
    dec = pd.read_csv(public / "deciles.csv", encoding="utf-8-sig")
    touch = pd.read_csv(public / "touch.csv", encoding="utf-8-sig")
    up, down = TOUCH["t60"][1], -TOUCH["t60"][2]
    feat = [("r20", "수익률 r20", BLUE), ("er20", "효율 ER20", ORANGE), ("te20", "TE20", AQUA), ("te63", "TE63", YELLOW)]
    kinds = list(EVENTS)
    fig, axes = plt.subplots(1, len(kinds), figsize=(6.2 * len(kinds), 4.0), squeeze=False)
    for ax, kind in zip(axes[0], kinds):
        d = dec[dec["event"] == kind]
        for f, name, color in feat:
            s = d[d["feature"] == f].sort_values("decile")
            if len(s):
                ax.plot(s["decile"], 100 * s["up_first"] / (s["up_first"] + s["down_first"]), color=color, linewidth=2,
                        marker="o", markersize=4, label=name)
        ax.axhline(100 * down / (up + down), color=INK, linewidth=1, linestyle=(0, (4, 3)), label="흐름 없는 경로 (1/3)")
        b = touch[(touch["kind"] == f"B_{kind}") & touch["rule"].str.contains("60")]
        if len(b):
            y = 100 * float(b["up_first"].iloc[0] / (b["up_first"].iloc[0] + b["down_first"].iloc[0]))
            ax.axhline(y, color=NEUTRAL, linewidth=1.6, label=f"같은 날 무작위 ({y:.1f}%)")
        ax.set_ylim(0, 50)
        ax.set_xticks(range(1, 11))
        ax.set_xlabel("사건일 값의 십분위 (1 = 가장 낮음, 10 = 가장 높음)")
        ax.set_ylabel("기준에 닿은 사건 중 +20%가 먼저인 비율 %")
        ax.set_title(f"{kind} {EVENTS[kind][2]}: 방향 (닿은 사건 중 상승 기준이 먼저, 60일)", loc="left")
        ax.legend(frameon=False, loc="lower right", ncol=2, fontsize=8.5)
    fig.tight_layout()
    _save(fig, folder / "direction.png")


# --------------------------------------------------------------------------- cards

def pick_cards(ev: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """Per event: N_RANDOM at random, N_PAIRS from the top 10% of the 60-day result, each paired with the
    bottom-10% episode that looked most alike on the event day (r20, ER20; year within one, same size third
    when possible). Card ids are a shuffle, so an id says nothing about the group."""
    rng = np.random.default_rng(seed)
    rows = []
    for kind in EVENTS:
        e = ev[(ev["kind"] == kind) & ev["entry_ok"]].dropna(subset=["r20", "er20", "ret60"]).reset_index(drop=True)
        if len(e) < 4 * N_PAIRS:
            continue
        e["year"] = pd.DatetimeIndex(e["date"]).year
        e["third"] = pd.cut(e["cap_rank"], [0, 500, 1500, np.inf], labels=False) if "cap_rank" in e else 0
        lo_cut, hi_cut = e["ret60"].quantile([0.1, 0.9])
        top, bottom = e[e["ret60"] >= hi_cut], e[e["ret60"] <= lo_cut]
        z = lambda s, col: (s[col] - e[col].mean()) / (e[col].std() or 1.0)
        used: set[int] = set()
        pair = 0
        for i in rng.permutation(top.index.to_numpy()):
            if pair == N_PAIRS:
                break
            a = e.loc[i]
            cand = bottom[~bottom.index.isin(used) & (bottom["symbol"] != a["symbol"])]
            for strict in (cand[((cand["year"] - a["year"]).abs() <= 1) & (cand["third"] == a["third"])],
                           cand[(cand["year"] - a["year"]).abs() <= 1], cand):
                if len(strict):
                    cand = strict
                    break
            if not len(cand):
                continue
            dist = (z(cand, "r20") - (a["r20"] - e["r20"].mean()) / (e["r20"].std() or 1.0)) ** 2 \
                + (z(cand, "er20") - (a["er20"] - e["er20"].mean()) / (e["er20"].std() or 1.0)) ** 2
            j = dist.idxmin()
            used.add(j)
            pair += 1
            rows.append({**e.loc[i].to_dict(), "group": "top", "pair": pair})
            rows.append({**e.loc[j].to_dict(), "group": "bottom", "pair": pair})
        taken = {(r["symbol"], r["t"]) for r in rows if r["kind"] == kind}
        rest = e[[(s, t) not in taken for s, t in zip(e["symbol"], e["t"])]]
        for i in rng.permutation(rest.index.to_numpy())[:N_RANDOM]:
            rows.append({**rest.loc[i].to_dict(), "group": "random", "pair": 0})
    cards = pd.DataFrame(rows)
    if len(cards):
        cards["card"] = rng.permutation(len(cards)) + 1
    return cards


def card_window(tables: dict, sym: str, t: int) -> dict:
    """The two halves of a card, kept apart: `past` ends at day t, `future` starts at t + 1.
    Prices are indexed to 100 at the close of day t, volume to its own 50-day average before t."""
    lo = max(t - PRE, 0)
    c = tables["close"][sym]
    base = float(c.iloc[t])
    vol = tables["volume"][sym]
    vbase = float(vol.iloc[max(t - 50, 0):t].mean()) or np.nan

    def cut(a: int, b: int, offset: int) -> dict:
        d = {f: (tables[f][sym].iloc[a:b].to_numpy(dtype=float) / base * 100.0) for f in ("open", "high", "low", "close")}
        d["volume"] = vol.iloc[a:b].to_numpy(dtype=float) / vbase
        d["x"] = np.arange(a, b) - t
        for n in TE_WINDOWS:
            r, er, te = trend_energy(c.iloc[max(a - n - 1, 0):b].to_frame(), n)
            d[f"te{n}"], d[f"er{n}"] = te.iloc[-(b - a):, 0].to_numpy(), er.iloc[-(b - a):, 0].to_numpy()
        return d

    return {"past": cut(lo, t + 1, 0), "future": cut(t + 1, min(t + 1 + POST, len(c)), 0)}


def _candles(ax, d: dict) -> None:
    x, o, h, l, c = d["x"], d["open"], d["high"], d["low"], d["close"]
    ok = np.isfinite(o) & np.isfinite(c)
    ax.vlines(x[ok], np.fmin(l, np.fmin(o, c))[ok], np.fmax(h, np.fmax(o, c))[ok], color=INK, linewidth=0.7)
    up = ok & (c >= o)
    dn = ok & (c < o)
    ax.bar(x[up], (c - o)[up], bottom=o[up], width=0.62, color=SURFACE, edgecolor=INK, linewidth=0.7)
    ax.bar(x[dn], (o - c)[dn], bottom=c[dn], width=0.62, color=INK, edgecolor=INK, linewidth=0.7)


def draw_card(axes, win: dict, row: dict, blind: bool) -> None:
    """Four stacked panels. Blind: only win['past'] is touched, the x range ends at day 0, every axis range
    comes from past values, and the header carries values known at the close of day 0 and no name or date."""
    past = win["past"]
    parts = [past] if blind else [past, win["future"]]
    ax_p, ax_v, ax_te, ax_er = axes
    x_hi = 1.5 if blind else POST + 1.5
    for d in parts:
        _candles(ax_p, d)
        ax_v.bar(d["x"], d["volume"], width=0.62, color=NEUTRAL)
    line = {k: np.concatenate([d[k] for d in parts]) for k in ("x", "te20", "te63", "er20")}
    ax_te.plot(line["x"], line["te20"], color=BLUE, linewidth=1.6)
    ax_te.plot(line["x"], line["te63"], color=ORANGE, linewidth=1.6)
    ax_er.plot(line["x"], line["er20"], color=AQUA, linewidth=1.6)
    for ax in axes:
        ax.axvline(0, color=MUTED, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.set_xlim(-PRE - 1.5, x_hi)
        if not blind:
            ax.axvspan(0.5, POST + 1.5, color="#f4f4f4", zorder=0)
    if not blind and len(win["future"]["x"]) and np.isfinite(win["future"]["open"][0]):
        entry = win["future"]["open"][0]
        hz, up, down = TOUCH["t60"]
        ax_p.plot([1, POST], [entry * (1 + up)] * 2, color=BLUE, linewidth=1, linestyle=(0, (2, 2)))
        ax_p.plot([1, POST], [entry * (1 + down)] * 2, color=ORANGE, linewidth=1, linestyle=(0, (2, 2)))
        ax_p.plot([1], [entry], marker=">", markersize=6, color=INK)
        ax_p.annotate(f"+{up:.0%}", (POST, entry * (1 + up)), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5, color=MUTED)
        ax_p.annotate(f"{down:.0%}", (POST, entry * (1 + down)), xytext=(3, 0), textcoords="offset points", va="center", fontsize=7.5, color=MUTED)
    ax_p.set_ylabel("가격 (사건일 종가 = 100)")
    ax_v.set_ylabel("거래량 (직전 50일 평균 = 1)")
    ax_te.set_ylabel("TE")
    ax_er.set_ylabel("ER20")
    ax_er.set_ylim(-0.03, 1.03)
    ax_er.set_xlabel("거래일 (0 = 사건일)")
    ends = {k: (line["x"][np.isfinite(line[k])][-1], float(line[k][np.isfinite(line[k])][-1]))
            for k in ("te20", "te63") if np.isfinite(line[k]).any()}
    upper = max(ends, key=lambda k: ends[k][1]) if ends else None
    for k, name, color in (("te20", "TE20", BLUE), ("te63", "TE63", ORANGE)):  # label at the last drawn point
        if k in ends:
            ax_te.annotate(name, ends[k], xytext=(4, 1 if k == upper else -1), textcoords="offset points",
                           va="bottom" if k == upper else "top", fontsize=7.5, color=color)
    size = {0: "시총 상위 500", 1: "시총 501–1500", 2: "시총 1501–3000"}.get(
        int(np.digitize(row.get("cap_rank", np.nan), [500.5, 1500.5])) if np.isfinite(row.get("cap_rank", np.nan)) else -1, "시총 순위 없음")
    known = (f"사건일까지: r20 {_pct(row['r20'], 0)} · r63 {_pct(row['r63'], 0)} · ER20 {row['er20']:.2f} · ER63 {row['er63']:.2f} · "
             f"TE20 {row['te20']:.3f} · TE63 {row['te63']:.3f}\n52주 고가까지 {_pct(row['dist_high252'], 0)} · 거래량 평소의 {row['rel_volume']:.1f}배 · "
             f"{size} · 지수 200일선 {'위' if row['spy_above_200'] else '아래'}")
    head = f"카드 {int(row['card']):02d} · {row['kind']} {EVENTS[row['kind']][2]}"
    if not blind:
        group = {"random": "무작위", "top": f"결과 상위 10% (짝 {int(row['pair'])})", "bottom": f"결과 하위 10% (짝 {int(row['pair'])})"}[row["group"]]
        head += f" · {row.get('name') or row['symbol']} · {pd.Timestamp(row['date']).date()} · {group}"
        known += (f"\n그 뒤(다음 날 시가 기준): 갭 {_pct(row['gap'])} · 60일 뒤 {_pct(row['ret60'], 0)} · 남아 있던 최대 상승 {_pct(row['up60'], 0)} "
                  f"({int(row['peak_day60'])}일째) · 최대 하락 {_pct(row['down60'], 0)} · {CLASS_KO.get(row['t60'], row['t60'])}"
                  + (" · 60일 안에 시계열 끝남" if row["ended60"] else ""))
    ax_p.set_title(head + "\n" + known, loc="left", fontsize=8.5, fontweight="normal")


def render_book(cards: pd.DataFrame, panel_dir: Path, path: Path, blind: bool, png_dir: Path | None = None) -> None:
    plt = _plt()
    from matplotlib.backends.backend_pdf import PdfPages
    tables = read_fields(panel_dir, sorted(cards["symbol"].unique()))
    order = cards.sort_values("card") if blind else cards.sort_values(["kind", "group", "pair", "card"],
                                                                      key=lambda s: s.map({"top": 0, "bottom": 1, "random": 2}) if s.name == "group" else s)
    if not blind:  # a pair shares a page: top on the left, its look-alike from the bottom on the right
        order = pd.concat([order[order["group"] != "random"].sort_values(["kind", "pair", "group"], ascending=[True, True, False]),
                           order[order["group"] == "random"]])
    rows = [r for _, r in order.iterrows()]
    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(path) as pdf:
        for i in range(0, len(rows), 2):
            fig, axes = plt.subplots(4, 2, figsize=(16, 9.6), sharex="col", gridspec_kw={"height_ratios": [3.2, 1, 1.2, 1]}, squeeze=False)
            for j in range(2):
                if i + j >= len(rows):
                    for ax in axes[:, j]:
                        ax.set_visible(False)
                    continue
                row = rows[i + j].to_dict()
                draw_card(axes[:, j], card_window(tables, row["symbol"], int(row["t"])), row, blind)
            fig.tight_layout()
            pdf.savefig(fig, dpi=110)
            if png_dir is not None:
                png_dir.mkdir(parents=True, exist_ok=True)
                fig.savefig(png_dir / f"page_{i // 2 + 1:02d}.png", dpi=90)
            plt.close(fig)


def stage_cards(panel_dir: Path, out: Path, log=print) -> None:
    private = out / "private"
    ev = pd.read_parquet(private / "events.parquet")
    cards = pick_cards(ev)
    info = panel_dir / "info.csv"
    if info.exists() and len(cards):
        names = pd.read_csv(info, dtype=str).set_index("symbol")["name"]
        cards["name"] = cards["symbol"].map(names).fillna("")
    cards.to_csv(private / "cards_key.csv", index=False, encoding="utf-8-sig")
    if not len(cards):
        log("카드를 고를 사건이 부족합니다.")
        return
    render_book(cards, panel_dir, private / "chartbook_blind.pdf", blind=True, png_dir=private / "blind_png")
    render_book(cards, panel_dir, private / "chartbook_revealed.pdf", blind=False, png_dir=private / "revealed_png")
    log(f"카드 {len(cards)}장 → {private / 'chartbook_blind.pdf'}, {private / 'chartbook_revealed.pdf'}")


# --------------------------------------------------------------------------- dry run, cli

def synthetic_panel(folder: Path, n_days: int = 1400, n_sym: int = 60, seed: int = 7, end: str = "2023-12-29") -> Path:
    """A small random-walk panel in the saved-panel layout (pipeline check only)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=end, periods=n_days)
    syms = [str(10000 + i) for i in range(n_sym)] + [BENCHMARK]
    vol = rng.uniform(0.012, 0.04, size=len(syms))
    ret = rng.standard_t(4, size=(n_days, len(syms))) * vol * 0.7 + 0.0004
    quiet = rng.random((n_days, len(syms))) < 0.15
    ret = np.where(np.maximum.accumulate(quiet, axis=0) & (rng.random((n_days, len(syms))) < 0.5), ret * 0.25, ret)
    close = 30 * np.exp(np.cumsum(ret, axis=0))
    open_ = np.vstack([close[:1], close[:-1]]) * (1 + rng.normal(0, 0.006, size=close.shape))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.008, size=close.shape)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.008, size=close.shape)))
    volume = rng.lognormal(13, 0.6, size=close.shape) * (1 + 8 * np.abs(ret))
    close[-200:, 3] = open_[-200:, 3] = high[-200:, 3] = low[-200:, 3] = np.nan  # a series that ends early
    folder.mkdir(parents=True, exist_ok=True)
    for name, a in (("open", open_), ("high", high), ("low", low), ("close", close), ("volume", volume)):
        pd.DataFrame(a, index=dates, columns=syms).to_parquet(folder / f"{name}.parquet")
    rank = pd.DataFrame(np.tile(np.arange(1, len(syms) + 1) * 45.0, (n_days, 1)), index=dates, columns=syms)
    rank.to_parquet(folder / "extra_cap_rank.parquet")
    el = pd.DataFrame(np.isfinite(close), index=dates, columns=syms)
    el[BENCHMARK] = False
    el.to_parquet(folder / "eligible_daily.parquet")
    pd.DataFrame({"symbol": syms, "name": [f"SYN{i:02d}" for i in range(len(syms))]}).to_csv(folder / "info.csv", index=False)
    return folder


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="사건 차트북 1호 (관찰용, 전략·성과 검증 아님)")
    ap.add_argument("--panel", help="패널 폴더 (lab_crsp/panel_daily3000)")
    ap.add_argument("--eligible", help="실제 가격 기준 eligible_daily.parquet")
    ap.add_argument("--out", required=True, help="결과 폴더 (드라이브 lab_crsp/chartbook_01)")
    ap.add_argument("--stage", default="detect,measure,report,cards")
    ap.add_argument("--dry", action="store_true", help="가짜 패널로 파이프라인만 점검")
    a = ap.parse_args(argv)
    out = Path(a.out)
    global START, MIN_CELL
    registered = (START, MIN_CELL)
    if a.dry:  # 가짜 패널은 5년 남짓이라 시작일과 칸 최소 건수만 줄인다
        panel_dir = synthetic_panel(out / "_synthetic")
        eligible, START, MIN_CELL = panel_dir / "eligible_daily.parquet", "2019-01-01", 3
    else:
        if set(a.stage.split(",")) == {"report"}:  # 집계만 다시: 저장된 사건 표만 읽는다
            panel_dir = eligible = None
        elif not a.panel or not a.eligible:
            ap.error("--panel과 --eligible이 필요합니다 (--dry나 --stage report가 아니면).")
        else:
            panel_dir, eligible = Path(a.panel), Path(a.eligible)
    try:
        for stage in a.stage.split(","):
            t0 = time.time()
            if stage == "detect":
                stage_detect(panel_dir, eligible, out)
            elif stage == "measure":
                stage_measure(panel_dir, eligible, out)
            elif stage == "report":
                stage_report(out)
            elif stage == "cards":
                stage_cards(panel_dir, out)
            else:
                ap.error(f"모르는 단계: {stage}")
            print(f"[{stage}] 끝 ({time.time() - t0:.0f}s)", flush=True)
    finally:
        START, MIN_CELL = registered


if __name__ == "__main__":
    main()
