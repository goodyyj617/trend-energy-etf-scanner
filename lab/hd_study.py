"""H-D first experiment (redesign round 1): the runner around lab/hd_core.py.

Spec: Drive 「투자 연구 협업」 Claude 설계안 R5 §2·§4 + R6 A, fixed before any return was seen. Nothing here may be
changed after the results are read. CRSP data never leaves the user's Drive: run this in Colab.

Stages (--stage, comma separated, default all in this order):
  sic      point-in-time 2-digit SICCD for the panel's stocks, from the raw CRSP files (--src)
  signals  D, M and the matching / overlap features at every month end (no future returns are read)
  overlap  the pre-return gate (|mean monthly Spearman| of D with six older features on the pool, limit 0.70)
  run      1,000 matched control paths, the accounts at cost × 1 / 1.5 / 2, the grade   (refused if the gate failed)
  report   figures of the aggregated results (needs matplotlib)

Outputs in --out. `publish/` holds aggregated results only (safe to commit); everything else stays on Drive.
--dry runs the whole pipeline on a small synthetic panel (no CRSP), for tests.

Not in this runner (reported-only items of the spec, said so in the memo): the two sensitivities (weak days 33 %,
126-day window: the minimum number of valid days for that window was never fixed) and the 2024 reference line.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import hd_core as H

EVAL_START, EVAL_END = "1994-01", "2023-12"
COST_MULTS = (1.0, 1.5, 2.0)  # graded at × 1 and × 1.5, × 2 reported
ALL_MULTS = (0.0,) + COST_MULTS  # × 0 = before costs, reported only (the two sides turn over differently)
OVERLAP_FEATURES = {"beta63": "SPY 대비 63일 베타", "ivol63": "63일 고유 변동성", "downside": "6개월 하방 변동성",
                    "dd52": "52주 고점 대비 하락폭", "beta252": "252일 베타", "M": "잔차 모멘텀 M"}
OVERLAP_MIN_NAMES = 50
BOOT_DRAWS, BOOT_BLOCK = 10_000, 12
_G: dict = {}


def _write(df: pd.DataFrame, path: Path) -> None:
    try:
        df.to_parquet(path)
    except ImportError:  # no parquet engine (tests): same name, pickled
        df.to_pickle(path)


def _read(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path)
    except (ImportError, ValueError, OSError):
        return pd.read_pickle(path)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# --------------------------------------------------------------------------- inputs
def dry_inputs(seed: int = 7, n: int = 330, years: int = 7, endings: bool = True) -> dict:
    """A small synthetic panel: 11 industries of 30 stocks, a market and an industry factor, a few gaps."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("1991-01-02", periods=252 * years)
    T = len(dates)
    sic = np.repeat(np.arange(10, 21) * 1, n // 11)[None, :].repeat(T, 0).astype(np.int16)
    mkt = rng.normal(0.0004, 0.01, T)
    ind = rng.normal(0, 0.008, (T, 11))
    beta = rng.uniform(0.6, 1.4, n)
    r = beta[None, :] * mkt[:, None] + ind[:, np.repeat(np.arange(11), n // 11)] + rng.normal(0, 0.02, (T, n))
    close = 20.0 * np.cumprod(1.0 + r, axis=0)
    open_ = np.vstack([close[:1], close[:-1]]) * (1.0 + rng.normal(0, 0.003, (T, n)))
    gap = rng.random((T, n)) < 0.002
    open_[gap] = np.nan
    vol = np.where(rng.random((T, n)) < 0.003, 0.0, 1e5)
    elig = np.ones((T, n), bool)
    elig[:200] = False
    elig[:, :5] &= (np.arange(T) % 500 < 400)[:, None]
    me = np.flatnonzero(dates.month[1:] != dates.month[:-1])
    for j in range(8, n if endings else 0, 23):  # delistings (some on a month's last day) and late listings
        end = int(rng.integers(700, T - 1))
        if j % 2:
            end = int(me[(end // 21) % len(me)])
        close[end + 1:, j] = np.nan
        open_[end + 1:, j] = np.nan
        elig[end + 1:, j] = False
    for j in range(15, n if endings else 0, 31):
        start = int(rng.integers(100, 900))
        close[:start, j] = np.nan
        open_[:start, j] = np.nan
        elig[:start + 200, j] = False
    spy = 100.0 * np.cumprod(1.0 + mkt)
    cap = close * rng.uniform(50, 500, n)[None, :]
    return {"dates": dates, "permno": np.arange(10001, 10001 + n), "open": open_.astype(np.float32),
            "close": close.astype(np.float32), "traded": vol > 0, "elig": elig, "sic2": sic,
            "cap": cap.astype(np.float32), "dv": (close * vol).astype(np.float32), "spy": spy,
            "cash": np.full(T, 0.03 / 252), "cost": None}


def _table(path: Path, index, columns, dtype=np.float32) -> np.ndarray:
    df = pd.read_parquet(path)
    return df.reindex(index=index, columns=columns).to_numpy(dtype=dtype)


def crsp_inputs(a) -> dict:
    """Arrays from the Drive panel (columns re-ordered by PERMNO so that 'lower column' = 'lower PERMNO')."""
    from .data import BENCHMARK, download_panel
    pdir = Path(a.panel)
    close_df = pd.read_parquet(pdir / "close.parquet")
    dates = pd.DatetimeIndex(close_df.index)
    all_cols = list(close_df.columns)
    stocks = sorted((c for c in all_cols if c != BENCHMARK), key=int)
    spy = close_df[BENCHMARK].to_numpy(dtype=float)
    close = close_df[stocks].to_numpy(dtype=np.float32)
    del close_df
    log(f"패널 {dates[0].date()} – {dates[-1].date()}, {len(stocks):,}종목")
    open_ = _table(pdir / "open.parquet", dates, stocks)
    cap = _table(pdir / "extra_cap.parquet", dates, stocks)
    if (pdir / "extra_raw_close.parquet").exists():
        rc = _table(pdir / "extra_raw_close.parquet", dates, stocks)
        rv = _table(pdir / "extra_raw_volume.parquet", dates, stocks)
        traded = np.nan_to_num(rv) > 0
        dv = np.nan_to_num(rc * rv).astype(np.float32)
        del rc, rv
    else:
        raise FileNotFoundError("extra_raw_close.parquet가 없습니다. 실제 가격 기준 패널이 필요합니다(DECISIONS 98).")
    ef = Path(a.eligible)
    if not ef.exists():
        raise FileNotFoundError(f"실제 가격 기준 일별 적격 목록이 없습니다: {ef}")
    elig = pd.read_parquet(ef).reindex(index=dates, columns=stocks, fill_value=False).to_numpy(dtype=bool)
    sic2 = None
    sf = Path(a.out) / "sic2.parquet"
    if sf.exists():
        sic2 = pd.read_parquet(sf).reindex(index=dates, columns=stocks, fill_value=-1).to_numpy(dtype=np.int16)
    ref, _ = download_panel([BENCHMARK], str(dates[-1].date()))
    cash = ref.cash.reindex(dates).ffill().fillna(0.0).to_numpy(dtype=float)
    cost = None
    if a.cost:
        cdir = Path(a.cost)
        code = np.load(cdir / "codes.npy", mmap_mode="r")
        if code.shape != (len(dates), len(all_cols)):
            raise ValueError(f"비용표 코드 크기 {code.shape}가 패널 {(len(dates), len(all_cols))}과 다릅니다.")
        cost = {"code": code, "yi": np.load(cdir / "years.npy"), "tab": np.load(cdir / "tab_T1.npy"),
                "col": np.array([all_cols.index(s) for s in stocks])}
    return {"dates": dates, "permno": np.array([int(s) for s in stocks]), "open": open_, "close": close, "traded": traded,
            "elig": elig, "sic2": sic2, "cap": cap, "dv": dv, "spy": spy, "cash": cash, "cost": cost}


def inputs(a) -> dict:
    return dry_inputs() if a.dry else crsp_inputs(a)


# --------------------------------------------------------------------------- stage: sic
def stage_sic(a) -> None:
    out = Path(a.out) / "sic2.parquet"
    if a.dry or out.exists():
        return
    from . import crsp
    close = pd.read_parquet(Path(a.panel) / "close.parquet", columns=None)
    dates, symbols = pd.DatetimeIndex(close.index), [c for c in close.columns if c != "SPY"]
    del close
    meta = json.loads((Path(a.panel) / "meta.json").read_text(encoding="utf-8"))
    files = [Path(a.src) / f for f in meta["files"]] if meta.get("files") else crsp.source_files(Path(a.src))
    parts = []
    for f in files:
        df = crsp.read_block(f, set(symbols), columns=["PERMNO", "date", "SHRCD", "EXCHCD", "SICCD"])
        s = pd.to_numeric(df["SICCD"], errors="coerce")
        df = df.assign(sic2=np.where(s > 0, s // 100, -1).astype(np.int16))[["PERMNO", "date", "sic2"]]
        parts.append(df[df["date"].isin(dates)])
        log(f"  {f.name}: {len(df):,}행")
    long = pd.concat(parts, ignore_index=True).drop_duplicates(["date", "PERMNO"], keep="last")
    wide = long.pivot(index="date", columns="PERMNO", values="sic2").reindex(index=dates, columns=symbols)
    wide = wide.fillna(-1).astype(np.int16)
    wide.to_parquet(out)
    v = wide.to_numpy()
    changed = int(((v[1:] != v[:-1]) & (v[1:] >= 0) & (v[:-1] >= 0)).sum())
    log(f"시점별 SIC 저장: 업종 있는 칸 {float((v >= 0).mean()):.1%}, 업종이 바뀐 횟수 {changed:,}")


# --------------------------------------------------------------------------- stage: signals
def month_table(dates: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Month id of every row, the last row of every month, the month labels."""
    key = dates.year * 12 + dates.month
    mid = (key - key[0]).to_numpy()
    last = np.array([np.flatnonzero(mid == m)[-1] for m in range(mid[-1] + 1)])
    labels = [f"{(key[0] + m - 1) // 12}-{(key[0] + m - 1) % 12 + 1:02d}" for m in range(mid[-1] + 1)]
    return mid, last, labels


def daily_factors(X: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Daily return, the equal-weight market of the eligible and each stock's industry return excluding itself."""
    close = X["close"]
    T, N = close.shape
    ret = np.full((T, N), np.nan, np.float32)
    with np.errstate(all="ignore"):
        ret[1:] = close[1:] / close[:-1] - 1.0
    fin = np.isfinite(ret)
    base = X["elig"] & fin
    mkt = np.full(T, np.nan)
    peer = np.full((T, N), np.nan, np.float32)
    for a in range(0, T, 256):
        b = min(a + 256, T)
        r, m = ret[a:b], base[a:b]
        cnt = m.sum(1)
        with np.errstate(all="ignore"):
            mkt[a:b] = np.where(cnt > 0, np.where(m, r, 0.0).sum(1, dtype=float) / np.maximum(cnt, 1), np.nan)
        mem = m & (X["sic2"][a:b] >= 0)
        gs, gc, _ = H.group_stats(r, mem, X["sic2"][a:b], 100)
        peer[a:b] = H.peer_return(r, mem, X["sic2"][a:b], gs, gc)
    return ret, mkt, peer


def monthly_factors(X: dict, mid: np.ndarray, last: np.ndarray):
    """Monthly total return (last close of the month ÷ last close of the month before), the market and the industry
    return of month m from the members and industries of the last day of month m − 1 (R6 G24)."""
    close = X["close"]
    n_m, N = len(last), close.shape[1]
    lastc = np.full((n_m, N), np.nan)
    for m in range(n_m):
        blk = close[np.flatnonzero(mid == m)].astype(float)
        ok = np.isfinite(blk)
        idx = ok.shape[0] - 1 - np.argmax(ok[::-1], axis=0)
        lastc[m] = np.where(ok.any(0), blk[idx, np.arange(N)], np.nan)
    mret = np.full((n_m, N), np.nan)
    with np.errstate(all="ignore"):
        mret[1:] = lastc[1:] / lastc[:-1] - 1.0
    member = np.zeros((n_m, N), bool)
    group = np.full((n_m, N), -1, np.int16)
    member[1:] = X["elig"][last[:-1]] & np.isfinite(mret[1:])
    group[1:] = X["sic2"][last[:-1]]
    cnt = member.sum(1)
    with np.errstate(all="ignore"):
        mmkt = np.where(cnt > 0, np.where(member, mret, 0.0).sum(1) / np.maximum(cnt, 1), np.nan)
    mem = member & (group >= 0)
    gs, gc, _ = H.group_stats(mret, mem, group, 100)
    mpeer = H.peer_return(mret, mem, group, gs, gc)
    return mret, mmkt, mpeer


def _beta(r: np.ndarray, m: np.ndarray, min_n: int) -> np.ndarray:
    ok = np.isfinite(r) & np.isfinite(m)[:, None]
    n = ok.sum(0)
    with np.errstate(all="ignore"):
        mm = np.where(ok, m[:, None], 0.0).sum(0) / n
        rm = np.where(ok, r, 0.0).sum(0) / n
        cov = np.where(ok, (r - rm) * (m[:, None] - mm), 0.0).sum(0)
        var = np.where(ok, (m[:, None] - mm) ** 2, 0.0).sum(0)
        b = cov / var
    return np.where((n >= min_n) & (var > 0), b, np.nan)


def legacy_features(close_w: np.ndarray, spy_w: np.ndarray) -> dict[str, np.ndarray]:
    """The four older features at the last row of the window, by the very functions of lab/screens.py."""
    from . import screens
    from .data import BENCHMARK
    df = pd.DataFrame(close_w.astype(float))
    df[BENCHMARK] = spy_w
    p127 = SimpleNamespace(close=df.iloc[-127:])
    p128 = SimpleNamespace(close=df.iloc[-128:])
    n = close_w.shape[1]
    hi = df.iloc[-252:, :n].rolling(252, min_periods=126).max().iloc[-1].to_numpy()
    return {"beta63": -screens._s_beta_low(p127, None).iloc[-1].to_numpy()[:n],
            "ivol63": screens._ivol(p127).iloc[-1].to_numpy()[:n],
            "downside": -screens._s_downside(p128, 6).iloc[-1].to_numpy()[:n],
            "dd52": close_w[-1].astype(float) / hi - 1.0}


def stage_signals(a, X: dict) -> None:
    out = Path(a.out) / "signals.parquet"
    if out.exists():
        return
    dates = X["dates"]
    mid, last, labels = month_table(dates)
    ret, mkt, peer = daily_factors(X)
    mret, mmkt, mpeer = monthly_factors(X, mid, last)
    with np.errstate(all="ignore"):
        spy_r = np.r_[np.nan, X["spy"][1:] / X["spy"][:-1] - 1.0]
    first_m = labels.index(EVAL_START) - 1 if EVAL_START in labels else None
    if a.dry:
        first_m = H.M_MONTHS - 1
    if first_m is None or first_m < H.M_MONTHS - 1:
        raise ValueError(f"패널이 {labels[0]}에 시작해 {EVAL_START} 평가에 필요한 36개월이 없습니다.")
    end_m = labels.index(EVAL_END) - 1 if (EVAL_END in labels and not a.dry) else len(labels) - 2
    rows = []
    for m in range(first_m, end_m + 1):
        t = int(last[m])
        cols = np.flatnonzero(X["elig"][t])
        if t - 259 < 1 or cols.size == 0:
            continue
        w = slice(t - 251, t - 20)
        D, nv, k = H.score_d(ret[w][:, cols], X["traded"][w][:, cols], mkt[w], peer[w][:, cols])
        M = H.score_m(mret[m - 35:m + 1][:, cols], mmkt[m - 35:m + 1], mpeer[m - 35:m + 1][:, cols])
        c = X["close"][:, cols]
        with np.errstate(all="ignore"):
            mom = c[t - 21].astype(float) / c[t - 252].astype(float) - 1.0
        leg = legacy_features(c[t - 259:t + 1], X["spy"][t - 259:t + 1])
        rows.append(pd.DataFrame({
            "m": m, "t": t, "col": cols, "permno": X["permno"][cols], "sic2": X["sic2"][t, cols], "D": D, "M": M,
            "valid_days": nv, "weak_days": k, "mom": mom, "beta252": _beta(ret[t - 251:t + 1][:, cols].astype(float), spy_r[t - 251:t + 1], 126),
            "cap": X["cap"][t, cols].astype(float), "dv": X["dv"][t - 20:t + 1][:, cols].astype(float).mean(0), **leg}))
        if len(rows) % 24 == 1:
            log(f"  신호 {labels[m]}: 적격 {cols.size:,}, D·M 모두 있음 {int((np.isfinite(D) & np.isfinite(M)).sum()):,}")
    sig = pd.concat(rows, ignore_index=True)
    _write(sig, out)
    (Path(a.out) / "months.json").write_text(json.dumps({"labels": labels, "last": last.tolist()}), encoding="utf-8")
    log(f"신호 저장: {sig['m'].nunique()}개월, {len(sig):,}행")


# --------------------------------------------------------------------------- stage: overlap
def month_sets(g: pd.DataFrame) -> dict:
    """S, pool, picks and the base account of one signal month (positions inside g, which is sorted by column)."""
    D, M = g["D"].to_numpy(), g["M"].to_numpy()
    S, pool, picks, base, n_h = H.pool_and_picks(M, D, np.ones(len(g), bool))
    return {"S": S, "pool": pool, "picks": picks, "base": base, "n_h": n_h}


def stage_overlap(a) -> dict:
    out = Path(a.out)
    f = out / "publish" / "overlap.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    sig = _read(out / "signals.parquet")
    per = {k: {"pool": [], "S": []} for k in OVERLAP_FEATURES}
    for _, g in sig.groupby("m", sort=True):
        g = g.sort_values("col")
        ms = month_sets(g)
        for name, idx in (("pool", ms["pool"]), ("S", ms["S"])):
            if len(idx) < OVERLAP_MIN_NAMES:
                continue
            d = g["D"].to_numpy()[idx]
            for k in OVERLAP_FEATURES:
                per[k][name].append(H.spearman(d, g[k].to_numpy()[idx]))
    res = {"limit": H.OVERLAP_MAX, "features": {}}
    for k, lab in OVERLAP_FEATURES.items():
        p, s = np.array(per[k]["pool"], float), np.array(per[k]["S"], float)
        res["features"][k] = {"label": lab, "months": int(np.isfinite(p).sum()),
                              "pool": float(np.nanmean(p)) if np.isfinite(p).any() else None,
                              "universe": float(np.nanmean(s)) if np.isfinite(s).any() else None}
    vals = [abs(v["pool"]) for v in res["features"].values() if v["pool"] is not None]
    res["max_abs"] = max(vals) if vals else None
    res["passed"] = bool(vals) and res["max_abs"] <= H.OVERLAP_MAX
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for k, v in res["features"].items():
        log(f"  겹침 {v['label']}: 풀 {v['pool'] if v['pool'] is None else round(v['pool'], 3)} (유니버스 {v['universe'] if v['universe'] is None else round(v['universe'], 3)})")
    log("겹침 점검 " + ("통과" if res["passed"] else "실패: 기존 특징과 중복 → 본 실험을 하지 않습니다"))
    return res


# --------------------------------------------------------------------------- stage: run
def build_plan(a, X: dict) -> dict:
    """Everything the path workers need, in a compact column space (ascending PERMNO)."""
    out = Path(a.out)
    sig = _read(out / "signals.parquet")
    dates = X["dates"]
    months = []
    for m, g in sig.groupby("m", sort=True):
        g = g.sort_values("col").reset_index(drop=True)
        ms = month_sets(g)
        S = ms["S"]
        feat = {k: np.full(len(g), np.nan) for k in ("pm", "pmom", "pivol")}
        feat["pm"][S] = H.pct_rank(g["M"].to_numpy()[S])
        feat["pmom"][S] = H.pct_rank(g["mom"].to_numpy()[S])
        feat["pivol"][S] = H.pct_rank(g["ivol63"].to_numpy()[S])
        feat.update(beta=g["beta252"].to_numpy(), cap=g["cap"].to_numpy(), dv=g["dv"].to_numpy())
        rest = np.setdiff1d(ms["pool"], ms["picks"])
        cands = H.candidates(ms["picks"], rest, feat, g["sic2"].to_numpy().astype(int))
        col = g["col"].to_numpy()
        fin = S[np.isfinite(g["mom"].to_numpy()[S])]
        months.append({"m": int(m), "t": int(g["t"].iloc[0]), "n_S": len(S), "n_pool": len(ms["pool"]), "n_h": ms["n_h"],
                       "picks": col[ms["picks"]], "base": col[ms["base"]], "mom": col[H.top_k(g["mom"].to_numpy(), fin, ms["n_h"])],
                       "cands": [tuple(col[l] for l in lv) for lv in cands]})
    used = np.unique(np.concatenate([np.concatenate([q["picks"], q["base"], q["mom"]] + [l for lv in q["cands"] for l in lv])
                                     for q in months] + [np.zeros(0, int)])).astype(int)
    r0 = months[0]["t"] + 1
    end_row = (months[-1]["t"] + 1) + int((dates[months[-1]["t"] + 1:].to_period("M") == dates[months[-1]["t"] + 1].to_period("M")).sum())
    off = r0 - 1
    comp = lambda x: np.searchsorted(used, x)  # noqa: E731
    for q in months:
        q["trade"] = q["t"] + 1 - off
        for k in ("picks", "base", "mom"):
            q[k] = comp(q[k])
        q["prep"] = H.prepare([tuple(comp(l) for l in lv) for lv in q["cands"]])
        del q["cands"]
    open_ = np.ascontiguousarray(X["open"][off:end_row][:, used])
    close = np.ascontiguousarray(X["close"][off:end_row][:, used])
    if X["cost"] is None:
        cost = np.full(open_.shape, 0.002, np.float32)
    else:
        c = X["cost"]
        cost = np.empty(open_.shape, np.float32)
        for i in range(0, open_.shape[0], 256):
            rows = np.arange(off + i, min(off + i + 256, end_row))
            cost[i:i + len(rows)] = c["tab"][c["yi"][rows][:, None], np.asarray(c["code"][rows][:, c["col"][used]])]
    d = dates[off:end_row]
    per = d[1:].to_period("M")
    month_end = np.flatnonzero(np.r_[per[1:] != per[:-1], True])
    cash = X["cash"][off:end_row]
    spy = X["spy"][off:end_row]
    cash_m = np.array([np.prod(1.0 + cash[1:][a:b + 1]) - 1.0 for a, b in zip(np.r_[0, month_end[:-1] + 1], month_end)])
    spy_me = np.r_[spy[0], spy[1:][month_end]]
    ew_d = np.zeros(end_row - off - 1)  # equal weight of the stocks eligible the day before, no costs
    for i in range(0, len(ew_d), 256):
        r = slice(off + i, min(off + i + 256, end_row - 1))
        r1 = slice(r.start + 1, r.stop + 1)
        with np.errstate(all="ignore"):
            x = X["close"][r1].astype(float) / X["close"][r].astype(float) - 1.0
        ok = X["elig"][r] & np.isfinite(x)
        ew_d[i:i + ok.shape[0]] = np.where(ok, x, 0.0).sum(1) / np.maximum(ok.sum(1), 1)
    return {"months": months, "open": open_, "close": close, "cost": cost, "cash": cash, "month_end": month_end,
            "cash_m": cash_m, "bench_m": spy_me[1:] / spy_me[:-1] - 1.0, "end_row": end_row - off, "dates": d,
            "spy": spy, "ew_d": ew_d, "n_used": len(used), "used": used, "off": off}


def _sim(P: dict, sel, cols, mult: float):
    trade = np.array([q["trade"] for q in P["months"]])
    n_slots = [q["n_h"] for q in P["months"]]
    V, gross, paid, delayed = H.simulate(sel, cols, n_slots, trade, P["end_row"], P["open"], P["close"], P["cost"], P["cash"], mult)
    met = H.metrics(V, P["month_end"], P["cash_m"], P["bench_m"])
    met.update(gross=gross, paid=paid, delayed=delayed)
    return met


def _chunk(job: tuple[int, int]) -> dict:
    """Paths p0 … p1 − 1: matching month by month, then both accounts at the three cost levels."""
    P = _G["plan"]
    p0, p1 = job
    n = p1 - p0
    months = P["months"]
    sel_h = [np.zeros((n, len(q["picks"])), bool) for q in months]
    ctrl = [[None] * n for _ in months]
    share = np.full((n, len(months)), np.nan)
    levels = np.zeros((n, 3))
    slots = 0
    for i, p in enumerate(range(p0, p1)):
        rng = np.random.default_rng(H.SEED + p)
        prev: dict[int, int] = {}
        for k, q in enumerate(months):
            picks = q["picks"]
            match, level = H.assign(picks, q["prep"], prev, rng)
            has_open = np.isfinite(P["open"][q["trade"]])
            now: dict[int, int] = {}
            for j, h in enumerate(picks.tolist()):
                c = match.get(h)
                if c is None:
                    continue
                # a new buy needs an open on both sides (R6 G25); a holding carried over does not
                if (has_open[h] or h in prev) and (has_open[c] or prev.get(h) == c):
                    now[h] = c
                    sel_h[k][i, j] = True
                    levels[i, level[h]] += 1
            ctrl[k][i] = np.fromiter(now.values(), int, len(now))
            if q["n_h"] > 0:
                share[i, k] = len(now) / q["n_h"]
            prev = now
        if i == 0:
            slots = sum(q["n_h"] for q in months)
    cols_c, sel_c = [], []
    for k in range(len(months)):
        u = np.unique(np.concatenate(ctrl[k] + [np.zeros(0, int)])).astype(int)
        s = np.zeros((n, len(u)), bool)
        for i in range(n):
            s[i, np.searchsorted(u, ctrl[k][i])] = True
        cols_c.append(u)
        sel_c.append(s)
    cols_h = [q["picks"] for q in months]
    res = {"p0": p0, "share": np.nanmean(share, axis=1), "levels": levels / max(slots, 1)}
    for mult in ALL_MULTS:
        res[f"h{mult}"] = _sim(P, sel_h, cols_h, mult)
        res[f"c{mult}"] = _sim(P, sel_c, cols_c, mult)
    return res


def _bootstrap(diff_m: np.ndarray) -> tuple[float, float]:
    """5–95 % of the annualised mean monthly difference, 12-month circular blocks (auxiliary, R5 §4.1)."""
    rng = np.random.default_rng(H.SEED)
    n = len(diff_m)
    nb = int(np.ceil(n / BOOT_BLOCK))
    starts = rng.integers(0, n, (BOOT_DRAWS, nb))
    idx = (starts[:, :, None] + np.arange(BOOT_BLOCK)[None, None, :]) % n
    means = diff_m[idx.reshape(BOOT_DRAWS, -1)[:, :n]].mean(1) * 12
    return float(np.quantile(means, 0.05)), float(np.quantile(means, 0.95))


def _row(met: dict, i: int | None = None) -> dict:
    f = (lambda v: float(np.median(v))) if i is None else (lambda v: float(v[i]))
    return {k: f(met[k]) for k in ("cagr", "mdd", "vol", "sharpe", "sortino", "beta")}


def stage_run(a, X: dict) -> None:
    out = Path(a.out)
    pub = out / "publish"
    if (pub / "summary.json").exists():
        log("본 실행 결과가 이미 있습니다. 다시 돌리지 않습니다(한 번만 실행하는 규칙).")
        return
    ov = stage_overlap(a)
    if not ov["passed"]:
        (pub / "summary.json").write_text(json.dumps({"grade": "기존 특징과 중복", "why": f"겹침 최대 {ov['max_abs']}", "overlap": ov},
                                                     ensure_ascii=False, indent=1), encoding="utf-8")
        return
    P = build_plan(a, X)
    _G["plan"] = P
    months = P["months"]
    n_paths = a.paths
    log(f"계좌 {len(months)}개월, 쓰는 종목 {P['n_used']:,}, 월평균 자리 {np.mean([q['n_h'] for q in months]):.0f}, 경로 {n_paths}")
    jobs = [(p, min(p + a.chunk, n_paths)) for p in range(0, n_paths, a.chunk)]
    if a.workers > 1 and "fork" in mp.get_all_start_methods():
        with mp.get_context("fork").Pool(a.workers) as pool:
            parts = []
            for r in pool.imap(_chunk, jobs):
                parts.append(r)
                log(f"  경로 {r['p0'] + a.chunk if r['p0'] + a.chunk < n_paths else n_paths}/{n_paths}")
    else:
        parts = []
        for j in jobs:
            parts.append(_chunk(j))
            log(f"  경로 {j[1]}/{n_paths}")
    parts.sort(key=lambda r: r["p0"])
    cat = lambda key, k: np.concatenate([r[key][k] for r in parts])  # noqa: E731
    share = np.concatenate([r["share"] for r in parts])
    levels = np.concatenate([r["levels"] for r in parts])
    acc = {key: {k: cat(key, k) for k in ("cagr", "mdd", "vol", "sharpe", "sortino", "beta", "monthly", "gross", "paid")}
           for key in [f"{s}{m}" for s in "hc" for m in ALL_MULTS]}
    h1, c1 = acc["h1.0"], acc["c1.0"]
    delta = {m: acc[f"h{m}"]["cagr"] - acc[f"c{m}"]["cagr"] for m in ALL_MULTS}
    n_m = h1["monthly"].shape[1]
    half = n_m // 2
    dh1 = H.cagr_of(h1["monthly"][:, :half]) - H.cagr_of(c1["monthly"][:, :half])
    dh2 = H.cagr_of(h1["monthly"][:, half:]) - H.cagr_of(c1["monthly"][:, half:])
    with np.errstate(all="ignore"):
        ratio = h1["vol"] / c1["vol"]
    undefined = ~np.isfinite(ratio) | (c1["vol"] <= 0)
    x = {"match": float(np.median(share)), "undefined": float(undefined.mean()),
         "vol_ratio": float(np.median(ratio[~undefined])) if (~undefined).any() else float("nan"),
         "mdd_diff": float(np.median(h1["mdd"] - c1["mdd"])), "d1": float(np.median(delta[1.0])),
         "d15": float(np.median(delta[1.5])), "wins": int((delta[1.0] > 0).sum()), "n_paths": int(n_paths),
         "h1": float(np.median(dh1)), "h2": float(np.median(dh2))}
    grade, why = H.grade(x)
    lo, hi = _bootstrap((h1["monthly"] - c1["monthly"]).mean(0))
    # reference accounts (reported, never graded)
    one = lambda key: ([np.ones((1, len(q[key])), bool) for q in months], [q[key] for q in months])  # noqa: E731
    refs = []
    for key, lab in (("picks", "H-D 전체 계좌"), ("base", "잔차 모멘텀 계좌"), ("mom", "단순 12-1 모멘텀 계좌")):
        for mult in ALL_MULTS:
            met = _sim(P, *one(key), mult)
            refs.append({"account": lab, "cost_mult": mult, **_row(met, 0), "turnover": float(met["gross"][0]), "cost_paid": float(met["paid"][0])})
    for lab, curve in (("SPY 보유 (비용 없음)", P["spy"][1:] / P["spy"][0]), ("유니버스 동일비중 (비용 없음)", np.cumprod(1.0 + P["ew_d"]))):
        refs.append({"account": lab, "cost_mult": 0.0, **_row(H.metrics(curve[None, :], P["month_end"], P["cash_m"], P["bench_m"]), 0)})
    for key, lab in (("h", "H-D(p) 경로 중앙값"), ("c", "짝지은 대조군(p) 경로 중앙값")):
        for mult in ALL_MULTS:
            refs.append({"account": lab, "cost_mult": mult, **_row(acc[f"{key}{mult}"]),
                         "turnover": float(np.median(acc[f"{key}{mult}"]["gross"])), "cost_paid": float(np.median(acc[f"{key}{mult}"]["paid"]))})
    pub.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(refs).to_csv(pub / "accounts.csv", index=False)
    pd.DataFrame({"path": np.arange(n_paths), "match": share, "level0": levels[:, 0], "level1": levels[:, 1], "level2": levels[:, 2],
                  **{f"delta_x{m}": delta[m] for m in ALL_MULTS}, "delta_half1": dh1, "delta_half2": dh2,
                  **{f"{s}_{k}": acc[f"{s}1.0"][k] for s in "hc" for k in ("cagr", "mdd", "vol", "sharpe", "sortino", "beta")}}
                 ).to_csv(pub / "paths.csv", index=False)
    labels = [str(p) for p in P["dates"][1:][P["month_end"]].to_period("M")]
    pd.DataFrame({"month": labels, "hd_median": np.median(h1["monthly"], 0), "control_median": np.median(c1["monthly"], 0),
                  "cash": P["cash_m"], "spy": P["bench_m"]}).to_csv(pub / "monthly.csv", index=False)
    pd.DataFrame([{"signal_month": q["m"], "n_S": q["n_S"], "n_pool": q["n_pool"], "n_H": q["n_h"]} for q in months]
                 ).to_csv(pub / "counts.csv", index=False)
    summary = {"grade": grade, "why": why, "inputs": x, "period": [labels[0], labels[-1]], "months": n_m,
               "zero_slot_months": int(sum(q["n_h"] == 0 for q in months)),
               "delta_x2": float(np.median(delta[2.0])), "delta_before_cost": float(np.median(delta[0.0])),
               "turnover": [float(np.median(h1["gross"])), float(np.median(c1["gross"]))], "beta_diff": float(np.median(h1["beta"] - c1["beta"])),
               "levels": [float(v) for v in np.median(levels, 0)], "bootstrap_5_95": [lo, hi],
               "hd_minus_resid_mom": next(r["cagr"] for r in refs if r["account"] == "H-D 전체 계좌" and r["cost_mult"] == 1.0)
               - next(r["cagr"] for r in refs if r["account"] == "잔차 모멘텀 계좌" and r["cost_mult"] == 1.0),
               "overlap": ov, "dry": bool(a.dry), "seed": H.SEED}
    (pub / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    log(f"등급: {grade} ({why})")
    log(f"  짝지은 비율 {x['match']:.1%}, Δ 중앙값 {x['d1'] * 100:+.2f}%p (×1.5 {x['d15'] * 100:+.2f}, ×2 {summary['delta_x2'] * 100:+.2f}), "
        f"비용 전 {summary['delta_before_cost'] * 100:+.2f}, 변동성 비 {x['vol_ratio']:.2f}, MDD 차이 {x['mdd_diff'] * 100:+.1f}%p")


# --------------------------------------------------------------------------- stage: report
def stage_report(a) -> None:
    from . import figures
    pub = Path(a.out) / "publish"
    if not figures.available() or not (pub / "paths.csv").exists():
        return
    plt = figures._plt()
    paths = pd.read_csv(pub / "paths.csv")
    s = json.loads((pub / "summary.json").read_text(encoding="utf-8"))
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(paths["delta_x1.0"] * 100, bins=40, color=figures.COLORS[0])
    ax.axvline(0, color="k", lw=1)
    ax.axvline(H.MIN_EXCESS * 100, color=figures.COLORS[1], ls="--", lw=1)
    ax.set_xlabel("H-D(p) − 대조군(p) 비용 차감 CAGR (%p)")
    ax.set_ylabel("경로 수")
    ax.set_title(f"H-D vs 짝지은 대조군: {s['grade']}")
    figures._save(fig, pub / "fig_delta.png")
    mth = pd.read_csv(pub / "monthly.csv")
    fig, ax = plt.subplots(figsize=(7, 4))
    for k, lab, c in (("hd_median", "H-D(p) 중앙값", 0), ("control_median", "대조군(p) 중앙값", 1), ("spy", "SPY", 2)):
        ax.plot(pd.PeriodIndex(mth["month"], freq="M").to_timestamp(), np.cumprod(1 + mth[k]), label=lab, color=figures.COLORS[c])
    ax.set_yscale("log")
    ax.legend()
    ax.set_title("누적 자산 (월간 수익, 비용 차감)")
    figures._save(fig, pub / "fig_curves.png")


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--panel", help="패널 폴더 (lab_crsp/panel_daily3000)")
    ap.add_argument("--src", help="원본 CRSP 폴더 (시점별 SIC용)")
    ap.add_argument("--eligible", help="실제 가격 기준 일별 적격 목록 (eligible_daily.parquet)")
    ap.add_argument("--cost", help="Stage T 비용표 폴더 (codes.npy, years.npy, tab_T1.npy)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="sic,signals,overlap,run,report")
    ap.add_argument("--paths", type=int, default=H.N_PATHS)
    ap.add_argument("--chunk", type=int, default=50)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (mp.cpu_count() or 2) - 1)))
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    stages = [s.strip() for s in a.stage.split(",") if s.strip()]
    if not a.dry and "run" in stages and not a.cost:
        ap.error("본 실행에는 --cost(Stage T 비용표)가 필요합니다.")
    if "sic" in stages:
        stage_sic(a)
    X = None
    if any(s in stages for s in ("signals", "run")):
        X = inputs(a)
        if X["sic2"] is None:
            raise FileNotFoundError("sic2.parquet가 없습니다. --stage sic을 먼저 돌리세요.")
    if "signals" in stages:
        stage_signals(a, X)
    if "overlap" in stages:
        stage_overlap(a)
    if "run" in stages:
        stage_run(a, X)
    if "report" in stages:
        stage_report(a)


if __name__ == "__main__":
    main(sys.argv[1:])
