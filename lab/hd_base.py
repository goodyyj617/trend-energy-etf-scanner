"""Control-account table (redesign round 1, R8 5-A; DECISIONS 104): what did a plain account earn after costs in the
same ledger, and does leaving out the most volatile names change it?

Spec: docs/research/lab/2026-12-21_hd_base_design.md, fixed before any return was seen. CRSP never leaves the
user's Drive: run this in Colab (colab/hd_base.ipynb). `publish/` holds aggregated results only.

Lines   a  SPY bought at the first trade open and held
        b / b′  cap-weighted, c / c′  equal-weighted: every candidate, fractional shares, restored each quarter
        d / d′  executable accounts: N slots of L dollars each in the fixed-slot ledger (lab/hd_ledger.py), 1,000
                paths; the names are drawn by one fixed priority order per path, shared by d and d′
        ′ = candidates without the top 30% of idiosyncratic volatility (`screens._ivol`, ranked inside the list)
        e  the stored monthly accounts of the follow-up (reference only)

Stages (--stage, comma separated, in this order):
  repro     A7: the follow-up's monthly H-D picks through this runner's per-account slicing must give the stored
            net CAGR of the base row to 1e-9; otherwise nothing else runs
  slots     decision dates, candidates and the excluded set (sizes only, no returns)
  accounts  d / d′ for the three settings, in chunks of paths (a run that is cut off continues)
  lines     a, b, b′, c, c′ at every cost level
  report    the table, the ordered verdict (A6), figures

--dry runs everything on a small synthetic panel (tests).
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pickle
import shutil
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import hd_audit as A
from . import hd_core as H
from . import hd_follow as F
from . import hd_ledger as G
from . import hd_study as S

SEED = 20261221
N_PATHS = 1000
X_SHARE = 30.0  # percent of the eligible names left out, by idiosyncratic volatility
IVOL_ROWS = 131  # closes handed to `screens._ivol` for one decision date (it reads 126)
P_CAP = 0.01
SETTINGS = ({"id": "N30·L1", "n": 30, "L": "L1", "main": True}, {"id": "N30·L10", "n": 30, "L": "L10", "main": False},
            {"id": "N100·L1", "n": 100, "L": "L1", "main": False})
SIDES = ("d", "x")  # x = d′
FIRST, LAST, END = "1993-12", "2023-09", "2023-12"
TARGET, TOL, BASE_ROW = 0.1072882159677119, 1e-9, "F0-4·L1·0.01"  # stored H-D full account, cost × 1
SPY_BP, MATCH_BP = 0.0005, 0.0033
VERSION = 2  # 2: SPY closes carried over dates without one (line a and the risk-matched reference; nothing judged)
MULTS = F.MULTS
U_MAX, V_UP, V_DOWN, M_MIN, D_MIN, WIN = 0.05, 1.15, 0.85, 0.05, 0.01, 0.95
CATEGORIES = ("판정 불가", "위험 부담 증가(판정 보류)", "수익 개선", "위험만 낮춤", "수익 악화", "구분 안 됨")
log = S.log
_G: dict = {}


# --------------------------------------------------------------------------- pure parts
def assign_slots(cand: np.ndarray, order: np.ndarray, n: int) -> tuple[list[np.ndarray], np.ndarray]:
    """Slots of one account. cand: decisions × stocks (True = candidate); order: the path's priority order (the
    i-th value is the column with the i-th priority, the same at every decision); n: slots.
    A held name stays while it is a candidate; a vacancy goes to the best-priority candidate without a slot.
    Returns the held columns of every decision (ascending) and the number of slots given up at each decision."""
    pri = np.empty(len(order), np.int64)
    pri[order] = np.arange(len(order))
    held = np.zeros(0, np.int64)
    out, left = [], np.zeros(len(cand), np.int64)
    for k in range(len(cand)):
        c = cand[k]
        keep = held[c[held]]
        left[k] = len(held) - len(keep)
        vac = n - len(keep)
        if vac > 0:
            m = c.copy()
            m[keep] = False
            free = np.flatnonzero(m)
            if len(free) > vac:
                free = free[np.argsort(pri[free], kind="stable")[:vac]]
            held = np.sort(np.r_[keep, free]).astype(np.int64)
        else:
            held = keep
        out.append(held)
    return out, left


def verdict(x: dict) -> tuple[str, str]:
    """The ordered verdict (design A6): the first category whose condition holds. x: repro_ok, u1_d, u1_x (median
    unfilled share of each side), v (median volatility ratio d′ ÷ d), m (median MDD difference, positive =
    shallower), delta, wins, n_paths, h1, h2 (median Δ of each half). Unrounded values are compared."""
    need = WIN * x["n_paths"]
    if not x["repro_ok"]:
        return CATEGORIES[0], "재현 점검(A7) 실패"
    if x["u1_d"] > U_MAX or x["u1_x"] > U_MAX:
        return CATEGORIES[0], f"미체결률 U1 중앙값 {max(x['u1_d'], x['u1_x']):.1%} > {U_MAX:.0%}"
    if x["v"] > V_UP or x["m"] < -M_MIN:
        return CATEGORIES[1], f"변동성 비 {x['v']:.2f}, MDD 차이 {x['m'] * 100:+.1f}%p"
    halves = x["h1"] > 0 and x["h2"] > 0
    if x["delta"] >= D_MIN and x["wins"] >= need and halves:
        return CATEGORIES[2], f"Δ {x['delta'] * 100:+.2f}%p, 승리 {x['wins']}/{x['n_paths']}, 두 절반 모두 양수"
    if x["delta"] > -D_MIN and (x["m"] >= M_MIN or x["v"] <= V_DOWN):
        return CATEGORIES[3], f"Δ {x['delta'] * 100:+.2f}%p, 변동성 비 {x['v']:.2f}, MDD 차이 {x['m'] * 100:+.1f}%p"
    if x["delta"] <= -D_MIN and x["wins"] <= x["n_paths"] - need and x["h1"] < 0 and x["h2"] < 0:
        return CATEGORIES[4], f"Δ {x['delta'] * 100:+.2f}%p, 승리 {x['wins']}/{x['n_paths']}, 두 절반 모두 음수"
    miss = []
    if x["delta"] >= D_MIN:
        if x["wins"] < need:
            miss.append("승리 수 미달")
        if not halves:
            miss.append("절반 부호 미달")
    elif x["delta"] <= -D_MIN:
        miss.append("악화 조건(승리 수 · 절반 부호) 미달")
    else:
        miss.append("Δ가 ±1.0%p 안")
    miss.append("위험 개선 조건 미달")
    return CATEGORIES[5], " · ".join(miss)


def _roll_sd(r: np.ndarray, at: np.ndarray, win: int) -> np.ndarray:
    """Sample standard deviation (ddof 1) of the `win` values ending at each index of `at` (NaN before that)."""
    s1, s2 = np.r_[0.0, np.cumsum(r)], np.r_[0.0, np.cumsum(r * r)]
    ok = at >= win - 1
    lo = np.where(ok, at - win + 1, 0)
    a, b = s1[at + 1] - s1[lo], s2[at + 1] - s2[lo]
    return np.where(ok, np.sqrt(np.maximum(b - a * a / win, 0.0) / (win - 1)), np.nan)


def risk_match(g_own: np.ndarray, g_other: np.ndarray, cash: np.ndarray, month_end: np.ndarray, bp: float, win: int = 252) -> tuple[np.ndarray, np.ndarray]:
    """Design §6: the account's daily growth mixed with cash at w = min(1, σ_other ÷ σ_own), σ = sample standard
    deviation of the last `win` common days known at each month end. The weight holds from the close of the next
    month's first trading day; |Δw| × bp is charged on that day. Returns (daily growth, weight of every month)."""
    r, ro = g_own - 1.0, g_other - 1.0
    so, sa = _roll_sd(ro, month_end, win), _roll_sd(r, month_end, win)
    with np.errstate(all="ignore"):
        w = np.where(np.isfinite(sa) & np.isfinite(so) & (sa > 0), np.minimum(1.0, so / np.where(sa > 0, sa, 1.0)), 1.0)
    n = len(r)
    wd = np.ones(n)
    fee = np.zeros(n)
    prev = 1.0
    for k, i in enumerate(month_end[:-1]):
        j = int(i) + 1  # first trading day of the next month
        e = int(month_end[k + 1]) + 2
        wd[j + 1:min(e, n)] = w[k]
        fee[j] = abs(w[k] - prev) * bp
        prev = w[k]
    return 1.0 + wd * r + (1.0 - wd) * cash - fee, w


# --------------------------------------------------------------------------- inputs and arrays
def inputs(a) -> dict:
    X = F.inputs(a)
    if a.dry:
        X["spy_open"] = np.r_[X["spy"][0], X["spy"][:-1]]
    else:
        from .data import BENCHMARK
        o = pd.read_parquet(Path(a.panel) / "open.parquet", columns=[BENCHMARK])[BENCHMARK]
        X["spy_open"] = o.reindex(X["dates"]).to_numpy(dtype=float)
    return X


def frame(X: dict, off: int, end: int) -> dict:
    """The time frame of rows [off, end): what `hd_study.build_plan` returns for the plan's rows."""
    d = X["dates"][off:end]
    per = d[1:].to_period("M")
    month_end = np.flatnonzero(np.r_[per[1:] != per[:-1], True])
    cash, spy = X["cash"][off:end], X["spy"][off:end]
    cash_m = np.array([np.prod(1.0 + cash[1:][i:j + 1]) - 1.0 for i, j in zip(np.r_[0, month_end[:-1] + 1], month_end)])
    spy_me = np.r_[spy[0], spy[1:][month_end]]
    return {"off": off, "end_row": end - off, "month_end": month_end, "cash": cash, "cash_m": cash_m,
            "bench_m": spy_me[1:] / spy_me[:-1] - 1.0, "dates": d}


def base_arrays(X: dict, adv: np.ndarray, off: int, end: int) -> dict:
    """The ledger's arrays for every stock of the panel in rows [off, end). An account takes its own columns with
    `slice_al`; column by column the values are those of `hd_follow.plan_for`."""
    rows = slice(off, end)
    close = X["close"][rows]
    T, N = close.shape
    ffc = np.empty((T, N), np.float32)
    f = np.empty((T, N), np.float32)
    for c0 in range(0, N, 512):
        c = close[:, c0:c0 + 512]
        ffc[:, c0:c0 + 512] = A.ffill_close(c)
        with np.errstate(all="ignore"):
            q = X["rawc"][rows][:, c0:c0 + 512].astype(float) / c.astype(float)
        f[:, c0:c0 + 512] = np.nan_to_num(A.ffill_close(np.where(np.isfinite(q) & (q > 0), q, np.nan)), nan=1.0)
    fin = np.isfinite(X["close"])
    TT = fin.shape[0]
    last_full = np.where(fin.any(0), TT - 1 - np.argmax(fin[::-1], axis=0), -1)
    B = {"open": X["open"][rows], "ffc": ffc, "traded": X["traded"][rows], "f": f, "adv": adv[rows], "cash": X["cash"][rows],
         "last": last_full - off, "code": None, "off": off, "end": end}
    if X["cost"] is not None:
        c = X["cost"]
        code = np.empty((T, N), np.asarray(c["code"][:1]).dtype)
        for i in range(0, T, 256):
            code[i:i + 256] = np.asarray(c["code"][off + i:min(off + i + 256, end)])[:, c["col"]]
        yi = np.asarray(c["yi"][rows])
        B.update(code=code, tab=np.asarray(c["tab"]), yi=yi, yi_lag=np.maximum(yi - 1, 0))
    return B


def cost_of(B: dict, rows, cols: np.ndarray, lagged: bool = False) -> np.ndarray:
    if B["code"] is None:
        return np.full((len(np.atleast_1d(rows)), len(cols)), 0.002, np.float32)
    r = np.atleast_1d(rows)
    return B["tab"][(B["yi_lag"] if lagged else B["yi"])[r][:, None], B["code"][r][:, cols]].astype(np.float32)


def slice_al(B: dict, cols: np.ndarray) -> dict:
    rows = np.arange(B["end"] - B["off"])
    return {"open": B["open"][:, cols], "ffc": B["ffc"][:, cols].astype(float), "traded": B["traded"][:, cols], "f": B["f"][:, cols],
            "adv": np.ascontiguousarray(B["adv"][:, cols]), "cost": cost_of(B, rows, cols), "cost_lag": cost_of(B, rows, cols, True),
            "cash": B["cash"], "last": B["last"][cols]}


def account(B: dict, fr: dict, hold: list[np.ndarray], n_slots: list[int], trade: np.ndarray, L: float, spy_g: np.ndarray | None = None) -> dict:
    """One account in the fixed-slot ledger from holdings in panel columns: the numbers of `hd_follow.account_row`
    (the same arithmetic), and with `spy_g` the risk-matched pair of design §6."""
    cols = np.unique(np.concatenate(list(hold) + [np.zeros(0, np.int64)])).astype(np.int64)
    AL = slice_al(B, cols)
    Sx = G.l_account([np.searchsorted(cols, h) for h in hold], n_slots, trade, fr["end_row"], AL, L, P_CAP, True)
    cash = AL["cash"][int(trade[0]):fr["end_row"]]
    gs = np.vstack([G.growth(Sx, cash, m) for m in MULTS] + [G.growth(Sx, cash, 1.0, lagged=True)])
    met = G.metrics_g(gs, fr["month_end"], fr["cash_m"], fr["bench_m"])
    half = met["monthly"].shape[1] // 2
    st = Sx["stats"]
    u0, u1 = G.unfilled(st)
    out = {"cagr": met["cagr"], "mdd": met["mdd"][1], "vol": met["vol"][1], "sharpe": met["sharpe"][1], "beta": met["beta"][1],
           "h1": H.cagr_of(met["monthly"][1:2, :half])[0], "h2": H.cagr_of(met["monthly"][1:2, half:])[0],
           "lost": float(met["lost"][1]), "monthly": met["monthly"][1].astype(np.float32), "u0": u0, "u1": u1,
           "whole_loss": (st["want"] - st["whole"]) / st["want"] if st["want"] > 0 else 0.0, "cash": st["cash_sum"] / max(st["days"], 1.0),
           "gross": st["gross"], "names": float(len(cols)), "ended_n": st["ended_n"]}
    if spy_g is not None:
        ga, w = risk_match(gs[1], spy_g, cash, fr["month_end"], MATCH_BP)
        gb, _ = risk_match(spy_g, gs[1], cash, fr["month_end"], SPY_BP)
        ma, mb = (G.metrics_g(g, fr["month_end"], fr["cash_m"], fr["bench_m"]) for g in (ga, gb))
        out.update(rm_cagr=ma["cagr"][0], rm_mdd=ma["mdd"][0], rm_w=float(w.mean()), rm_spy_cagr=mb["cagr"][0], rm_spy_mdd=mb["mdd"][0])
    return out


# --------------------------------------------------------------------------- status
def _current(f: Path) -> bool:
    """Is the result file there and made by this version? An older one is kept beside it and computed again."""
    if not f.exists():
        return False
    with open(f, "rb") as fh:  # this runner's own result file
        v = pickle.load(fh).get("version", 1)
    if v == VERSION:
        return True
    f.replace(f.with_name(f"{f.stem}_v{v}{f.suffix}"))
    return False


def status(a) -> dict:
    f = Path(a.out) / "status.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def set_status(a, **kw) -> None:
    st = status(a)
    st.update(kw)
    (Path(a.out) / "status.json").write_text(json.dumps(st, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


def follow_lists(a) -> np.ndarray:
    return F.load_cells(SimpleNamespace(out=a.follow))["F0"]


# --------------------------------------------------------------------------- stage: repro (A7)
def repro_value(a, X: dict, adv: np.ndarray) -> tuple[float, dict]:
    """The follow-up's H-D full account (every pick of the month, as many slots as picks) at 100만 원 · 1% through
    this runner's arrays. Returns the net CAGR at cost × 1 and the frame it was computed on."""
    sig = S._read(Path(a.follow) / "sets" / "F0" / "signals.parquet")
    ts, hold, n_slots = [], [], []
    for _, g in sig.groupby("m", sort=True):
        g = g.sort_values("col")
        ms = S.month_sets(g)
        ts.append(int(g["t"].iloc[0]))
        hold.append(np.sort(g["col"].to_numpy()[ms["picks"]]).astype(np.int64))
        n_slots.append(int(ms["n_h"]))
    dates = X["dates"]
    off = ts[0]
    end = (ts[-1] + 1) + int((dates[ts[-1] + 1:].to_period("M") == dates[ts[-1] + 1].to_period("M")).sum())
    fr = frame(X, off, end)
    B = base_arrays(X, adv, off, end)
    r = account(B, fr, hold, n_slots, np.array(ts) + 1 - off, F.LS["L1"])
    return float(r["cagr"][1]), {"off": off, "end": end, "B": B}


def stage_repro(a, X: dict, adv: np.ndarray) -> dict | None:
    if "repro" in status(a):
        return None
    v, keep = repro_value(a, X, adv)
    target = TARGET
    if a.dry:  # the dry follow-up run stored its own base row
        with open(Path(a.follow) / "ledger" / "F0.pkl", "rb") as fh:  # this project's own checkpoint (hd_follow.stage_ledger)
            target = float(pickle.load(fh)["refs"][f"{BASE_ROW}|picks"]["cagr"][1])
    ok = abs(v - target) <= TOL
    set_status(a, repro={"ok": bool(ok), "value": v, "target": target, "diff": v - target})
    log(f"A7 재현 점검: 새 실행기 {v:.12f}, 저장값 {target:.12f}, 차이 {v - target:+.2e} → " + ("통과" if ok else "실패. 여기서 멈춥니다."))
    return keep


# --------------------------------------------------------------------------- stage: slots
def decisions(a, dates: pd.DatetimeIndex) -> tuple[np.ndarray, int]:
    """Rows of the quarterly decision dates (last trading day of Mar, Jun, Sep, Dec) and the row after the last
    evaluated close."""
    _, last, labels = S.month_table(dates)
    q = [m for m, s in enumerate(labels) if int(s[5:]) % 3 == 0]
    if a.dry:
        q = [m for m in q if last[m] >= 520]
        return last[q[:-1]], int(last[q[-1]]) + 1
    q = [m for m in q if FIRST <= labels[m] <= LAST]
    return last[q], int(last[labels.index(END)]) + 1


def ivol_at(X: dict, t: int, cols: np.ndarray) -> np.ndarray:
    """`screens._ivol` (the registered function) for the given columns on row t, from the rows it reads."""
    from . import screens
    from .data import BENCHMARK
    r = slice(max(0, t - IVOL_ROWS + 1), t + 1)
    df = pd.DataFrame(X["close"][r][:, cols].astype(float), columns=[int(c) for c in cols])
    df[BENCHMARK] = X["spy"][r]
    return screens._ivol(SimpleNamespace(close=df)).iloc[-1].drop(BENCHMARK).to_numpy()


def excluded(iv: np.ndarray) -> np.ndarray:
    from . import screens
    return screens._top_share(pd.DataFrame([iv]), X_SHARE).to_numpy()[0]


def stage_slots(a, X: dict) -> None:
    f = Path(a.out) / "slots.npz"
    if f.exists():
        return
    elig_all = follow_lists(a)
    ts, end = decisions(a, X["dates"])
    N = X["close"].shape[1]
    elig, x = np.zeros((len(ts), N), bool), np.zeros((len(ts), N), bool)
    rows = []
    for k, t in enumerate(ts):
        cols = np.flatnonzero(elig_all[t])
        iv = ivol_at(X, int(t), cols)
        ex = excluded(iv)
        elig[k, cols] = True
        x[k, cols[ex]] = True
        rows.append({"decision": str(X["dates"][t].date()), "trade": str(X["dates"][t + 1].date()), "eligible": len(cols),
                     "excluded": int(ex.sum()), "no_ivol": int((~np.isfinite(iv)).sum())})
    np.savez_compressed(f, t=ts, end=end, elig=elig, x=x)
    pub = Path(a.out) / "publish"
    pub.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(pub / "slots.csv", index=False)
    log(f"결정일 {len(ts)}번 ({rows[0]['decision']} – {rows[-1]['decision']}), 적격 평균 {df['eligible'].mean():,.0f}종목, "
        f"제외 평균 {df['excluded'].mean():,.0f}종목, 고유 변동성 값 없음 평균 {df['no_ivol'].mean():.1f}종목")


def load_slots(a) -> dict:
    z = np.load(Path(a.out) / "slots.npz")
    return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------- lines a, b, b′, c, c′
def spy_growth(X: dict, off: int, end: int) -> np.ndarray:
    """Line a: bought at the open of the first trade day (row off + 1) with 5 bp, held to the end. A date without a
    SPY close (the panel has a few) carries the close before it; without an open the close before it is the price."""
    c = pd.Series(X["spy"][off:end]).ffill().to_numpy()
    o = X["spy_open"][off + 1]
    o = float(o) if np.isfinite(o) and o > 0 else float(c[0])
    return c[1:] / np.r_[o / (1.0 - SPY_BP), c[1:-1]]


def spy_missing(X: dict, off: int, end: int) -> dict:
    return {"close": int((~np.isfinite(X["spy"][off:end])).sum()), "first_open": bool(not np.isfinite(X["spy_open"][off + 1]))}


def universe_line(B: dict, trade: np.ndarray, end_row: int, cand: np.ndarray, weight: np.ndarray | None, mult: float) -> tuple[np.ndarray, float]:
    """Lines b and c: every candidate in fractional shares, restored to the target weights at each trade open, no
    fill cap, traded value × cost. A name without an open or without volume that day is left as it is; an ended
    series is cash from the day after its last close. Returns (daily growth, mean one-way turnover per trade)."""
    r0 = int(trade[0])
    V = np.zeros(end_row - r0)
    cidx = np.cumprod(1.0 + B["cash"])
    cols, units = np.zeros(0, np.int64), np.zeros(0)
    cash, turn = 1.0, 0.0
    b_prev = None
    for k, b in enumerate(trade):
        b = int(b)
        e = int(trade[k + 1]) if k + 1 < len(trade) else end_row
        if b_prev is not None:
            cash *= cidx[b] / cidx[b_prev]
        tgt = np.flatnonzero(cand[k])
        nc = np.union1d(cols, tgt).astype(np.int64)
        u = np.zeros(len(nc))
        u[np.searchsorted(nc, cols)] = units
        cols, units = nc, u
        last = B["last"][cols]
        gone = (last < b) & (units > 0)
        if gone.any():
            cash += float((units[gone] * B["ffc"][last[gone], cols[gone]] * cidx[b] / cidx[last[gone]]).sum())
            units = np.where(gone, 0.0, units)
        op = B["open"][b, cols].astype(float)
        has = np.isfinite(op) & (op > 0)
        ok = has & B["traded"][b, cols]
        px = np.nan_to_num(np.where(has, op, B["ffc"][b - 1, cols]))
        val = units * px
        ppre = float(val.sum()) + cash
        budget = ppre - float(val[~ok].sum())
        w = np.where(ok & np.isin(cols, tgt), 1.0 if weight is None else np.nan_to_num(weight[k, cols].astype(float)), 0.0)
        w = np.maximum(w, 0.0)
        ws = float(w.sum())
        cur = np.where(ok, val, 0.0)
        c = mult * cost_of(B, b, cols)[0].astype(float)
        tg = budget * w / ws if ws > 0 else np.zeros(len(cols))
        fee = float((np.abs(tg - cur) * c).sum())
        tg = (budget - fee) * w / ws if ws > 0 else tg
        fee = float((np.abs(tg - cur) * c).sum())
        cash = budget - float(tg.sum()) - fee
        units = np.where(ok, tg / np.where(px > 0, px, 1.0), units)
        turn += float(np.abs(tg - cur).sum()) / max(ppre, 1e-12)
        keep = units > 0
        cols, units = cols[keep], units[keep]
        rows = np.arange(b, e)
        last = B["last"][cols]
        blk = B["ffc"][b:e][:, cols].astype(float)
        fac = np.where(rows[:, None] > last[None, :], cidx[rows][:, None] / cidx[np.clip(last, 0, len(cidx) - 1)][None, :], 1.0)
        V[b - r0:e - r0] = (blk * fac) @ units + cash * cidx[rows] / cidx[b]
        b_prev = b
    return V / np.r_[1.0, V[:-1]], turn / len(trade)


def stage_lines(a, X: dict, B: dict, fr: dict) -> None:
    f = Path(a.out) / "lines.pkl"
    if _current(f) or not status(a).get("repro", {}).get("ok"):
        return
    sl = load_slots(a)
    trade = sl["t"] + 1 - fr["off"]
    cap = X["cap"][sl["t"]]
    res = {"labels": [str(x) for x in fr["dates"][1:][fr["month_end"]].to_period("M")], "cash_m": fr["cash_m"], "bench_m": fr["bench_m"], "lines": {},
           "version": VERSION, "spy_missing": spy_missing(X, fr["off"], fr["off"] + fr["end_row"])}
    g = spy_growth(X, fr["off"], fr["off"] + fr["end_row"])
    res["lines"]["a"] = {"growth": np.vstack([g] * len(MULTS)), "turnover": 0.0}
    for name, cand, w in (("b", sl["elig"], cap), ("b′", sl["elig"] & ~sl["x"], cap), ("c", sl["elig"], None), ("c′", sl["elig"] & ~sl["x"], None)):
        gs, tv = zip(*[universe_line(B, trade, fr["end_row"], cand, w, m) for m in MULTS])
        res["lines"][name] = {"growth": np.vstack(gs), "turnover": float(tv[1])}
    for v in res["lines"].values():
        met = G.metrics_g(v.pop("growth"), fr["month_end"], fr["cash_m"], fr["bench_m"])
        v.update(cagr=met["cagr"], mdd=met["mdd"], vol=met["vol"], sharpe=met["sharpe"], monthly=met["monthly"][1])
    with open(f.with_suffix(".tmp"), "wb") as fh:
        pickle.dump(res, fh)
    f.with_suffix(".tmp").replace(f)
    for k, v in res["lines"].items():
        log(f"  줄 {k}: 비용 후 CAGR {v['cagr'][1]:.2%}, MDD {v['mdd'][1]:.1%}")


# --------------------------------------------------------------------------- stage: accounts
def path_rows(p: int) -> dict:
    B, fr, sl, spy_g = _G["B"], _G["fr"], _G["slots"], _G["spy_g"]
    order = np.random.default_rng(SEED + p).permutation(sl["elig"].shape[1])
    trade = sl["t"] + 1 - fr["off"]
    out = {}
    for s in SETTINGS:
        for side in SIDES:
            hold, left = assign_slots(sl["elig"] if side == "d" else sl["elig"] & ~sl["x"], order, s["n"])
            r = account(B, fr, hold, [s["n"]] * len(hold), trade, F.LS[s["L"]], spy_g)
            r["left"] = float(left[1:].mean()) if len(left) > 1 else 0.0
            r["filled"] = float(np.mean([len(h) for h in hold]) / s["n"])
            out[(s["id"], side)] = r
    return out


def _chunk(job: tuple[int, int]) -> dict:
    f = Path(_G["parts"]) / f"{job[0]:05d}_{job[1]:05d}.pkl"
    if f.exists():
        try:
            with open(f, "rb") as fh:  # this runner's own chunk file
                return pickle.load(fh)
        except Exception:  # cut off while it was written: compute it again
            pass
    res = {"p0": job[0], "rows": [path_rows(p) for p in range(*job)]}
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(res, fh)
    tmp.replace(f)
    return res


def _stack(rows: list[dict]) -> dict:
    out = {}
    for k in rows[0]:
        v = [r[k] for r in rows]
        out[k] = np.vstack(v) if k in ("cagr", "monthly") else np.array(v, float)
    return out


def stage_accounts(a, X: dict, B: dict, fr: dict) -> None:
    f = Path(a.out) / "accounts.pkl"
    if _current(f):
        return
    if not status(a).get("repro", {}).get("ok"):
        log("재현 점검(A7)을 통과하지 못해 계좌를 돌리지 않습니다.")
        return
    pdir = Path(a.out) / f"_parts_v{VERSION}"
    pdir.mkdir(parents=True, exist_ok=True)
    _G.update(B=B, fr=fr, slots=load_slots(a), spy_g=spy_growth(X, fr["off"], fr["off"] + fr["end_row"]), parts=str(pdir))
    jobs = [(p, min(p + a.chunk, a.paths)) for p in range(0, a.paths, a.chunk)]
    have = {q.name for q in pdir.glob("*.pkl")}
    name = lambda j: f"{j[0]:05d}_{j[1]:05d}.pkl"  # noqa: E731
    done = sum(name(j) in have for j in jobs)
    jobs.sort(key=lambda j: name(j) not in have)
    log(f"계좌: 설정 {len(SETTINGS)}개 × 2줄 × 경로 {a.paths}" + (f", 저장된 조각 {done}/{len(jobs)}개에서 이어갑니다" if done else ""))
    parts, t0 = [], time.time()

    def note(r):
        parts.append(r)
        k = len(parts) - done
        if k > 0:
            el = time.time() - t0
            log(f"  계좌: {len(parts)}/{len(jobs)} 조각, 이번 실행 {el / 60:.1f}분, 남은 시간 약 {el / k * (len(jobs) - len(parts)) / 60:.0f}분")

    if a.workers > 1 and "fork" in mp.get_all_start_methods():
        with mp.get_context("fork").Pool(a.workers) as pool:
            for r in pool.imap_unordered(_chunk, jobs):
                note(r)
    else:
        for j in jobs:
            note(_chunk(j))
    parts.sort(key=lambda r: r["p0"])
    rows = [r for q in parts for r in q["rows"]]
    res = {key: _stack([r[key] for r in rows]) for key in rows[0]}
    res["version"] = VERSION
    with open(f.with_suffix(".tmp"), "wb") as fh:
        pickle.dump(res, fh)
    f.with_suffix(".tmp").replace(f)
    shutil.rmtree(pdir, ignore_errors=True)
    _G.clear()


# --------------------------------------------------------------------------- stage: report
def pair_stats(d: dict, x: dict, repro_ok: bool) -> dict:
    """The statistics of design A5 for one setting (d′ against d, the same path number)."""
    dl = x["cagr"] - d["cagr"]
    with np.errstate(all="ignore"):
        ratio = x["vol"] / d["vol"]
    fin = np.isfinite(ratio)
    out = {"repro_ok": bool(repro_ok), "n_paths": int(len(dl)), "delta": float(np.median(dl[:, 1])), "wins": int((dl[:, 1] > 0).sum()),
           "h1": float(np.median(x["h1"] - d["h1"])), "h2": float(np.median(x["h2"] - d["h2"])),
           "m": float(np.median(x["mdd"] - d["mdd"])), "v": float(np.median(ratio[fin])) if fin.any() else float("nan"),
           "u1_d": float(np.median(d["u1"])), "u1_x": float(np.median(x["u1"])),
           "delta_x0": float(np.median(dl[:, 0])), "delta_x15": float(np.median(dl[:, 2])), "delta_x2": float(np.median(dl[:, 3])),
           "delta_lag": float(np.median(dl[:, 4])), "delta_p05": float(np.quantile(dl[:, 1], 0.05)), "delta_p95": float(np.quantile(dl[:, 1], 0.95)),
           "rm_delta": float(np.median(x["rm_cagr"] - d["rm_cagr"])), "rm_mdd_diff": float(np.median(x["rm_mdd"] - d["rm_mdd"]))}
    out["category"], out["why"] = verdict(out)
    return out


def stage_report(a) -> None:
    out, pub = Path(a.out), Path(a.out) / "publish"
    pub.mkdir(parents=True, exist_ok=True)
    st = status(a)
    rep = st.get("repro", {})
    summary: dict = {"repro": rep, "paths": a.paths, "dry": bool(a.dry), "seed": SEED, "settings": list(SETTINGS), "stopped": None}
    if not rep.get("ok"):
        summary["stopped"] = "A7: 새 실행기의 장부 호출이 저장된 기준 줄을 1e-9 안에서 재현하지 못했습니다."
    rows, monthly = [], {}
    fl, fa = out / "lines.pkl", out / "accounts.pkl"
    prev = pub / "summary.json"
    first = pub / "summary_v1.json"
    if prev.exists() and not first.exists() and "version" not in json.loads(prev.read_text(encoding="utf-8")):
        for n in ("summary.json", "table.csv", "paths.csv", "monthly.csv"):  # the first run, kept for the record
            if (pub / n).exists():
                shutil.copy(pub / n, pub / n.replace(".", "_v1."))
    summary["version"] = VERSION
    if fl.exists():
        with open(fl, "rb") as fh:  # this runner's own results (stage_lines)
            ln = pickle.load(fh)
        monthly.update(month=ln["labels"], cash=ln["cash_m"], spy_close=ln["bench_m"])
        summary["spy_missing"] = ln.get("spy_missing")
        names = {"a": "a SPY 보유", "b": "b 시총가중", "b′": "b′ 시총가중 (제외)", "c": "c 동일비중", "c′": "c′ 동일비중 (제외)"}
        for k, v in ln["lines"].items():
            rows.append({"line": names[k], "kind": "벤치마크" if k == "a" else "유니버스 진단", "cagr_x0": v["cagr"][0], "cagr": v["cagr"][1],
                         "cagr_x15": v["cagr"][2], "cagr_x2": v["cagr"][3], "mdd": v["mdd"][1], "vol": v["vol"][1], "sharpe": v["sharpe"][1],
                         "turnover_per_trade": v["turnover"]})
            monthly[names[k]] = v["monthly"]
    if fa.exists():
        with open(fa, "rb") as fh:  # this runner's own results (stage_accounts)
            acc = pickle.load(fh)
        med = lambda v: float(np.median(v))  # noqa: E731
        stats = {}
        for s in SETTINGS:
            d, x = acc[(s["id"], "d")], acc[(s["id"], "x")]
            stats[s["id"]] = pair_stats(d, x, bool(rep.get("ok")))
            if first.exists():  # the judged numbers do not depend on the correction: the difference from the first run
                old = json.loads(first.read_text(encoding="utf-8")).get("stats", {}).get(s["id"], {})
                stats[s["id"]]["max_abs_diff_from_first_run"] = max(
                    (abs(stats[s["id"]][k] - old[k]) for k in ("delta", "wins", "h1", "h2", "m", "v", "u1_d", "u1_x") if k in old), default=None)
            for side, r in (("d", d), ("d′ (제외)", x)):
                c1 = r["cagr"][:, 1]
                rows.append({"line": f"{side} 실행 계좌 {s['id']}", "kind": "주 설정" if s["main"] else "확인용 설정", "cagr_x0": med(r["cagr"][:, 0]),
                             "cagr": med(c1), "cagr_x15": med(r["cagr"][:, 2]), "cagr_x2": med(r["cagr"][:, 3]), "cagr_lag": med(r["cagr"][:, 4]),
                             "cagr_p05": float(np.quantile(c1, 0.05)), "cagr_p95": float(np.quantile(c1, 0.95)), "mdd": med(r["mdd"]),
                             "vol": med(r["vol"]), "sharpe": med(r["sharpe"]), "turnover_total": med(r["gross"]), "u1": med(r["u1"]),
                             "whole_share_loss": med(r["whole_loss"]), "cash_share": med(r["cash"]), "slots_given_up_per_quarter": med(r["left"]),
                             "slots_filled": med(r["filled"]), "names_held": med(r["names"]), "lost_paths": int(r["lost"].sum()),
                             "standard_principal_krw": s["n"] * F.LS[s["L"]] * F.FX * (1.0 + med(c1)) ** (r["monthly"].shape[1] / 12.0),
                             "risk_matched_cagr": med(r["rm_cagr"]), "risk_matched_mdd": med(r["rm_mdd"]), "risk_matched_weight": med(r["rm_w"]),
                             "risk_matched_spy_cagr": med(r["rm_spy_cagr"]), "risk_matched_spy_mdd": med(r["rm_spy_mdd"])})
                monthly[f"{side} {s['id']} (경로 평균)"] = r["monthly"].mean(0)
        main = next(s["id"] for s in SETTINGS if s["main"])
        other = {k: v["category"] for k, v in stats.items() if k != main}
        summary.update(verdict=stats[main]["category"], why=stats[main]["why"], stats=stats,
                       size_note="규모에 따라 다름" if any(c != stats[main]["category"] for c in other.values()) else "확인용 설정도 같은 범주")
        d, x = acc[(main, "d")], acc[(main, "x")]
        pd.DataFrame({"path": np.arange(len(d["mdd"])), **{f"{k}_{n}": v for n, r in (("d", d), ("dx", x)) for k, v in
                                                          (("cagr", r["cagr"][:, 1]), ("cagr_x0", r["cagr"][:, 0]), ("mdd", r["mdd"]), ("vol", r["vol"]),
                                                           ("u1", r["u1"]), ("h1", r["h1"]), ("h2", r["h2"]))}}).to_csv(pub / "paths.csv", index=False)
        log(f"주 판정 ({main}): {summary['verdict']} — {summary['why']} ({summary['size_note']})")
    ref = Path(a.follow) / "publish" / "rows.csv"
    if ref.exists():
        e = pd.read_csv(ref)
        e = e[e["id"].isin(["F0-4·L1·0.01", "F0-4·L10·0.01"]) & e["matching"].isin(["H-D 전체 계좌", "잔차 모멘텀 계좌"])]
        for _, r in e.iterrows():
            rows.append({"line": f"e {r['matching']} ({r['id']}, 월간 교체)", "kind": "저장값 참고", "cagr_x0": r["d0"], "cagr": r["cagr_h"], "mdd": r["mdd_h"],
                         "turnover_total": r["turnover_h"], "u1": r["u1_h"]})
    if rows:
        df = pd.DataFrame(rows)
        df.to_csv(pub / "table.csv", index=False)
        log("표:\n" + df[[c for c in ("line", "cagr_x0", "cagr", "mdd", "vol", "sharpe", "u1") if c in df]].round(4).to_string(index=False))
    if "month" in monthly:
        pd.DataFrame({k: (v if k == "month" else np.asarray(v, float)) for k, v in monthly.items()}).to_csv(pub / "monthly.csv", index=False)
    (pub / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    if fa.exists() and fl.exists():
        figures_(pub, pd.DataFrame(rows), acc, summary)
    if summary["stopped"]:
        log("중단: " + summary["stopped"])


def figures_(pub: Path, df: pd.DataFrame, acc: dict, summary: dict) -> None:
    from . import figures
    if not figures.available():
        return
    plt = figures._plt()
    main = next(s["id"] for s in SETTINGS if s["main"])
    dl = (acc[(main, "x")]["cagr"][:, 1] - acc[(main, "d")]["cagr"][:, 1]) * 100
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.hist(dl, bins=40, color=figures.COLORS[0])
    ax.axvline(0, color="k", lw=1)
    for v in (-D_MIN * 100, D_MIN * 100):
        ax.axvline(v, color="gray", ls="--", lw=1)
    ax.axvline(float(np.median(dl)), color=figures.COLORS[1], lw=2, label=f"중앙값 {np.median(dl):+.2f}%p")
    ax.set_xlabel(f"제외 계좌 − 기본 계좌, 비용 후 CAGR 차이 (%p, 경로별, {main}; 점선 = ±1.0)")
    ax.set_ylabel("경로 수")
    ax.set_title(f"주 판정: {summary.get('verdict', '')}")
    ax.legend(fontsize=8)
    figures._save(fig, pub / "fig_delta.png")
    d = df[df["kind"] != "확인용 설정"].reset_index(drop=True)
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, r in d.iterrows():
        ax.scatter(-r["mdd"] * 100, r["cagr"] * 100, color=figures.COLORS[i % len(figures.COLORS)], s=40)
        ax.annotate(r["line"], (-r["mdd"] * 100, r["cagr"] * 100), fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xlabel("최대낙폭 (%, 클수록 깊음)")
    ax.set_ylabel("비용 후 CAGR (%)")
    ax.set_title("같은 장부 · 같은 비용표의 줄 (실행 계좌는 경로 중앙값)")
    figures._save(fig, pub / "fig_lines.png")


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("panel", "eligible", "cost"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--round1", required=True, help="첫 실험의 결과 폴더 (sic2.parquet)")
    ap.add_argument("--follow", required=True, help="후속 검증의 결과 폴더 (universe/cells.npz, sets/F0/signals.parquet)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="repro,slots,accounts,lines,report")
    ap.add_argument("--paths", type=int, default=N_PATHS)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, min(8, mp.cpu_count() or 1)))
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    stages = [s.strip() for s in a.stage.split(",") if s.strip()]
    ram = F._Ram()
    if any(s in stages for s in ("repro", "slots", "accounts", "lines")):
        X = inputs(a)
        adv, _, _ = F.adv21(X["close"], X["dv"])
        keep = stage_repro(a, X, adv) if "repro" in stages else None
        ram.note(a.out, "repro")
        if not status(a).get("repro", {}).get("ok"):
            log("재현 점검(A7)을 통과하지 못했습니다(또는 아직 돌리지 않았습니다). 뒤 단계를 돌리지 않습니다.")
        else:
            if "slots" in stages:
                stage_slots(a, X)
            if any(s in stages for s in ("accounts", "lines")):
                sl = load_slots(a)
                off, end = int(sl["t"][0]), int(sl["end"])
                B = keep["B"] if keep and (keep["off"], keep["end"]) == (off, end) else base_arrays(X, adv, off, end)
                keep = None
                fr = frame(X, off, end)
                if "lines" in stages:
                    stage_lines(a, X, B, fr)
                    ram.note(a.out, "lines")
                if "accounts" in stages:
                    stage_accounts(a, X, B, fr)
                    ram.note(a.out, "accounts")
    if "report" in stages:
        stage_report(a)


if __name__ == "__main__":
    main(sys.argv[1:])
