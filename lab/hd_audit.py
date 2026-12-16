"""H-D round 1 audit (ChatGPT review G30–G53). Signals, matching rule, seeds and grade thresholds stay as registered.

The main run (`lab/hd_study.py`) is never repeated and `publish/` is never touched: everything here goes to
`<out>/audit/`, aggregated only (no stock identifiers). Stages:

  repro    the registered accounts again with the registered simulator (`hd_core.simulate`) → must equal `publish/`
  accounts the same selections through an independent share-based ledger (`ref_account`, below), which
             * carries the return over a price gap (G30: the registered simulator drops it),
             * treats a series as ended only when it ends in the whole panel (G31: the registered one looks at the
               end of the array it was given),
             * never spends more than the account has (G32),
           and counts how often each case happened in the H-D and the control accounts. Variants: B = that ledger,
           C = B + a day without a trade (the panel fills its open with the bid/ask midpoint, G33) cannot be traded,
           D = B + last year's cost table (G38). Grade inputs are recomputed with the registered `hd_core.grade`.
  match    why slots stayed unmatched, how often a control was replaced while its pick stayed (turnover, G37/G39)
  months   per signal month: eligible, D valid, M valid, both (G43), stale month-end prices (G45), names the
           'last two bars' rule removed (G35)
  source   counts in the original CRSP rows of the stocks used (missing returns, row gaps, days without a trade,
           delisting returns; G30/G33/G34). Needs --src.
  report   side_by_side.csv (the published result next to the recomputed ones)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
import pandas as pd

from . import hd_core as H
from . import hd_study as S

VARIANTS = {"B": "독립 장부", "C": "독립 장부 + 거래 없는 날 매매 불가", "D": "독립 장부 + 전년도 비용표"}
GRADE_MULTS = (1.0, 1.5)
_G: dict = {}
log = S.log


# --------------------------------------------------------------------------- independent ledger
def ffill_close(close: np.ndarray) -> np.ndarray:
    """Last known close at every row (NaN before the first one). Uses the past only."""
    fin = np.isfinite(close)
    idx = np.where(fin, np.arange(close.shape[0])[:, None], -1)
    np.maximum.accumulate(idx, axis=0, out=idx)
    out = np.take_along_axis(close.astype(float), np.maximum(idx, 0), axis=0)
    out[idx < 0] = np.nan
    return out


def new_stats() -> dict:
    return {k: 0.0 for k in (
        "gap_n", "gap_ret", "frozen_want_n", "borrow_n", "borrow_sum", "borrow_max", "novol_buy_n", "novol_sell_n",
        "novol_value", "synth_buy_n", "synth_sell_n", "ended_n", "ended_weight", "ended_synth_n", "ended_bar_ret",
        "false_end_n", "delayed_n", "t_enter", "t_exit", "t_reweight", "t_legacy", "rebalances", "min_cash")}


def ref_account(hold: list[np.ndarray], n_slots: list[int], trade: np.ndarray, end_row: int, A: dict, mult: float = 1.0,
                st: dict | None = None):
    """One account as a share ledger. hold[k]: the columns wanted in month k (ascending). A: open (NaN = cannot
    trade), ffc (last known close), fin (close is finite), cost, cash, last (the last bar of each column in the
    whole panel, in these rows; ≥ end_row when the series goes on), alast (the same inside the array), traded,
    synth (the last bar is the panel's delisting bar). Same rules as the registered account (R5 §2.4, R6 G25):
    equal slots of (value − unsellable money) / planned slots at the trade day's open, a stock without an open is
    neither bought nor sold (sold at its first later open), money of an ended series is cash from the next day.
    Returns the daily values, turnover and cost paid (both as shares of the account, summed)."""
    opn, ffc, fin, cost, cash_ret, last = A["open"], A["ffc"], A["fin"], A["cost"], A["cash"], A["last"]
    r0 = int(trade[0])
    V = np.empty(end_row - r0)
    cash, gross, paid = 1.0, 0.0, 0.0
    u = np.zeros(0, int)
    sh = np.zeros(0)
    leg = np.zeros(0, bool)
    if st is not None:
        st["min_cash"] = min(st["min_cash"], 0.0) if st["rebalances"] else 0.0

    def ended(d: int):
        nonlocal cash, sh, leg
        g = (last[u] < d) & (sh > 0)
        if st is not None:
            f = (A["alast"][u] == d - 1) & (sh > 0) & ~g
            st["false_end_n"] += int(f.sum())
        if g.any():
            val = sh[g] * ffc[d - 1, u[g]]
            if st is not None:
                tot = float((sh[sh > 0] * ffc[d - 1, u[sh > 0]]).sum() + cash)
                cg = u[g]
                syn = A["synth"][cg] & (last[cg] == d - 1)
                st["ended_n"] += int(g.sum())
                st["ended_weight"] += float(val.sum() / tot)
                st["ended_synth_n"] += int(syn.sum())
                if syn.any() and d >= 2:
                    with np.errstate(all="ignore"):
                        br = ffc[d - 1, cg[syn]] / ffc[d - 2, cg[syn]] - 1.0
                    st["ended_bar_ret"] += float(np.nansum(br))
            cash += float(val.sum())
            sh = np.where(g, 0.0, sh)
            leg = leg & ~g

    def gaps(d0: int, d1: int, held: np.ndarray):
        """Days in [d0, d1) on which a held stock has a close again after a day without one."""
        if st is None or not held.any():
            return
        c = u[held]
        g = fin[d0:d1, c] & ~fin[d0 - 1:d1 - 1, c]
        if g.any():
            rr, cc = np.nonzero(g)
            with np.errstate(all="ignore"):
                r = ffc[d0 + rr, c[cc]] / ffc[d0 + rr - 1, c[cc]] - 1.0
            w = sh[held][cc] * ffc[d0 + rr - 1, c[cc]] / np.maximum(V[d0 + rr - 1 - r0] if d0 - 1 >= r0 else 1.0, 1e-300)
            ok = np.isfinite(r) & np.isfinite(w)
            st["gap_n"] += int(ok.sum())
            st["gap_ret"] += float((r * w)[ok].sum())

    for k, b in enumerate(trade):
        b = int(b)
        e = int(trade[k + 1]) if k + 1 < len(trade) else end_row
        nu = np.union1d(u, hold[k]).astype(int)
        s2 = np.zeros(len(nu))
        l2 = np.zeros(len(nu), bool)
        pos = np.searchsorted(nu, u)
        s2[pos], l2[pos] = sh, leg
        u, sh, leg = nu, s2, l2
        w = np.isin(u, hold[k])
        ended(b)
        if st is not None and b > r0:
            gaps(b, b + 1, sh > 0)
        cash *= 1.0 + cash_ret[b]
        op = opn[b, u].astype(float)
        has = np.isfinite(op) & (op > 0)
        vo = np.where(sh > 0, sh * np.where(has, op, ffc[b - 1, u]), 0.0)
        vopen = float(vo.sum() + cash)
        frozen = ~has & (sh > 0)
        stuck = float(vo[frozen & ~w].sum())
        buy = w & has
        tgt = np.where(buy, (vopen - stuck) / max(n_slots[k], 1), 0.0)
        tgt[frozen] = vo[frozen]
        cr = np.nan_to_num(cost[b, u].astype(float)) * mult
        c1 = float((np.abs(tgt - vo) * cr).sum())
        tgt = np.where(frozen, vo, tgt * (1.0 - c1 / vopen if vopen > 0 else 1.0))
        c = float((np.abs(tgt - vo) * cr).sum())
        short = float(tgt.sum() + c - vopen)
        if st is not None:
            st["rebalances"] += 1
            st["frozen_want_n"] += int((frozen & w).sum())
            if short > 1e-12 * max(vopen, 1e-300):
                st["borrow_n"] += 1
                st["borrow_sum"] += short / vopen
                st["borrow_max"] = max(st["borrow_max"], short / vopen)
        if short > 1e-12 * max(vopen, 1e-300) and tgt[buy].sum() > 0:  # never spend more than there is
            tgt[buy] *= max(vopen - float(tgt[frozen].sum()) - c, 0.0) / float(tgt[buy].sum())
            c = float((np.abs(tgt - vo) * cr).sum())
        tr = np.abs(tgt - vo)
        if vopen > 0:
            gross += float(tr.sum()) / vopen
            paid += c / vopen
        if st is not None and vopen > 0:
            st["t_enter"] += float(tr[(vo == 0) & (tgt > 0)].sum()) / vopen
            st["t_exit"] += float(tr[(vo > 0) & (tgt == 0)].sum()) / vopen
            st["t_reweight"] += float(tr[(vo > 0) & (tgt > 0)].sum()) / vopen
            moved = tr > 1e-15
            syn = A["synth"][u] & (last[u] == b)
            nv = moved & has & ~A["traded"][b, u]
            st["synth_buy_n"] += int((nv & syn & (tgt > vo)).sum())
            st["synth_sell_n"] += int((nv & syn & (tgt < vo)).sum())
            st["novol_buy_n"] += int((nv & ~syn & (tgt > vo)).sum())
            st["novol_sell_n"] += int((nv & ~syn & (tgt < vo)).sum())
            st["novol_value"] += float(tr[nv & ~syn].sum()) / vopen
            st["delayed_n"] += int((frozen & ~w).sum())
        cash = vopen - float(tgt.sum()) - c
        if st is not None:
            st["min_cash"] = min(st["min_cash"], cash / max(vopen, 1e-300))
        sh = np.where(has, tgt / np.where(has, op, 1.0), sh)
        leg = frozen & ~w
        held = sh > 0
        V[b - r0] = float((sh[held] * ffc[b, u[held]]).sum()) + cash
        if e > b + 1:
            if not leg.any() and not ((last[u] < e - 1) & held).any():
                cp = cash * np.cumprod(1.0 + cash_ret[b + 1:e])
                V[b + 1 - r0:e - r0] = ffc[b + 1:e, u[held]] @ sh[held] + cp
                cash = float(cp[-1])
                gaps(b + 1, e, held)
            else:
                for d in range(b + 1, e):
                    ended(d)
                    cash *= 1.0 + cash_ret[d]
                    if leg.any():
                        od = opn[d, u].astype(float)
                        s = leg & np.isfinite(od) & (od > 0)
                        if s.any():
                            hd = sh > 0
                            v_now = float((sh[hd] * np.where(np.isfinite(od[hd]) & (od[hd] > 0), od[hd], ffc[d - 1, u[hd]])).sum()) + cash
                            val = sh[s] * od[s]
                            cd = np.nan_to_num(cost[d, u[s]].astype(float)) * mult
                            gross += float(val.sum()) / max(v_now, 1e-300)
                            paid += float((val * cd).sum()) / max(v_now, 1e-300)
                            if st is not None:
                                st["t_legacy"] += float(val.sum()) / max(v_now, 1e-300)
                            cash += float((val * (1.0 - cd)).sum())
                            sh = np.where(s, 0.0, sh)
                            leg = leg & ~s
                    hd = sh > 0
                    V[d - r0] = float((sh[hd] * ffc[d, u[hd]]).sum()) + cash
                    gaps(d, d + 1, hd)
        keep = sh > 0
        u, sh, leg = u[keep], sh[keep], leg[keep]
    return V, gross, paid


# --------------------------------------------------------------------------- arrays for the ledger
def ledger_arrays(P: dict, X: dict) -> dict:
    """The plan's arrays plus what the ledger and its counters need, for the variants B, C and D."""
    used, off, end = P["used"], P["off"], P["end_row"]
    rows = slice(off, off + end)
    fin_full = np.isfinite(X["close"][:, used])
    T = fin_full.shape[0]
    last_full = np.where(fin_full.any(0), T - 1 - np.argmax(fin_full[::-1], axis=0), -1)
    fin = fin_full[rows]
    alast = np.where(fin.any(0), end - 1 - np.argmax(fin[::-1], axis=0), -1)
    traded = X["traded"][rows][:, used]
    cap_last = X["cap"][np.maximum(last_full, 0), used]
    synth = (last_full >= 0) & (last_full < T - 1) & ~X["traded"][np.maximum(last_full, 0), used] & ~np.isfinite(cap_last)
    base = {"open": P["open"], "ffc": ffill_close(P["close"]), "fin": fin, "cost": P["cost"], "cash": P["cash"],
            "last": last_full - off, "alast": alast, "traded": traded, "synth": synth}
    out = {"B": base, "C": {**base, "open": np.where(traded, P["open"], np.nan).astype(np.float32)}}
    if X["cost"] is not None:
        c = X["cost"]
        lag = np.empty(P["cost"].shape, np.float32)
        for i in range(0, end, 256):
            r = np.arange(off + i, min(off + i + 256, off + end))
            lag[i:i + len(r)] = c["tab"][np.maximum(c["yi"][r] - 1, 0)[:, None], np.asarray(c["code"][r][:, c["col"][used]])]
        out["D"] = {**base, "cost": lag}
    return out


def _met(P: dict, Vs: list[np.ndarray], gross: list[float], paid: list[float]) -> dict:
    met = H.metrics(np.vstack(Vs), P["month_end"], P["cash_m"], P["bench_m"])
    met.update(gross=np.array(gross), paid=np.array(paid))
    return met


def grade_inputs(h1: dict, c1: dict, h15: dict, c15: dict, share: np.ndarray) -> dict:
    """The registered grade inputs (the same arithmetic as `hd_study.stage_run`)."""
    d1, d15 = h1["cagr"] - c1["cagr"], h15["cagr"] - c15["cagr"]
    half = h1["monthly"].shape[1] // 2
    dh1 = H.cagr_of(h1["monthly"][:, :half]) - H.cagr_of(c1["monthly"][:, :half])
    dh2 = H.cagr_of(h1["monthly"][:, half:]) - H.cagr_of(c1["monthly"][:, half:])
    with np.errstate(all="ignore"):
        ratio = h1["vol"] / c1["vol"]
    und = ~np.isfinite(ratio) | (c1["vol"] <= 0)
    x = {"match": float(np.median(share)), "undefined": float(und.mean()),
         "vol_ratio": float(np.median(ratio[~und])) if (~und).any() else float("nan"),
         "mdd_diff": float(np.median(h1["mdd"] - c1["mdd"])), "d1": float(np.median(d1)), "d15": float(np.median(d15)),
         "wins": int((d1 > 0).sum()), "n_paths": int(len(d1)), "h1": float(np.median(dh1)), "h2": float(np.median(dh2))}
    grade, why = H.grade(x)
    return {**x, "grade": grade, "why": why, "d_min": float(d1.min()), "d_max": float(d1.max()),
            "turnover_h": float(np.median(h1["gross"])), "turnover_c": float(np.median(c1["gross"])),
            "cagr_h": float(np.median(h1["cagr"])), "cagr_c": float(np.median(c1["cagr"]))}


# --------------------------------------------------------------------------- paths
def match_paths(P: dict, open_: np.ndarray, p0: int, p1: int, diag: bool = False):
    """The registered matching (same seeds, same order as `hd_study._chunk`) with a given open table for the
    'can be bought' rule. Returns the H-D and control holdings per path and month and, with diag, the counts."""
    months = P["months"]
    n = p1 - p0
    hold_h = [[None] * len(months) for _ in range(n)]
    hold_c = [[None] * len(months) for _ in range(n)]
    share = np.full((n, len(months)), np.nan)
    levels = np.zeros((n, 3))
    keys = ("kept", "new", "no_candidate", "contention", "not_buyable", "pick_stays", "ctrl_replaced_left", "ctrl_replaced_taken")
    cnt = {k: np.zeros(len(months)) for k in keys} if diag else None
    miss = [np.zeros(len(q["picks"])) for q in months] if diag else None
    for i, p in enumerate(range(p0, p1)):
        rng = np.random.default_rng(H.SEED + p)
        prev: dict[int, int] = {}
        for k, q in enumerate(months):
            picks = q["picks"]
            match, level = H.assign(picks, q["prep"], prev, rng)
            has_open = np.isfinite(open_[q["trade"]])
            now: dict[int, int] = {}
            for j, h in enumerate(picks.tolist()):
                c = match.get(h)
                if c is not None and (has_open[h] or h in prev) and (has_open[c] or prev.get(h) == c):
                    now[h] = c
                    levels[i, level[h]] += 1
                if diag:
                    if h in now:
                        cnt["kept" if prev.get(h) == c else "new"][k] += 1
                    else:
                        miss[k][j] += 1
                        if c is not None:
                            cnt["not_buyable"][k] += 1
                        else:
                            cnt["no_candidate" if not q["prep"][j][0][2] else "contention"][k] += 1
                    if h in prev:
                        cnt["pick_stays"][k] += 1
                        if match.get(h) != prev[h]:
                            cnt["ctrl_replaced_left" if prev[h] not in q["prep"][j][1][2] else "ctrl_replaced_taken"][k] += 1
            hold_h[i][k] = np.fromiter(now.keys(), int, len(now))
            hold_c[i][k] = np.sort(np.fromiter(now.values(), int, len(now)))
            if q["n_h"] > 0:
                share[i, k] = len(now) / q["n_h"]
            prev = now
    slots = max(sum(q["n_h"] for q in months), 1)
    return hold_h, hold_c, np.nanmean(share, axis=1), levels / slots, cnt, miss


def _chunk(job: tuple[int, int]) -> dict:
    P, L, a = _G["plan"], _G["ledger"], _G["args"]
    p0, p1 = job
    months = P["months"]
    trade = np.array([q["trade"] for q in months])
    n_slots = [q["n_h"] for q in months]
    res: dict = {"p0": p0}
    for var in [v for v in ("B", "C", "D") if v in L]:
        op = L["C"]["open"] if var == "C" else P["open"]
        if var == "D":
            hold_h, hold_c, share = res["_hold_h"], res["_hold_c"], res["share_B"]
        else:
            hold_h, hold_c, share, levels, cnt, miss = match_paths(P, op, p0, p1, diag=(var == "B"))
            res[f"share_{var}"] = share
            if var == "B":
                res.update(levels=levels, cnt=cnt, miss=miss, _hold_h=hold_h, _hold_c=hold_c)
        for mult in GRADE_MULTS:
            for side, hold in (("h", hold_h), ("c", hold_c)):
                Vs, g, pd_ = [], [], []
                for i in range(p1 - p0):
                    st = None
                    if var == "B" and mult == 1.0 and p0 + i < a.stat_paths:
                        st = res.setdefault(f"st_{side}", new_stats())
                    V, gr, pa = ref_account(hold[i], n_slots, trade, P["end_row"], L[var], mult, st)
                    Vs.append(V), g.append(gr), pd_.append(pa)
                res[f"{var}{side}{mult}"] = _met(P, Vs, g, pd_)
        res[f"share_{var}"] = share
    if a.repro_paths:  # the registered simulator on the same selections (variant A = the record)
        hold_h, hold_c = res["_hold_h"], res["_hold_c"]
        cols_h = [q["picks"] for q in months]
        sel_h = [np.array([np.isin(q["picks"], hold_h[i][k]) for i in range(p1 - p0)]).reshape(p1 - p0, len(q["picks"]))
                 for k, q in enumerate(months)]
        cols_c, sel_c = [], []
        for k in range(len(months)):
            u = np.unique(np.concatenate([hold_c[i][k] for i in range(p1 - p0)] + [np.zeros(0, int)])).astype(int)
            cols_c.append(u)
            sel_c.append(np.array([np.isin(u, hold_c[i][k]) for i in range(p1 - p0)]).reshape(p1 - p0, len(u)))
        for mult in GRADE_MULTS:
            res[f"Ah{mult}"] = S._sim(P, sel_h, cols_h, mult)
            res[f"Ac{mult}"] = S._sim(P, sel_c, cols_c, mult)
    del res["_hold_h"], res["_hold_c"]
    return res


def _cat(parts: list[dict], key: str) -> dict:
    return {k: np.concatenate([np.atleast_1d(r[key][k]) for r in parts]) for k in ("cagr", "mdd", "vol", "sharpe", "sortino", "beta", "monthly", "gross", "paid")}


def _per_rebalance(st: dict, n_acc: int) -> dict:
    out = {k: float(v) for k, v in st.items()}
    out["accounts"] = n_acc
    return out


# --------------------------------------------------------------------------- stages
def stage_accounts(a, X: dict, P: dict) -> dict:
    out = Path(a.out) / "audit"
    months = P["months"]
    trade = np.array([q["trade"] for q in months])
    n_slots = [q["n_h"] for q in months]
    L = ledger_arrays(P, X)
    _G.update(plan=P, ledger=L, args=a)
    S._G["plan"] = P
    res: dict = {"zero_or_negative_prices": {"close": int((P["close"] <= 0).sum()), "open": int((P["open"] <= 0).sum())},
                 "array": {"rows": int(P["end_row"]), "columns": int(len(P["used"])),
                           "close_gap_cells": int((~L["B"]["fin"][1:] & L["B"]["fin"][:-1]).sum()),
                           "open_missing_with_close": int((~np.isfinite(P["open"]) & L["B"]["fin"]).sum()),
                           "untraded_with_open": int((np.isfinite(P["open"]) & ~L["B"]["traded"]).sum()),
                           "series_end_inside": int((L["B"]["last"] < P["end_row"] - 1).sum()),
                           "ends_only_in_array": int(((L["B"]["alast"] < P["end_row"] - 1) & (L["B"]["last"] >= P["end_row"])).sum()),
                           "delisting_bars": int(L["B"]["synth"].sum())}}
    # reference accounts: registered simulator vs the ledger
    rows = []
    pub = pd.read_csv(Path(a.out) / "publish" / "accounts.csv") if (Path(a.out) / "publish" / "accounts.csv").exists() else None
    stats = {}
    for key, lab in (("picks", "H-D 전체 계좌"), ("base", "잔차 모멘텀 계좌"), ("mom", "단순 12-1 모멘텀 계좌")):
        hold = [q[key] for q in months]
        one = ([np.ones((1, len(q[key])), bool) for q in months], hold)
        for mult in S.ALL_MULTS:
            met = S._sim(P, *one, mult)
            r = {"account": lab, "cost_mult": mult, "simulator": "A 등록된 계산", **S._row(met, 0), "turnover": float(met["gross"][0]),
                 "cost_paid": float(met["paid"][0])}
            if pub is not None:
                m = pub[(pub["account"] == lab) & (pub["cost_mult"] == mult)]
                r["published_cagr"] = float(m["cagr"].iloc[0]) if len(m) else np.nan
            rows.append(r)
            for var in [v for v in ("B", "C", "D") if v in L]:
                st = stats.setdefault(lab, new_stats()) if (var == "B" and mult == 1.0) else None
                V, g, pa = ref_account(hold, n_slots, trade, P["end_row"], L[var], mult, st)
                met = _met(P, [V], [g], [pa])
                rows.append({"account": lab, "cost_mult": mult, "simulator": f"{var} {VARIANTS[var]}", **S._row(met, 0),
                             "turnover": g, "cost_paid": pa})
        log(f"  {lab}: 계산 끝")
    pd.DataFrame(rows).to_csv(out / "reference_accounts.csv", index=False)
    res["reference_stats"] = {k: _per_rebalance(v, 1) for k, v in stats.items()}
    # paths
    n_paths = a.paths
    jobs = [(p, min(p + a.chunk, n_paths)) for p in range(0, n_paths, a.chunk)]
    parts = []
    if a.workers > 1 and "fork" in mp.get_all_start_methods():
        with mp.get_context("fork").Pool(a.workers) as pool:
            for r in pool.imap(_chunk, jobs):
                parts.append(r)
                log(f"  경로 {min(r['p0'] + a.chunk, n_paths)}/{n_paths}")
    else:
        for j in jobs:
            parts.append(_chunk(j))
            log(f"  경로 {j[1]}/{n_paths}")
    parts.sort(key=lambda r: r["p0"])
    side = {}
    names = (["A"] if a.repro_paths else []) + [v for v in ("B", "C", "D") if v in L]
    for var in names:
        share = np.concatenate([r["share_C" if var == "C" else "share_B"] for r in parts])
        acc = {f"{s}{m}": _cat(parts, f"{var}{s}{m}") for s in "hc" for m in GRADE_MULTS}
        side[var] = grade_inputs(acc["h1.0"], acc["c1.0"], acc["h1.5"], acc["c1.5"], share)
        side[var]["delta_paths"] = (acc["h1.0"]["cagr"] - acc["c1.0"]["cagr"]).tolist()
    res["side"] = {k: {kk: vv for kk, vv in v.items() if kk != "delta_paths"} for k, v in side.items()}
    pp = Path(a.out) / "publish" / "paths.csv"
    if a.repro_paths and pp.exists():
        old = pd.read_csv(pp)["delta_x1.0"].to_numpy()[:n_paths]
        res["repro_paths_max_abs"] = float(np.abs(old - np.array(side["A"]["delta_paths"])).max())
    pd.DataFrame({"path": np.arange(n_paths), **{f"delta_{k}": v["delta_paths"] for k, v in side.items()}}).to_csv(out / "paths_audit.csv", index=False)
    n_stat = min(a.stat_paths, n_paths)
    for s, lab in (("h", "H-D(p)"), ("c", "대조군(p)")):
        tot = new_stats()
        for r in parts:
            if f"st_{s}" in r:
                for k, v in r[f"st_{s}"].items():
                    tot[k] = min(tot[k], v) if k == "min_cash" else (max(tot[k], v) if k == "borrow_max" else tot[k] + v)
        res.setdefault("path_stats", {})[lab] = _per_rebalance(tot, n_stat)
    # matching diagnostics (variant B = the registered matching)
    cnt = {k: sum(r["cnt"][k] for r in parts) for k in parts[0]["cnt"]}
    miss = [sum(r["miss"][k] for r in parts) / n_paths for k in range(len(months))]
    planned = np.array(n_slots, float) * n_paths
    res["matching"] = {"planned_slots": float(planned.sum()), **{k: float(v.sum() / planned.sum()) for k, v in cnt.items()},
                       "levels": [float(v) for v in np.median(np.concatenate([r["levels"] for r in parts]), 0)]}
    pd.DataFrame({"signal_month": [q["m"] for q in months], "n_H": n_slots, **{k: v / n_paths for k, v in cnt.items()}}).to_csv(out / "matching_by_month.csv", index=False)
    res["unmatched"] = unmatched_profile(a, P, L["B"], miss)
    (out / "accounts.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def unmatched_profile(a, P: dict, A: dict, miss: list[np.ndarray]) -> dict:
    """Picks weighted by how often they stayed without a pair: features at the signal date and the next month's
    return (trade-day open to the next trade-day open), against the picks weighted by how often they were held."""
    sig = S._read(Path(a.out) / "signals.parquet")
    months = P["months"]
    feats = ("D", "M", "cap", "dv", "ivol63", "beta252")
    acc = {f: [0.0, 0.0] for f in feats}
    wsum = [0.0, 0.0]
    dif, ret_all = [], []
    by = {m: g.sort_values("col") for m, g in sig.groupby("m", sort=True)}
    for k, q in enumerate(months):
        if not len(q["picks"]):
            continue
        g = by[q["m"]]
        ms = S.month_sets(g)
        Sx = ms["S"]
        gp = g.iloc[ms["picks"]]
        u, w = miss[k], 1.0 - miss[k]
        for f in feats:
            x = g[f].to_numpy()
            pr = np.full(len(g), np.nan)
            pr[Sx] = H.pct_rank(x[Sx])
            v = pr[ms["picks"]]
            ok = np.isfinite(v)
            acc[f][0] += float((v * w)[ok].sum())
            acc[f][1] += float((v * u)[ok].sum())
        wsum[0] += float(w.sum())
        wsum[1] += float(u.sum())
        b = q["trade"]
        e = months[k + 1]["trade"] if k + 1 < len(months) else P["end_row"] - 1
        c = q["picks"]
        o0 = P["open"][b, c].astype(float)
        o1 = np.where(np.isfinite(P["open"][e, c]), P["open"][e, c].astype(float), A["ffc"][e, c])
        with np.errstate(all="ignore"):
            r = o1 / o0 - 1.0
        ok = np.isfinite(r)
        if ok.any() and u[ok].sum() > 0 and w[ok].sum() > 0:
            dif.append(float((r * u)[ok].sum() / u[ok].sum() - (r * w)[ok].sum() / w[ok].sum()))
            ret_all.append(float(r[ok].mean()))
        del gp
    d = np.array(dif)
    return {"percentile_in_universe": {f: {"held": acc[f][0] / max(wsum[0], 1e-300), "unmatched": acc[f][1] / max(wsum[1], 1e-300)} for f in feats},
            "next_month_return_unmatched_minus_held": {"mean_monthly": float(d.mean()) if len(d) else None,
                                                       "t": float(d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))) if len(d) > 2 else None,
                                                       "months": int(len(d))},
            "unmatched_share": wsum[1] / max(wsum[0] + wsum[1], 1e-300)}


def stage_months(a, X: dict) -> dict:
    """Per signal month: the size of each set (G43), calendar (G44), stale month ends (G45), 'last two bars' (G35)."""
    out = Path(a.out) / "audit"
    sig = S._read(Path(a.out) / "signals.parquet")
    dates = X["dates"]
    mid, last, labels = S.month_table(dates)
    fin = np.isfinite(X["close"])
    T = fin.shape[0]
    last_full = np.where(fin.any(0), T - 1 - np.argmax(fin[::-1], axis=0), -1)
    ends_early = last_full < T - 1
    fin_last = fin[last]  # month × stock: a close on the month's last day
    any_m = np.zeros_like(fin_last)
    for m in range(len(last)):
        any_m[m] = fin[np.flatnonzero(mid == m)].any(0)
    rows = []
    prev_S: set = set()
    sets = {}
    for m, g in sig.groupby("m", sort=True):
        g = g.sort_values("col")
        ms = S.month_sets(g)
        sets[int(m)] = set(g["col"].to_numpy()[ms["S"]].tolist())
    for m, g in sig.groupby("m", sort=True):
        m = int(m)
        t = int(g["t"].iloc[0])
        g = g.sort_values("col")
        ms = S.month_sets(g)
        D, M = np.isfinite(g["D"].to_numpy()), np.isfinite(g["M"].to_numpy())
        pool = g["col"].to_numpy()[ms["pool"]]
        w = slice(max(m - 36, 0), m + 1)
        st = (any_m[w][:, pool] & ~fin_last[w][:, pool]).sum() / max(any_m[w][:, pool].sum(), 1) if len(pool) else np.nan
        # names the panel's 'never buy on the last two bars' rule removed at t although they were eligible three bars before the end
        n_after_t = fin[t:].sum(0)
        blocked = ends_early & fin[t] & (n_after_t <= 2) & ~X["elig"][t]
        was = np.zeros(len(blocked), bool)
        for c in np.flatnonzero(blocked):
            bars = np.flatnonzero(fin[:last_full[c] + 1, c])
            if len(bars) >= 3:
                was[c] = X["elig"][bars[-3], c]
        cur = sets[m]
        rows.append({"signal_month": labels[m], "return_month": labels[m + 1] if m + 1 < len(labels) else "", "m": m,
                     "signal_date": str(dates[t].date()), "is_calendar_month_end_trading_day": bool(t == last[m]),
                     "trading_days": int((mid == m).sum()), "eligible": int(len(g)), "eligible_prev_day": int(X["elig"][t - 1].sum()),
                     "eligible_next_day": int(X["elig"][t + 1].sum()) if t + 1 < T else -1,
                     "D_valid": int(D.sum()), "M_valid": int(M.sum()), "both": int(len(ms["S"])), "pool": int(len(ms["pool"])), "n_H": int(ms["n_h"]),
                     "D_only_missing": int((M & ~D).sum()), "M_only_missing": int((D & ~M).sum()),
                     "in_S_not_prev": int(len(cur - sets.get(m - 1, set()))), "in_S_not_next": int(len(cur - sets.get(m + 1, cur))),
                     "median_valid_days": float(np.nanmedian(g["valid_days"])), "stale_month_end_share_pool": float(st),
                     "last_two_bars_removed": int((blocked & was).sum())})
    df = pd.DataFrame(rows)
    med = df["both"].rolling(13, center=True, min_periods=5).median()
    df["both_vs_neighbours"] = df["both"] / med
    df.to_csv(out / "months.csv", index=False)
    spikes = df[(df["both_vs_neighbours"] > 1.15) | (df["both_vs_neighbours"] < 0.85)]
    elig_days = X["elig"].sum(1)
    near = {}
    for _, r in spikes.iterrows():
        t = int(np.flatnonzero(dates == pd.Timestamp(r["signal_date"]))[0])
        near[r["signal_month"]] = {"eligible_by_day_t-10..t+10": [int(v) for v in elig_days[max(t - 10, 0):t + 11]]}
    res = {"months": int(len(df)), "spikes": spikes.drop(columns=["m"]).to_dict("records"), "spike_days": near,
           "last_two_bars_removed_total": int(df["last_two_bars_removed"].sum()), "S_total": int(df["both"].sum()),
           "stale_month_end_share_pool_mean": float(df["stale_month_end_share_pool"].mean()),
           "not_month_end_signal_dates": int((~df["is_calendar_month_end_trading_day"]).sum())}
    (out / "months.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def stage_source(a, X: dict, P: dict) -> dict:
    """Counts in the original CRSP rows of the stocks the accounts could hold, 1994–2023, and of the rows held by
    the H-D full account."""
    from . import crsp
    out = Path(a.out) / "audit"
    dates = X["dates"]
    used, off, end = P["used"], P["off"], P["end_row"]
    perm = {str(int(p)): i for i, p in enumerate(X["permno"][used])}
    held = np.zeros((end, len(used)), bool)
    months = P["months"]
    for k, q in enumerate(months):
        e = months[k + 1]["trade"] if k + 1 < len(months) else end
        held[q["trade"]:e, q["picks"]] = True
    meta = json.loads((Path(a.panel) / "meta.json").read_text(encoding="utf-8"))
    files = [Path(a.src) / f for f in meta["files"]] if meta.get("files") else crsp.source_files(Path(a.src))
    parts = []
    for f in files:
        df = crsp.read_block(f, set(perm), columns=["PERMNO", "date", "SHRCD", "EXCHCD", "PRC", "RET", "OPENPRC", "VOL", "CFACPR", "DLSTCD", "DLRET"])
        parts.append(df.drop(columns=["SHRCD", "EXCHCD"]))
    df = pd.concat(parts, ignore_index=True).drop_duplicates(["PERMNO", "date"], keep="last").sort_values(["PERMNO", "date"]).reset_index(drop=True)
    row = dates.get_indexer(df["date"])
    df["row"] = row - off
    df["col"] = df["PERMNO"].map(perm).astype(int)
    first = ~df["PERMNO"].duplicated()
    prev_row = df.groupby("PERMNO")["row"].shift(1)
    gap = (~first) & (df["row"] - prev_row > 1)
    with np.errstate(all="ignore"):
        px = (df["PRC"].abs() / df["CFACPR"])
        gap_ret = px / px.groupby(df["PERMNO"]).shift(1) - 1.0
    inside = (df["row"] >= 1) & (df["row"] < end)
    h = np.zeros(len(df), bool)
    ii = np.flatnonzero(inside.to_numpy())
    h[ii] = held[df["row"].to_numpy()[ii], df["col"].to_numpy()[ii]]
    lastrow = ~df["PERMNO"].duplicated(keep="last")
    dl = lastrow & (df["DLSTCD"] >= 200)
    perf = (df["DLSTCD"] == 500) | ((df["DLSTCD"] >= 520) & (df["DLSTCD"] <= 584))

    def count(mask) -> dict:
        m = mask.to_numpy() if hasattr(mask, "to_numpy") else mask
        return {"all": int((m & inside.to_numpy()).sum()), "held_by_hd": int((m & h).sum())}
    res = {"rows": count(pd.Series(True, index=df.index)),
           "return_missing_not_first_row": count(df["RET"].isna() & ~first),
           "price_missing": count(df["PRC"].isna()),
           "no_trade_day_midpoint": count(df["PRC"] < 0),
           "traded_but_open_missing": count((df["PRC"] > 0) & df["OPENPRC"].isna()),
           "traded_but_volume_zero_or_missing": count((df["PRC"] > 0) & ~(df["VOL"] > 0)),
           "row_gaps": count(gap),
           "row_gap_price_change_abs_mean": float(gap_ret[gap & inside].abs().mean()) if (gap & inside).any() else None,
           "row_gap_price_change_mean": float(gap_ret[gap & inside].mean()) if (gap & inside).any() else None,
           "row_gap_day_return_mean": float(df["RET"][gap & inside].mean()) if (gap & inside).any() else None,
           "delistings": count(dl), "delisting_return_missing": count(dl & df["DLRET"].isna()),
           "delisting_return_missing_performance": count(dl & df["DLRET"].isna() & perf),
           "delisting_return_mean": float(df["DLRET"][dl & inside].mean()) if (dl & inside).any() else None,
           "duplicate_rows_dropped": int(sum(len(p) for p in parts) - len(df))}
    (out / "source.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    return res


def fingerprint(a) -> dict:
    sig = S._read(Path(a.out) / "signals.parquet")
    hsh = hashlib.sha256()
    for c in ("m", "col", "D", "M"):
        hsh.update(np.ascontiguousarray(sig[c].to_numpy()).tobytes())
    files = {}
    for f in ([Path(a.out) / "signals.parquet", Path(a.out) / "sic2.parquet"] + ([Path(a.eligible)] if a.eligible else [])
              + ([Path(a.panel) / n for n in ("close.parquet", "open.parquet", "extra_raw_close.parquet")] if a.panel else [])):
        if f.exists():
            files[f.name] = {"bytes": f.stat().st_size, "modified": pd.Timestamp(f.stat().st_mtime, unit="s").isoformat()}
    return {"signals_rows": int(len(sig)), "signals_sha256_m_col_D_M": hsh.hexdigest(), "files": files}


def stage_report(a) -> None:
    out = Path(a.out) / "audit"
    acc = json.loads((out / "accounts.json").read_text(encoding="utf-8")) if (out / "accounts.json").exists() else None
    if acc is None:
        return
    pub = Path(a.out) / "publish" / "summary.json"
    rows = []
    if pub.exists():
        s = json.loads(pub.read_text(encoding="utf-8"))
        x = s["inputs"]
        rows.append({"계산": "기존 결과 (publish, 2026-12-16)", "등급": s["grade"], "짝지은 비율": x["match"], "Δ 중앙값": x["d1"],
                     "Δ ×1.5": x["d15"], "이긴 경로": x["wins"], "경로": x["n_paths"], "앞 절반": x["h1"], "뒤 절반": x["h2"],
                     "변동성 비": x["vol_ratio"], "MDD 차이": x["mdd_diff"], "회전율 H-D": s["turnover"][0], "회전율 대조군": s["turnover"][1]})
    lab = {"A": "A 등록된 계산 다시", **{k: f"{k} {v}" for k, v in VARIANTS.items()}}
    for k, x in acc["side"].items():
        rows.append({"계산": lab[k], "등급": x["grade"], "짝지은 비율": x["match"], "Δ 중앙값": x["d1"], "Δ ×1.5": x["d15"],
                     "이긴 경로": x["wins"], "경로": x["n_paths"], "앞 절반": x["h1"], "뒤 절반": x["h2"], "변동성 비": x["vol_ratio"],
                     "MDD 차이": x["mdd_diff"], "회전율 H-D": x["turnover_h"], "회전율 대조군": x["turnover_c"]})
    pd.DataFrame(rows).to_csv(out / "side_by_side.csv", index=False)
    log("나란히 보기:\n" + pd.DataFrame(rows).to_string(index=False))


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("panel", "src", "eligible", "cost"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--out", required=True, help="hd_round1 폴더 (signals.parquet와 publish/가 있는 곳)")
    ap.add_argument("--stage", default="accounts,months,source,report")
    ap.add_argument("--paths", type=int, default=H.N_PATHS)
    ap.add_argument("--stat-paths", type=int, default=100, help="사건 수를 세는 경로 수 (앞에서부터)")
    ap.add_argument("--chunk", type=int, default=25)
    ap.add_argument("--workers", type=int, default=max(1, min(8, (mp.cpu_count() or 2) - 1)))
    ap.add_argument("--no-repro-paths", dest="repro_paths", action="store_false", help="등록된 계산을 경로마다 다시 돌리지 않음")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    stages = [s.strip() for s in a.stage.split(",") if s.strip()]
    out = Path(a.out) / "audit"
    out.mkdir(parents=True, exist_ok=True)
    if not (Path(a.out) / "signals.parquet").exists() and not (Path(a.out) / "signals.pkl").exists():
        raise FileNotFoundError("signals 파일이 없습니다. 본 실험의 결과 폴더를 --out으로 주세요.")
    X = S.inputs(a)
    (out / "inputs.json").write_text(json.dumps(fingerprint(a), ensure_ascii=False, indent=1), encoding="utf-8")
    P = S.build_plan(a, X) if any(s in stages for s in ("accounts", "source")) else None
    if "accounts" in stages:
        stage_accounts(a, X, P)
    if "months" in stages:
        stage_months(a, X)
    if "source" in stages and a.src and not a.dry:
        stage_source(a, X, P)
    if "report" in stages:
        stage_report(a)


if __name__ == "__main__":
    import sys
    main(sys.argv[1:])
