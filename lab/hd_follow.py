"""H-D follow-up (DECISIONS 103): does the result survive my order size and other trading filters?

Spec: docs/research/lab/2026-12-18_hd_followup_design.md, fixed before any return was seen. Signals (D, M), calipers,
seeds and grade thresholds are the registered ones of the first experiment. CRSP never leaves the user's Drive:
run this in Colab (colab/hd_follow.ipynb). `publish/` holds aggregated results only.

Stages (--stage, comma separated, in this order; each refuses to run when an earlier stop condition fired):
  universe  the eligible lists: the stored one with the repaired dollar-volume rule (F0) and, from the registered
            screen code, the lists with a lower price floor (F1) and an order-size floor (F2). P1 · P2 · P5.
  f00       F0-0: stored list and signals, the audit's ledger B → must reproduce +3.6116 %p (else stop)
  f01       F0-1: repaired list, signals again, ledger B, registered matching → '정정 후 유지' or stop
  signals   the 13 signal sets (F0; six lists × stage 1 = factors of the F0 list, stage 2 = factors of the list). P4
  ledger    F0-2 … F2 in the fixed-slot ledger (lab/hd_ledger.py): matching R and K, seven accounts per path
  report    grades, feasibility, filter effects, axis wording, figures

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
from . import hd_ledger as G
from . import hd_study as S

FX = 1450.0  # won per dollar, fixed (design §1)
LS = {"L1": 1_000_000 / FX, "L10": 10_000_000 / FX}  # 100만 원, 1,000만 원 per stock
L_KO = {"L1": "100만 원", "L10": "1,000만 원"}
PS = (0.005, 0.01)
MULTS = (0.0, 1.0, 1.5, 2.0)  # + last year's cost table at × 1 ('lag')
TARGET_B, TARGET_TOL, KEEP_TOL = 0.03611600248532154, 1e-6, 0.005
MIN_VALID, WINDOW = 15, 21
HYG = {"h_history": 12, "h_illiquid": 20, "h_liquidity": 1}
PRICE_FLOORS = (5.0, 3.0, 1.0)
RECOMPUTE_MAX = 1e-4  # share of the stored list's cells the registered screen code may differ by (P1)
CHECK_END = 2023  # last year of the stored eligible list; the comparison ends there and 2024 stays on hold
U_MAX, U_GAP, E_MIN = 0.05, 0.02, 0.01
ACCOUNTS = ("HR", "CR", "HK", "CK", "H", "XR", "XK")  # XR / XK: the R and the K control of the common slots
log = S.log
_G: dict = {}


def floor_name(v: float) -> str:
    return f"V{int(round(v / 1000))}k"


def cells() -> dict[str, tuple[float, float]]:
    """Eligible lists: name → (price floor in dollars, ADV21 floor in dollars)."""
    out = {"F0": (5.0, 1e6), "P3": (3.0, 1e6), "P1": (1.0, 1e6)}
    for L in LS.values():
        for p in PS:
            out[floor_name(L / p)] = (5.0, L / p)
    return out


def configs() -> list[dict]:
    """The 31 ledger runs. set = the signal set, base = the F0-4 run a filter effect is measured against."""
    out = [{"row": "F0-2", "id": "F0-2", "set": "F0", "L": "L1", "p": None, "whole": False},
           *[{"row": "F0-3", "id": f"F0-3·{L}", "set": "F0", "L": L, "p": None, "whole": True} for L in LS]]
    out += [{"row": "F0-4", "id": f"F0-4·{L}·{p}", "set": "F0", "L": L, "p": p, "whole": True} for L in LS for p in PS]
    for cell in ("P3", "P1"):
        out += [{"row": "F1", "id": f"F1·{cell}·{L}·{p}·{s}단계", "set": f"{cell}@{s}", "cell": cell, "stage": s, "L": L, "p": p,
                 "whole": True, "base": f"F0-4·{L}·{p}"} for L in LS for p in PS for s in (1, 2)]
    out += [{"row": "F2", "id": f"F2·{L}·{p}·{s}단계", "set": f"{floor_name(LS[L] / p)}@{s}", "cell": floor_name(LS[L] / p), "stage": s,
             "L": L, "p": p, "whole": True, "base": f"F0-4·{L}·{p}"} for L in LS for p in PS for s in (1, 2)]
    return out


def set_names() -> list[str]:
    return ["F0"] + [f"{c}@{s}" for c in cells() if c != "F0" for s in (1, 2)]


# --------------------------------------------------------------------------- status (stop conditions)
def status(a) -> dict:
    f = Path(a.out) / "status.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def set_status(a, **kw) -> dict:
    st = status(a)
    st.update(kw)
    (Path(a.out) / "status.json").write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    return st


# --------------------------------------------------------------------------- inputs
def adv21(close: np.ndarray, dv: np.ndarray):
    """Mean raw dollar volume of the last 21 dates that have any price at all, over the days the stock has a price
    (a day with a price and no volume counts as 0, as in lab/data.level_dollar_volume). Returns (mean, number of
    days, date has a price). On a date without prices the value of the date before is carried."""
    fin = np.isfinite(close)
    valid = fin.any(1)
    rows = np.flatnonzero(valid)
    T, N = close.shape
    out = np.full((T, N), np.nan, np.float32)
    cnt = np.zeros((T, N), np.uint8)
    for c0 in range(0, N, 1024):
        f = fin[rows, c0:c0 + 1024]
        cs = np.cumsum(np.where(f, np.nan_to_num(dv[rows, c0:c0 + 1024].astype(float)), 0.0), axis=0)
        cn = np.cumsum(f, axis=0, dtype=np.int32)
        cs[WINDOW:] -= cs[:-WINDOW].copy()
        cn[WINDOW:] -= cn[:-WINDOW].copy()
        with np.errstate(all="ignore"):
            out[rows, c0:c0 + 1024] = np.where(cn > 0, cs / np.maximum(cn, 1), np.nan)
        cnt[rows, c0:c0 + 1024] = cn
    for r in np.flatnonzero(~valid):
        if r > 0:
            out[r], cnt[r] = out[r - 1], cnt[r - 1]
    return out, cnt, valid


def passes(adv: np.ndarray, cnt: np.ndarray, valid: np.ndarray, floor: float) -> np.ndarray:
    """The repaired dollar-volume rule: at least 15 of the 21 days with a price and a mean at or above the floor;
    everything else fails (the stored rule let a stock through when the mean could not be formed)."""
    with np.errstate(all="ignore"):
        return (cnt >= MIN_VALID) & (adv >= floor) & valid[:, None]


def light_panel(dates, stocks: list[str], close, member, rawc, rawv):
    from .data import BENCHMARK, Panel
    cols = list(stocks) + [BENCHMARK]
    fr = lambda x, fill: pd.DataFrame(np.column_stack([x, np.full(len(dates), fill)]), index=dates, columns=cols)  # noqa: E731
    c = fr(np.asarray(close, float), np.nan)
    return Panel(open=c, high=c, low=c, close=c, volume=c, kind="crsp", eligible=fr(member, False).astype(bool),
                 extra={"raw_close": fr(np.asarray(rawc, float), np.nan), "raw_volume": fr(np.asarray(rawv, float), np.nan)})


def hygiene_parts(panel, stocks: list[str]) -> dict:
    """Membership, the registered hygiene screens (True = excluded) and the price level, by the registered code
    (lab/screens.py, as lab/basis_study.eligible_parts uses it), in the given column order."""
    from . import screens
    from .data import level_close
    out = {"member": panel.eligible.reindex(index=panel.close.index, columns=panel.close.columns, fill_value=False)
           .astype(bool)[stocks].to_numpy()}
    for k, v in HYG.items():
        out[k] = (screens.ALL_SCREENS[k].compute(panel, v).astype("float64").fillna(0.0) > 0.5)[stocks].to_numpy()
    lvl = level_close(panel)[stocks]
    for x in PRICE_FLOORS:  # `screens._h_price`: excluded where the price level is below the floor
        out[f"lt{x:g}"] = (lvl < x).to_numpy()
    return out


def old_list(pt: dict) -> np.ndarray:
    return pt["member"] & ~pt["h_history"] & ~pt["h_illiquid"] & ~pt["h_liquidity"] & ~pt["lt5"]


def dry_inputs() -> dict:
    X = S.dry_inputs()
    rng = np.random.default_rng(11)
    T, N = X["close"].shape
    f = np.ones((T, N), np.float32)
    f[:900, ::7] = 2.0  # a 2-for-1 split: before it the raw price is twice the adjusted one
    scale = rng.lognormal(0.3, 1.2, N)
    X["rawc"] = (X["close"] * f).astype(np.float32)
    X["dv"] = (X["dv"] * scale[None, :]).astype(np.float32)
    X["member"] = X["elig"]
    stocks = [str(p) for p in X["permno"]]
    with np.errstate(all="ignore"):
        rawv = np.where(X["rawc"] > 0, X["dv"] / X["rawc"], 0.0)
    X["parts"] = hygiene_parts(light_panel(X["dates"], stocks, X["close"], X["member"], X["rawc"], rawv), stocks)
    X["elig"] = old_list(X["parts"])  # the 'stored' list of the dry run
    return X


def inputs(a) -> dict:
    if a.dry:
        X = dry_inputs()
        r1 = Path(a.round1)
        r1.mkdir(parents=True, exist_ok=True)
        S.stage_signals(SimpleNamespace(out=str(r1), dry=True), X)
        return X
    X = S.crsp_inputs(SimpleNamespace(panel=a.panel, eligible=a.eligible, cost=a.cost, out=a.round1))
    if X["sic2"] is None:
        raise FileNotFoundError(f"{a.round1}/sic2.parquet가 없습니다 (첫 실험의 결과 폴더를 --round1로 주세요).")
    df = pd.read_parquet(Path(a.panel) / "extra_raw_close.parquet")
    X["rawc"] = df.reindex(index=X["dates"], columns=labels_of(df.columns, X["permno"])).to_numpy(dtype=np.float32)
    return X


def labels_of(columns, permno: np.ndarray) -> list:
    """The frame's own column labels of the given PERMNOs (a PERMNO the frame does not have keeps its text form)."""
    from .data import BENCHMARK
    lab = {int(c): c for c in columns if str(c) != BENCHMARK}
    return [lab.get(int(p), str(p)) for p in permno]


def crsp_parts(a, X: dict) -> dict:
    pdir = Path(a.panel)
    from .data import Panel
    close = pd.read_parquet(pdir / "close.parquet")
    panel = Panel(open=close, high=close, low=close, close=close, volume=close, kind="crsp",
                  eligible=pd.read_parquet(pdir / "eligible.parquet"),
                  extra={k: pd.read_parquet(pdir / f"extra_{k}.parquet") for k in ("raw_close", "raw_volume")})
    return hygiene_parts(panel, labels_of(close.columns, X["permno"]))


# --------------------------------------------------------------------------- stage: universe
def stage_universe(a, X: dict) -> None:
    out = Path(a.out) / "universe"
    pub = Path(a.out) / "publish"
    first = None
    if (out / "cells.npz").exists():
        prev = json.loads((pub / "universe.json").read_text(encoding="utf-8")) if (pub / "universe.json").exists() else {}
        if "check_range" in prev:
            return
        # a run made before the check was limited to the stored list's years (2026-12-18): keep what it found, check again
        first = {k: prev.get(k) for k in ("recompute_ok", "recomputed_differs", "recomputed_differs_share", "recomputed_differs_by_year")}
    out.mkdir(parents=True, exist_ok=True)
    pub.mkdir(parents=True, exist_ok=True)
    dates = X["dates"]
    years = dates.year.to_numpy()
    adv, cnt, valid = adv21(X["close"], X["dv"])
    stored = X["elig"]
    fix1m = passes(adv, cnt, valid, 1e6)
    lists = {"F0": stored & fix1m}  # the repaired rule only removes names (it equals the stored rule where that one could be formed)
    by_year = lambda m: {int(y): int(m[years == y].sum()) for y in np.unique(years)}  # noqa: E731
    res = {"no_price_dates": [str(d.date()) for d in dates[~valid]], "stored_cells": int(stored.sum()),
           "removed_by_repair": int((stored & ~fix1m).sum()), "removed_by_repair_by_year": by_year(stored & ~fix1m),
           "removed_few_days": int((stored & (cnt < MIN_VALID)).sum()), "removed_low_volume": int((stored & (cnt >= MIN_VALID) & ~fix1m).sum()),
           "p5": "패널은 매일 시총 상위 3,000종목만 담고 있어 필터를 풀어도 그 밖의 종목은 들어오지 않습니다."}
    log(f"P1: 가격 없는 날짜 {len(res['no_price_dates'])}개, 고친 규칙으로 빠지는 종목 · 일 {res['removed_by_repair']:,} / {res['stored_cells']:,}")
    pt = X["parts"] if a.dry else crsp_parts(a, X)
    re_old = old_list(pt)
    # The stored list covers the panel's start to CHECK_END (its file ends there). Inside that range every difference counts,
    # in both directions, so a date or a stock the recomputed list lacks is a difference; later years stay on hold.
    cover = (years <= CHECK_END)[:, None]
    diff_all = re_old != stored
    diff = diff_all & cover
    lost, extra = stored & ~re_old & cover, re_old & ~stored & cover
    res.update(check_range=[str(dates[0].date()), str(dates[years <= CHECK_END][-1].date())],
               recomputed_differs=int(diff.sum()), recomputed_differs_share=float(diff.sum() / max(stored.sum(), 1)),
               recomputed_differs_by_year=by_year(diff),
               recomputed_missing=int(lost.sum()), recomputed_extra=int(extra.sum()),
               recomputed_missing_dates=int((stored.any(1) & ~re_old.any(1) & cover[:, 0]).sum()),
               recomputed_missing_stocks=int(((stored & cover).any(0) & ~(re_old & cover).any(0)).sum()),
               differs_after_check_range=int((diff_all & ~cover).sum()))
    if first is not None:
        res["first_check"] = {**first, "why": "저장된 목록은 2023-12에 끝나는데 2024년까지 비교했습니다. 차이는 모두 2024년 칸이었습니다."}
    res["recompute_ok"] = res["recomputed_differs_share"] <= RECOMPUTE_MAX
    log(f"P1: 등록 코드로 다시 만든 예전 목록과 저장된 목록의 차이 {res['recomputed_differs']:,}칸 ({res['recomputed_differs_share']:.4%})"
        + ("" if res["recompute_ok"] else " → F1 · F2를 돌리지 않습니다"))
    base = pt["member"] & ~pt["h_history"] & ~pt["h_illiquid"]
    for name, (price, floor) in cells().items():
        if name != "F0":
            lists[name] = base & ~pt[f"lt{price:g}"] & passes(adv, cnt, valid, floor) & cover  # nothing after CHECK_END, like the stored list
    res["f0_vs_recomputed"] = int(((lists["F0"] != (base & ~pt["lt5"] & fix1m)) & cover).sum())
    res["mean_names"] = {k: float(v.sum(1)[years >= 1994].mean()) for k, v in lists.items()}
    res["mean_names_by_year"] = {k: {int(y): float(v[years == y].sum(1).mean()) for y in np.unique(years)} for k, v in lists.items()}
    res["p2"] = cost_coverage(a)
    np.savez_compressed(out / "cells.npz", **lists)
    (pub / "universe.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    set_status(a, recompute_ok=bool(res["recompute_ok"]), p2_ok=bool(res["p2"]["ok"]), p2_why=res["p2"]["why"])
    for k, v in res["mean_names"].items():
        log(f"  목록 {k}: 하루 평균 {v:,.0f}종목")
    log("P2: " + res["p2"]["why"])


def cost_coverage(a) -> dict:
    """P2: does the cost table have its own observations for stocks under $5 (price bucket 0) in every year?"""
    if a.dry:
        return {"ok": True, "why": "가짜 자료 (비용 고정)"}
    f = Path(a.cost) / "cells.csv"
    if not f.exists():
        return {"ok": False, "why": f"{f.name}이 비용표 폴더에 없어 $5 미만 구간의 관측 수를 확인하지 못했습니다 → F1 보류"}
    c = pd.read_csv(f)
    c = c[(c["year"] >= 1994) & (c["year"] <= 2023) & (c["cap_b"] <= 3)]
    low = c[c["price_b"] == 0]
    per_year = low.groupby("year")["n_own"].sum()
    own = (low["source"] == "칸").mean() if len(low) else 0.0
    empty = [int(y) for y, n in per_year.items() if n == 0]
    res = {"ok": len(low) > 0 and not empty, "years_without_observations": empty, "own_cell_share_under5": float(own),
           "n_own_under5_by_year": {int(y): int(n) for y, n in per_year.items()},
           "own_cell_share_all": float((c[c["price_b"] != 255]["source"] == "칸").mean())}
    res["why"] = (f"$5 미만 구간: 자기 관측으로 채운 칸 {own:.0%}, 관측이 없는 연도 {len(empty)}개"
                  + ("" if res["ok"] else " → F1($3 · $1)을 돌리지 않고 여쭙니다"))
    return res


def load_cells(a) -> dict:
    z = np.load(Path(a.out) / "universe" / "cells.npz")
    return {k: z[k] for k in z.files}


# --------------------------------------------------------------------------- ledger B rows (F0-0, F0-1)
def _chunk_b(job: tuple[int, int]) -> dict:
    P, L = _G["plan"], _G["ledger"]
    p0, p1 = job
    months = P["months"]
    trade = np.array([q["trade"] for q in months])
    n_slots = [q["n_h"] for q in months]
    hold_h, hold_c, share, levels, cnt, _ = A.match_paths(P, P["open"], p0, p1, diag=True)
    res = {"p0": p0, "share": share, "cnt": {k: v.sum() for k, v in cnt.items()}}
    runs = [(str(m), "B", m) for m in MULTS] + ([("lag", "D", 1.0)] if "D" in L else [])
    for name, var, mult in runs:
        for side, hold in (("h", hold_h), ("c", hold_c)):
            Vs, g, pd_ = [], [], []
            for i in range(p1 - p0):
                V, gr, pa = A.ref_account(hold[i], n_slots, trade, P["end_row"], L[var], mult)
                Vs.append(V), g.append(gr), pd_.append(pa)
            res[f"{side}{name}"] = A._met(P, Vs, g, pd_)
    return res


def _pool(fn, jobs: list, workers: int, what: str) -> list:
    parts = []
    if workers > 1 and "fork" in mp.get_all_start_methods():
        with mp.get_context("fork").Pool(workers) as pool:
            for r in pool.imap(fn, jobs):
                parts.append(r)
                if len(parts) % max(1, len(jobs) // 10) == 0:
                    log(f"  {what}: {len(parts)}/{len(jobs)}")
    else:
        for j in jobs:
            parts.append(fn(j))
    parts.sort(key=lambda r: r["p0"])
    return parts


def run_b(a, X: dict, sig_dir: Path, elig: np.ndarray, what: str) -> dict:
    """The registered matching and the audit's ledger B on one signal set, at every cost level."""
    Xe = {**X, "elig": elig}
    P = S.build_plan(SimpleNamespace(out=str(sig_dir), dry=a.dry), Xe)
    _G.update(plan=P, ledger=A.ledger_arrays(P, Xe))
    jobs = [(p, min(p + a.chunk, a.paths)) for p in range(0, a.paths, a.chunk)]
    parts = _pool(_chunk_b, jobs, a.workers, what)
    share = np.concatenate([r["share"] for r in parts])
    acc = {k: A._cat(parts, k) for k in parts[0] if k[0] in "hc" and k not in ("cnt",)}
    x = A.grade_inputs(acc["h1.0"], acc["c1.0"], acc["h1.5"], acc["c1.5"], share)
    x["delta"] = {k[1:]: float(np.median(acc[k]["cagr"] - acc["c" + k[1:]]["cagr"])) for k in acc if k[0] == "h"}
    x["mdd_h"], x["mdd_c"] = float(np.median(acc["h1.0"]["mdd"])), float(np.median(acc["c1.0"]["mdd"]))
    x["months"], x["mean_slots"] = len(P["months"]), float(np.mean([q["n_h"] for q in P["months"]]))
    cnt = {k: float(sum(r["cnt"][k] for r in parts)) for k in parts[0]["cnt"]}
    stays = max(cnt["pick_stays"], 1.0)
    x["p3"] = {"pick_stays": cnt["pick_stays"], "control_replaced_left_candidates": cnt["ctrl_replaced_left"] / stays,
               "control_replaced_taken": cnt["ctrl_replaced_taken"] / stays}
    _G.clear()
    return x


def stage_f00(a, X: dict) -> None:
    if "f00" in status(a):
        return
    x = run_b(a, X, Path(a.round1), X["elig"], "F0-0")
    ok = a.dry or a.paths != H.N_PATHS or (abs(x["d1"] - TARGET_B) <= TARGET_TOL and x["wins"] == x["n_paths"] and x["grade"] == "통과")
    x["ok"] = bool(ok)
    x["target"] = TARGET_B
    set_status(a, f00=x)
    log(f"F0-0 (저장된 목록 · 감사 장부): Δ {x['d1'] * 100:+.4f}%p, 이긴 경로 {x['wins']}/{x['n_paths']}, 등급 {x['grade']}"
        + ("" if ok else f" → 재현 실패 (기준 {TARGET_B * 100:+.4f}%p ± {TARGET_TOL * 100:.4f}). 여기서 멈춥니다."))


def factors(X: dict, elig: np.ndarray):
    Xe = {**X, "elig": elig}
    mid, last, labels = S.month_table(X["dates"])
    return (*S.daily_factors(Xe), *S.monthly_factors(Xe, mid, last), mid, last, labels)


def make_signals(a, X: dict, elig: np.ndarray, fac, out_dir: Path) -> None:
    """`hd_study.stage_signals` with the list that enters the ranks (`elig`) separated from the list the market and
    industry means were formed from (`fac`). With the same list for both it writes the same table (test)."""
    out = out_dir / "signals.parquet"
    if out.exists() or out.with_suffix(".pkl").exists():
        return
    out_dir.mkdir(parents=True, exist_ok=True)
    ret, mkt, peer, mret, mmkt, mpeer, mid, last, labels = fac
    with np.errstate(all="ignore"):
        spy_r = np.r_[np.nan, X["spy"][1:] / X["spy"][:-1] - 1.0]
    first_m = H.M_MONTHS - 1 if a.dry else labels.index(S.EVAL_START) - 1
    end_m = labels.index(S.EVAL_END) - 1 if (S.EVAL_END in labels and not a.dry) else len(labels) - 2
    rows = []
    for m in range(first_m, end_m + 1):
        t = int(last[m])
        cols = np.flatnonzero(elig[t])
        if t - 259 < 1 or cols.size == 0:
            continue
        w = slice(t - 251, t - 20)
        D, nv, k = H.score_d(ret[w][:, cols], X["traded"][w][:, cols], mkt[w], peer[w][:, cols])
        M = H.score_m(mret[m - 35:m + 1][:, cols], mmkt[m - 35:m + 1], mpeer[m - 35:m + 1][:, cols])
        c = X["close"][:, cols]
        with np.errstate(all="ignore"):
            mom = c[t - 21].astype(float) / c[t - 252].astype(float) - 1.0
        leg = S.legacy_features(c[t - 259:t + 1], X["spy"][t - 259:t + 1])
        rows.append(pd.DataFrame({
            "m": m, "t": t, "col": cols, "permno": X["permno"][cols], "sic2": X["sic2"][t, cols], "D": D, "M": M,
            "valid_days": nv, "weak_days": k, "mom": mom,
            "beta252": S._beta(ret[t - 251:t + 1][:, cols].astype(float), spy_r[t - 251:t + 1], 126),
            "cap": X["cap"][t, cols].astype(float), "dv": X["dv"][t - 20:t + 1][:, cols].astype(float).mean(0), **leg}))
    tmp = out_dir / "signals.tmp"
    S._write(pd.concat(rows, ignore_index=True), tmp)
    tmp.replace(out)  # a run that is cut off never leaves half a table behind


def stage_f01(a, X: dict) -> None:
    st = status(a)
    if "f01" in st or not st.get("f00", {}).get("ok"):
        return
    elig = load_cells(a)["F0"]
    d = Path(a.out) / "sets" / "F0"
    make_signals(a, X, elig, factors(X, elig), d)
    x = run_b(a, X, d, elig, "F0-1")
    ref = st["f00"]["d1"] if (a.dry or a.paths != H.N_PATHS) else TARGET_B
    ok = x["grade"] == "통과" and abs(x["d1"] - ref) <= KEEP_TOL
    x["ok"] = bool(ok) or bool(a.dry)
    x["verdict"] = "정정 후 유지" if ok else "정정 후 달라짐"
    set_status(a, f01=x)
    log(f"F0-1 (고친 목록 · 감사 장부): Δ {x['d1'] * 100:+.3f}%p, 이긴 경로 {x['wins']}/{x['n_paths']}, 등급 {x['grade']} → {x['verdict']}"
        + ("" if ok else " (기준: 등급 통과이고 +3.61%p에서 ±0.5%p 안). 여기서 멈춥니다."))


# --------------------------------------------------------------------------- stage: signals
def allowed_sets(a) -> list[str]:
    st = status(a)
    if not (st.get("f00", {}).get("ok") and st.get("f01", {}).get("ok")):
        return []
    out = ["F0"]
    if st.get("recompute_ok"):
        out += [s for s in set_names() if s[0] == "V"]
        if st.get("p2_ok"):
            out += [s for s in set_names() if s[0] == "P"]
    only = [s for s in (getattr(a, "only", None) or "").split(",") if s]
    return [s for s in out if not only or s in only]


def _signal_set(s: str) -> str:
    a, X, lists = _G["a"], _G["X"], _G["lists"]
    cell, stage = s.split("@") if "@" in s else (s, "1")
    make_signals(a, X, lists[cell], _G["f0"] if stage == "1" else factors(X, lists[cell]), _G["root"] / s)
    return s


def stage_signals(a, X: dict) -> None:
    sets = allowed_sets(a)
    if not sets:
        return
    lists = load_cells(a)
    root = Path(a.out) / "sets"
    todo = [s for s in sets if not (root / s / "signals.parquet").exists() and not (root / s / "signals.pkl").exists()]
    if todo:
        _G.update(a=a, X=X, lists=lists, root=root, f0=factors(X, lists["F0"]))
        n = min(a.workers, len(todo), 6)  # each worker holds one more set of factors
        if n > 1 and "fork" in mp.get_all_start_methods():
            with mp.get_context("fork").Pool(n) as pool:
                for s in pool.imap_unordered(_signal_set, todo):
                    log(f"  신호 {s} 끝")
        else:
            for s in todo:
                log(f"  신호 {_signal_set(s)} 끝")
        _G.clear()
    # P4: sizes, no returns
    adv, _, _ = adv21(X["close"], X["dv"])
    rows = []
    for s in sets:
        sig = S._read(root / s / "signals.parquet")
        n_s, n_pool, n_h, low, q = [], [], [], [], []
        for _, g in sig.groupby("m", sort=True):
            g = g.sort_values("col")
            ms = S.month_sets(g)
            n_s.append(len(ms["S"])), n_pool.append(len(ms["pool"])), n_h.append(ms["n_h"])
            pk = g["col"].to_numpy()[ms["picks"]]
            if len(pk):
                t = int(g["t"].iloc[0])
                low.append(float((X["rawc"][t, pk] < 5.0).mean()))
                q.append(np.nanquantile(adv[t, pk].astype(float), [0.1, 0.5]))
        q = np.array(q) if q else np.full((1, 2), np.nan)
        rows.append({"set": s, "months": int(sig["m"].nunique()), "eligible": float(sig.groupby("m").size().mean()), "S": float(np.mean(n_s)),
                     "pool": float(np.mean(n_pool)), "picks": float(np.mean(n_h)), "zero_pick_months": int(np.sum(np.array(n_h) == 0)),
                     "picks_under_5": float(np.mean(low)) if low else np.nan,
                     "picks_adv21_p10": float(np.nanmedian(q[:, 0])), "picks_adv21_median": float(np.nanmedian(q[:, 1]))})
    pd.DataFrame(rows).to_csv(Path(a.out) / "publish" / "sets.csv", index=False)
    log("P4 (칸별 규모):\n" + pd.DataFrame(rows).round(3).to_string(index=False))


# --------------------------------------------------------------------------- stage: ledger
def plan_for(a, X: dict, name: str, elig: np.ndarray, adv: np.ndarray):
    d = Path(a.out) / "sets" / name
    Xe = {**X, "elig": elig}
    P = S.build_plan(SimpleNamespace(out=str(d), dry=a.dry), Xe)
    used, off, end = P["used"], P["off"], P["end_row"]
    sig = S._read(d / "signals.parquet")
    for q, (m, g) in zip(P["months"], sig.groupby("m", sort=True)):
        assert q["m"] == int(m)
        g = g.sort_values("col")
        ms = S.month_sets(g)
        col = g["col"].to_numpy()
        comp = lambda x: set(np.searchsorted(used, x[np.isin(x, used)]).tolist())  # noqa: E731
        q["rest"] = comp(np.setdiff1d(col[ms["pool"]], col[ms["picks"]]))
        q["elig"] = comp(col)
    B = A.ledger_arrays(P, Xe)
    rows = slice(off, off + end)
    with np.errstate(all="ignore"):
        f = X["rawc"][rows][:, used].astype(float) / P["close"].astype(float)
    f = np.nan_to_num(A.ffill_close(np.where(np.isfinite(f) & (f > 0), f, np.nan)), nan=1.0).astype(np.float32)
    AL = {"open": P["open"], "ffc": B["B"]["ffc"], "traded": B["B"]["traded"], "f": f, "adv": np.ascontiguousarray(adv[rows][:, used]),
          "cost": P["cost"], "cost_lag": B["D"]["cost"] if "D" in B else P["cost"], "cash": P["cash"], "last": B["B"]["last"]}
    return P, AL


R_REASONS = ("became_pick", "ended", "ineligible", "left_pool", "left_candidates", "taken")
U_REASONS = ("no_candidate", "reserved", "contention")


def match_new(P: dict, last: np.ndarray, p: int) -> dict:
    """One path, both matchings, pairs counted at the signal-day assignment (no next-open check: a stock without an
    open is an unfilled order in the ledger). Returns the holdings of the seven accounts and the counts."""
    months = P["months"]
    rng = {"R": np.random.default_rng(H.SEED + p), "K": np.random.default_rng(H.SEED + p)}
    prev: dict = {"R": {}, "K": {}}
    hold = {k: [] for k in ACCOUNTS}
    share = {m: np.full(len(months), np.nan) for m in "RK"}
    cnt = {m: {k: 0 for k in ("stays", "kept", "kept_out", *R_REASONS, *U_REASONS, "slots")} for m in "RK"}
    for k, q in enumerate(months):
        picks = q["picks"]
        ps = set(picks.tolist())
        now = {"R": H.assign(picks, q["prep"], prev["R"], rng["R"]), "K": G.assign_k(picks, q["prep"], prev["K"], rng["K"], q["rest"])}
        for m in "RK":
            match, level = now[m]
            c = cnt[m]
            c["slots"] += len(picks)
            kept_controls = {v for h, v in match.items() if prev[m].get(h) == v}
            for j, h in enumerate(picks.tolist()):
                old = prev[m].get(h)
                if old is not None:
                    c["stays"] += 1
                    if match.get(h) == old:
                        c["kept"] += 1
                        c["kept_out"] += int(m == "K" and old not in q["prep"][j][1][2])  # outside the widest registered calipers
                    elif old in ps:
                        c["became_pick"] += 1
                    elif old not in q["elig"]:
                        c["ended" if last[old] < q["trade"] else "ineligible"] += 1
                    elif old not in q["rest"]:
                        c["left_pool"] += 1
                    elif old not in q["prep"][j][1][2]:
                        c["left_candidates"] += 1
                    else:
                        c["taken"] += 1
                if h not in match:
                    widest = q["prep"][j][1][2]
                    c["no_candidate" if not widest else ("reserved" if widest & kept_controls else "contention")] += 1
            if q["n_h"] > 0:
                share[m][k] = len(match) / q["n_h"]
            prev[m] = match
        mr, mk = now["R"][0], now["K"][0]
        both = sorted(h for h in mr if h in mk)
        hold["HR"].append(np.array(sorted(mr), int)), hold["CR"].append(np.array(sorted(mr.values()), int))
        hold["HK"].append(np.array(sorted(mk), int)), hold["CK"].append(np.array(sorted(mk.values()), int))
        hold["H"].append(np.array(both, int))
        hold["XR"].append(np.array(sorted(mr[h] for h in both), int)), hold["XK"].append(np.array(sorted(mk[h] for h in both), int))
    return {"hold": hold, "share": {m: float(np.nanmean(share[m])) if np.isfinite(share[m]).any() else np.nan for m in "RK"}, "cnt": cnt}


STAT_KEYS = ("u0", "u1", "whole_loss", "gross", "cash", "deposit", "withdraw", "rem_days", "rem_max", "zero_months", "ended_n",
             "W", "W_noopen", "W_novol", "W_cut", "late", *[f"fee_{r}" for r in G.REASONS], *[f"val_{r}" for r in G.REASONS])


def account_row(P: dict, AL: dict, hold: list, cfg: dict) -> dict:
    n_slots = [q["n_h"] for q in P["months"]]
    trade = np.array([q["trade"] for q in P["months"]])
    Sx = G.l_account(hold, n_slots, trade, P["end_row"], AL, LS[cfg["L"]], cfg["p"], cfg["whole"])
    cash = AL["cash"][int(trade[0]):P["end_row"]]
    gs = np.vstack([G.growth(Sx, cash, m) for m in MULTS] + [G.growth(Sx, cash, 1.0, lagged=True)])
    met = G.metrics_g(gs, P["month_end"], P["cash_m"], P["bench_m"])
    half = met["monthly"].shape[1] // 2
    st = Sx["stats"]
    u0, u1 = G.unfilled(st)
    out = {"cagr": met["cagr"], "mdd": met["mdd"][1], "vol": met["vol"][1], "sharpe": met["sharpe"][1], "sortino": met["sortino"][1],
           "beta": met["beta"][1], "h1": H.cagr_of(met["monthly"][1:2, :half])[0], "h2": H.cagr_of(met["monthly"][1:2, half:])[0],
           "lost": float(met["lost"][1]), "monthly": met["monthly"][1].astype(np.float32),
           "u0": u0, "u1": u1, "whole_loss": (st["want"] - st["whole"]) / st["want"] if st["want"] > 0 else 0.0,
           "cash": st["cash_sum"] / max(st["days"], 1.0)}
    out.update({k: st[k] for k in STAT_KEYS if k not in out})
    return out


def _chunk_l(job: tuple[int, int]) -> dict:
    P, AL, cfgs = _G["plan"], _G["AL"], _G["cfgs"]
    p0, p1 = job
    res: dict = {"p0": p0, "share": {m: [] for m in "RK"}, "cnt": [], "acc": {c["id"]: {k: [] for k in ACCOUNTS} for c in cfgs}}
    for p in range(p0, p1):
        mt = match_new(P, AL["last"], p)
        for m in "RK":
            res["share"][m].append(mt["share"][m])
        res["cnt"].append(mt["cnt"])
        for c in cfgs:
            for k in ACCOUNTS:
                res["acc"][c["id"]][k].append(account_row(P, AL, mt["hold"][k], c))
    return res


def _chunk_l_saved(job: tuple[int, int]) -> dict:
    """`_chunk_l` with one file per chunk, so a run that is cut off continues from the chunks it finished."""
    d = _G.get("parts_dir")
    if d is None:
        return _chunk_l(job)
    f = Path(d) / f"{job[0]:05d}_{job[1]:05d}.pkl"
    if f.exists():
        try:
            with open(f, "rb") as fh:
                return pickle.load(fh)
        except Exception:  # a file cut off while it was written: compute it again
            pass
    res = _chunk_l(job)
    tmp = f.with_suffix(f".{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        pickle.dump(res, fh)
    tmp.replace(f)
    return res


def _pool_l(jobs: list, workers: int, what: str, done: int) -> list:
    """Like `_pool`, in any order, with a line per finished chunk (pace and time left)."""
    parts, t0 = [], time.time()
    n_new = 0

    def note(r):
        nonlocal n_new
        parts.append(r)
        n_new += 1
        if n_new > done:  # the first `done` results are only read back
            k = n_new - done
            el = time.time() - t0
            left = el / k * (len(jobs) - n_new)
            log(f"  {what}: {n_new}/{len(jobs)} 조각, 이번 실행 {el / 60:.0f}분, 남은 시간 약 {left / 60:.0f}분")

    if workers > 1 and "fork" in mp.get_all_start_methods():
        with mp.get_context("fork").Pool(workers) as pool:
            for r in pool.imap_unordered(_chunk_l_saved, jobs):
                note(r)
    else:
        for j in jobs:
            note(_chunk_l_saved(j))
    parts.sort(key=lambda r: r["p0"])
    return parts


def _stack(rows: list[dict]) -> dict:
    out = {}
    for k in rows[0]:
        v = [r[k] for r in rows]
        out[k] = np.vstack(v) if k in ("cagr", "monthly") else np.array(v, float)
    out["monthly_mean"] = out.pop("monthly").mean(0)
    return out


def stage_ledger(a, X: dict) -> None:
    sets = allowed_sets(a)
    if not sets:
        log("앞 단계의 중단 조건에 걸려 새 장부 실행을 하지 않습니다.")
        return
    lists = load_cells(a)
    adv, _, _ = adv21(X["close"], X["dv"])
    root = Path(a.out) / "ledger"
    root.mkdir(parents=True, exist_ok=True)
    for s in sets:
        f = root / f"{s}.pkl"
        if f.exists():
            continue
        cfgs = [c for c in configs() if c["set"] == s]
        P, AL = plan_for(a, X, s, lists[s.split("@")[0]], adv)
        _G.update(plan=P, AL=AL, cfgs=cfgs)
        log(f"장부 {s}: 설정 {len(cfgs)}개 × 계좌 {len(ACCOUNTS)}개 × 경로 {a.paths}, 종목 {P['n_used']:,}, 월 {len(P['months'])}")
        jobs = [(p, min(p + a.chunk, a.paths)) for p in range(0, a.paths, a.chunk)]
        pdir = root / "_parts" / s
        pdir.mkdir(parents=True, exist_ok=True)
        have = {q.name for q in pdir.glob("*.pkl")}
        done = sum(f"{lo:05d}_{hi:05d}.pkl" in have for lo, hi in jobs)
        jobs.sort(key=lambda j: f"{j[0]:05d}_{j[1]:05d}.pkl" not in have)  # saved chunks first
        if done:
            log(f"  {s}: 저장된 조각 {done}/{len(jobs)}개에서 이어갑니다")
        _G["parts_dir"] = str(pdir)
        parts = _pool_l(jobs, a.workers, s, done)
        res = {"share": {m: np.array(sum((r["share"][m] for r in parts), [])) for m in "RK"},
               "cnt": {m: {k: np.array([c[m][k] for r in parts for c in r["cnt"]], float) for k in parts[0]["cnt"][0][m]} for m in "RK"},
               "acc": {c["id"]: {k: _stack(sum((r["acc"][c["id"]][k] for r in parts), [])) for k in ACCOUNTS} for c in cfgs},
               "refs": {}, "months": len(P["months"]), "labels": [str(x) for x in P["dates"][1:][P["month_end"]].to_period("M")],
               "cash_m": P["cash_m"], "bench_m": P["bench_m"]}
        for c in cfgs:  # single accounts, reported and never graded: every pick; the plain residual-momentum account
            for key in ("picks", "base"):
                Pk = P if key == "picks" else {**P, "months": [{**q, "n_h": len(q["base"])} for q in P["months"]]}
                r = account_row(Pk, AL, [np.sort(q[key]) for q in P["months"]], c)
                r.pop("monthly")
                res["refs"][f"{c['id']}|{key}"] = r
        with open(f.with_suffix(".tmp"), "wb") as fh:
            pickle.dump(res, fh)
        f.with_suffix(".tmp").replace(f)
        shutil.rmtree(pdir, ignore_errors=True)
        _G.clear()
        if _RAM is not None:
            _RAM.note(a.out, f"ledger {s}")


# --------------------------------------------------------------------------- stage: report
def grade_new(h: dict, c: dict, share: np.ndarray) -> dict:
    """The registered grade from the ledger's per-path numbers (index 1 of `cagr` = cost × 1, 2 = × 1.5)."""
    d = h["cagr"] - c["cagr"]
    with np.errstate(all="ignore"):
        ratio = h["vol"] / c["vol"]
    und = ~np.isfinite(ratio) | (c["vol"] <= 0)
    x = {"match": float(np.nanmedian(share)), "undefined": float(und.mean()),
         "vol_ratio": float(np.median(ratio[~und])) if (~und).any() else float("nan"), "mdd_diff": float(np.median(h["mdd"] - c["mdd"])),
         "d1": float(np.median(d[:, 1])), "d15": float(np.median(d[:, 2])), "wins": int((d[:, 1] > 0).sum()), "n_paths": int(len(d)),
         "h1": float(np.median(h["h1"] - c["h1"])), "h2": float(np.median(h["h2"] - c["h2"]))}
    grade, why = H.grade(x)
    u_h, u_c = float(np.median(h["u1"])), float(np.median(c["u1"]))
    gap = float(np.median(np.abs(h["u1"] - c["u1"])))
    feasible = u_h <= U_MAX and u_c <= U_MAX and gap <= U_GAP
    state = "판정 불가" if grade == "판정 불가" else ("체결 제약으로 판정 보류" if not feasible else grade)
    return {**x, "grade": grade, "why": why, "state": state, "feasible": bool(feasible), "u1_h": u_h, "u1_c": u_c, "u1_gap": gap,
            "u0_h": float(np.median(h["u0"])), "u0_c": float(np.median(c["u0"])), "d0": float(np.median(d[:, 0])), "d2": float(np.median(d[:, 3])),
            "d_lag": float(np.median(d[:, 4])), "cagr_h": float(np.median(h["cagr"][:, 1])), "cagr_c": float(np.median(c["cagr"][:, 1])),
            "mdd_h": float(np.median(h["mdd"])), "mdd_c": float(np.median(c["mdd"])), "turnover_h": float(np.median(h["gross"])),
            "turnover_c": float(np.median(c["gross"])), "whole_loss_h": float(np.median(h["whole_loss"])), "whole_loss_c": float(np.median(c["whole_loss"])),
            "cash_h": float(np.median(h["cash"])), "cash_c": float(np.median(c["cash"])), "lost_h": int(h["lost"].sum()), "lost_c": int(c["lost"].sum())}


def effect_state(cell: dict, base: dict) -> tuple[str, float, float, float]:
    """Filter effect of a cell against its base (same L, p and matching): (state, E, E first half, E second half)."""
    e, e1, e2 = cell["d1"] - base["d1"], cell["h1"] - base["h1"], cell["h2"] - base["h2"]
    valid = lambda x: x["state"] not in ("판정 불가", "체결 제약으로 판정 보류")  # noqa: E731
    if not (valid(cell) and valid(base)):
        return "보류(기준 보류)" if valid(cell) else "보류", e, e1, e2
    if abs(e) > E_MIN and np.sign(e1) == np.sign(e) and np.sign(e2) == np.sign(e):
        return ("커짐" if e > 0 else "줄어듦"), e, e1, e2
    return "구분 안 됨", e, e1, e2


def pair_state(r: str, k: str) -> str:
    if r.startswith("보류") or k.startswith("보류"):
        return "보류"
    return r if r == k else "짝짓기에 따라 다름"


def axis_wording(states: list[str]) -> str:
    """The decision table of the design (개정 2 · 3): one wording for an axis from the states of its cells."""
    n = len(states)
    held = sum(s.startswith("보류") for s in states)
    if n == 0 or held * 2 > n:
        return "판정 보류"
    valid = [s for s in states if not s.startswith("보류")]
    up, down = valid.count("커짐"), valid.count("줄어듦")
    tail = "(절반 보류)" if held * 2 == n else ""
    if up and down:
        return "엇갈림" + tail
    k = up + down
    word = "커짐" if up else "줄어듦"
    if k == 0:
        return "구분 안 됨" + tail
    if k == len(valid):
        return word + tail
    if k == 1:
        return "한 칸만(근거 아님)" + tail
    return f"일부 칸만 {word}, 축 결론 아님" + tail


def stage_report(a) -> None:
    out, pub = Path(a.out), Path(a.out) / "publish"
    pub.mkdir(parents=True, exist_ok=True)
    st = status(a)
    summary: dict = {"status": st, "stopped": None, "fx": FX, "L": LS, "p": PS, "paths": a.paths, "dry": bool(a.dry)}
    if not st.get("f00", {}).get("ok"):
        summary["stopped"] = "F0-0: 저장된 목록과 감사 장부로 +3.6116%p가 재현되지 않았습니다."
    elif not st.get("f01", {}).get("ok"):
        summary["stopped"] = "F0-1: 고친 목록에서 등급이 '통과'가 아니거나 Δ가 ±0.5%p 밖입니다."
    skipped = []
    if not st.get("recompute_ok", True):
        skipped.append("F1 · F2: 등록 코드로 다시 만든 목록이 저장된 목록과 달라 돌리지 않았습니다(P1).")
    elif not st.get("p2_ok", True):
        skipped.append("F1: " + str(st.get("p2_why")))
    summary["skipped"] = skipped
    rows, G_, costs, match_rows, monthly = [], {}, [], [], {}
    for s in set_names():
        f = out / "ledger" / f"{s}.pkl"
        if not f.exists():
            continue
        with open(f, "rb") as fh:  # this runner's own checkpoint (written by stage_ledger above), never an outside file
            res = pickle.load(fh)
        for m in "RK":
            c = res["cnt"][m]
            stays, kept = np.maximum(c["stays"], 1), np.maximum(c["kept"], 1)
            unm = np.maximum(c["no_candidate"] + c["reserved"] + c["contention"], 1)
            with np.errstate(all="ignore"):
                ko = np.where(c["kept"] > 0, c["kept_out"] / kept, np.nan)
            match_rows.append({"set": s, "matching": m, "match_share": float(np.nanmedian(res["share"][m])),
                               "control_replaced_while_pick_stays": float(np.median(1 - c["kept"] / stays)),
                               **{f"replaced_{k}": float(np.median(c[k] / stays)) for k in R_REASONS},
                               "unmatched": float(np.median((c["no_candidate"] + c["reserved"] + c["contention"]) / np.maximum(c["slots"], 1))),
                               **{f"unmatched_{k}": float(np.median(c[k] / unm)) for k in U_REASONS},
                               "kept_outside_widest_calipers": float(np.nanmedian(ko)) if np.isfinite(ko).any() else np.nan,
                               "pair_distance_flag": bool(m == "K" and np.isfinite(ko).any() and np.nanmedian(ko) > 0.5)})
        for cfg in [c for c in configs() if c["set"] == s]:
            acc = res["acc"][cfg["id"]]
            for m, (hk, ck) in (("R", ("HR", "CR")), ("K", ("HK", "CK"))):
                g = grade_new(acc[hk], acc[ck], res["share"][m])
                G_[(cfg["id"], m)] = g
                common = acc["H"]["cagr"][:, 1] - acc["XR" if m == "R" else "XK"]["cagr"][:, 1]
                rows.append({"row": cfg["row"], "id": cfg["id"], "set": s, "L": L_KO[cfg["L"]], "p": cfg["p"], "whole_shares": cfg["whole"],
                             "matching": m, **{k: v for k, v in g.items()}, "common_slot_delta": float(np.median(common)),
                             "common_slot_wins": int((common > 0).sum())})
                for side, key in (("H-D", hk), ("대조군", ck)):
                    fees = {r: float(np.median(acc[key][f"fee_{r}"])) for r in G.REASONS}
                    tot = max(sum(fees.values()), 1e-12)
                    W = np.maximum(acc[key]["W"], 1e-12)
                    costs.append({"id": cfg["id"], "matching": m, "side": side, **{f"fee_share_{r}": v / tot for r, v in fees.items()},
                                  "unfilled_no_open": float(np.median(acc[key]["W_noopen"] / W)), "unfilled_no_volume": float(np.median(acc[key]["W_novol"] / W)),
                                  "unfilled_cap": float(np.median(acc[key]["W_cut"] / W)), "remainder_days": float(np.median(acc[key]["rem_days"])),
                                  "remainder_max_share": float(np.median(acc[key]["rem_max"])), "ended_holdings": float(np.median(acc[key]["ended_n"])),
                                  "zero_slot_months": float(np.median(acc[key]["zero_months"]))})
                if cfg["row"] == "F0-4":
                    monthly[f"{cfg['id']}|{m}|H-D"] = acc[hk]["monthly_mean"]
                    monthly[f"{cfg['id']}|{m}|대조군"] = acc[ck]["monthly_mean"]
            for key, lab in (("picks", "H-D 전체 계좌"), ("base", "잔차 모멘텀 계좌")):
                r = res["refs"][f"{cfg['id']}|{key}"]
                rows.append({"row": cfg["row"], "id": cfg["id"], "set": s, "L": L_KO[cfg["L"]], "p": cfg["p"], "whole_shares": cfg["whole"],
                             "matching": lab, "cagr_h": float(r["cagr"][1]), "d0": float(r["cagr"][0]), "mdd_h": float(r["mdd"]),
                             "turnover_h": float(r["gross"]), "u0_h": float(r["u0"]), "u1_h": float(r["u1"]), "whole_loss_h": float(r["whole_loss"]),
                             "cash_h": float(r["cash"])})
        if monthly and "labels" not in monthly:
            monthly.update(labels=res["labels"], cash=res["cash_m"], spy=res["bench_m"])
    if rows:
        df = pd.DataFrame(rows)
        # cell verdict: both matchings must pass
        ids = [c["id"] for c in configs() if (c["id"], "R") in G_]
        verdict = {}
        for i in ids:
            r, k = G_[(i, "R")], G_[(i, "K")]
            if "판정 불가" in (r["state"], k["state"]):
                verdict[i] = "판정 불가"
            elif "체결 제약으로 판정 보류" in (r["state"], k["state"]):
                verdict[i] = "체결 제약으로 판정 보류"
            elif r["grade"] == k["grade"]:
                verdict[i] = r["grade"]
            else:
                verdict[i] = "짝짓기에 따라 다름" if "통과" in (r["grade"], k["grade"]) else f"{r['grade']} / {k['grade']}"
        df["cell_verdict"] = df["id"].map(verdict).where(df["matching"].isin(["R", "K"]))
        df.to_csv(pub / "rows.csv", index=False)
        pd.DataFrame(costs).to_csv(pub / "costs.csv", index=False)
        pd.DataFrame(match_rows).to_csv(pub / "matching.csv", index=False)
        eff, axes = [], []
        cfg_of = {c["id"]: c for c in configs()}
        for i in ids:
            c = cfg_of[i]
            if "base" not in c or (c["base"], "R") not in G_:
                continue
            per = {m: effect_state(G_[(i, m)], G_[(c["base"], m)]) for m in "RK"}
            eff.append({"kind": "필터 효과 (칸 − F0-4)", "row": c["row"], "id": i, "cell": c["cell"], "stage": c["stage"], "L": L_KO[c["L"]], "p": c["p"],
                        **{f"{k}_{m}": per[m][j] for m in "RK" for j, k in enumerate(("state", "E", "E_half1", "E_half2"))},
                        "state": pair_state(per["R"][0], per["K"][0])})
            if c["stage"] == 2:
                j = i.replace("2단계", "1단계")
                if (j, "R") in G_:
                    per = {m: effect_state(G_[(i, m)], G_[(j, m)]) for m in "RK"}
                    eff.append({"kind": "평균 · 점수 재계산 효과 (2단계 − 1단계)", "row": c["row"], "id": i, "cell": c["cell"], "stage": 2, "L": L_KO[c["L"]],
                                "p": c["p"], **{f"{k}_{m}": per[m][jj] for m in "RK" for jj, k in enumerate(("state", "E", "E_half1", "E_half2"))},
                                "state": pair_state(per["R"][0], per["K"][0])})
        if eff:
            ef = pd.DataFrame(eff)
            ef.to_csv(pub / "effects.csv", index=False)
            for (kind, row, key), g in ef.assign(axis=np.where(ef["row"] == "F1", ef["cell"], "F2")).groupby(["kind", "row", "axis"], sort=False):
                axes.append({"kind": kind, "axis": {"P3": "F1 주가 하한 $3", "P1": "F1 주가 하한 $1", "F2": "F2 거래대금 하한 → 주문 ÷ ADV21"}[key],
                             "cells": len(g), "held": int(g["state"].str.startswith("보류").sum()), "wording": axis_wording(g["state"].tolist()),
                             "states": " · ".join(g["state"])})
            pd.DataFrame(axes).to_csv(pub / "axes.csv", index=False)
        summary.update(verdicts=verdict, axes=axes, rows=len(df))
        if monthly:
            pd.DataFrame({"month": monthly.pop("labels"), **{k: np.asarray(v, float) for k, v in monthly.items()}}).to_csv(pub / "monthly.csv", index=False)
        figures_(pub, df)
        show = df[df["matching"].isin(["R", "K"])][["id", "matching", "state", "match", "d0", "d1", "d15", "wins", "h1", "h2", "mdd_h", "mdd_c",
                                                    "turnover_h", "turnover_c", "u1_h", "u1_c", "cell_verdict"]]
        log("결과 표:\n" + show.round(4).to_string(index=False))
    (pub / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    if summary["stopped"]:
        log("중단: " + summary["stopped"])
    for s in skipped:
        log("건너뜀: " + s)


def figures_(pub: Path, df: pd.DataFrame) -> None:
    from . import figures
    if not figures.available():
        return
    plt = figures._plt()
    d = df[df["matching"].isin(["R", "K"])].reset_index(drop=True)
    ids = list(dict.fromkeys(d["id"]))
    y = np.arange(len(ids))
    fig, ax = plt.subplots(figsize=(9, max(4, 0.32 * len(ids))))
    for j, (m, c) in enumerate((("R", figures.COLORS[0]), ("K", figures.COLORS[1]))):
        v = d[d["matching"] == m].set_index("id").reindex(ids)
        ax.barh(y + (j - 0.5) * 0.38, v["d1"] * 100, height=0.36, color=c, label=f"짝짓기 {m}: 비용 후 Δ 중앙값")
        ax.plot(v["d0"] * 100, y + (j - 0.5) * 0.38, "k|", ms=7)
    ax.axvline(H.MIN_EXCESS * 100, color="gray", ls="--", lw=1)
    ax.axvline(0, color="k", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(ids, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("H-D − 짝지은 대조군, 연 %p (세로 눈금 = 비용 전, 점선 = 통과 문턱 2.0)")
    ax.legend(fontsize=8)
    figures._save(fig, pub / "fig_delta.png")
    fig, ax = plt.subplots(figsize=(9, max(4, 0.32 * len(ids))))
    v = d[d["matching"] == "R"].set_index("id").reindex(ids)
    ax.barh(y - 0.19, v["u1_h"] * 100, height=0.36, color=figures.COLORS[0], label="H-D: 끝내 체결되지 않은 주문 (U1)")
    ax.barh(y + 0.19, v["u1_c"] * 100, height=0.36, color=figures.COLORS[1], label="대조군")
    ax.axvline(U_MAX * 100, color="gray", ls="--", lw=1)
    ax.set_yticks(y)
    ax.set_yticklabels(ids, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("원주문 금액 대비 % (점선 = 판정 보류 문턱 5)")
    ax.legend(fontsize=8)
    figures._save(fig, pub / "fig_unfilled.png")


def _meminfo() -> tuple[float, float]:
    """(total, in use) system memory in GB from /proc/meminfo; (0, 0) where that file does not exist."""
    try:
        kv = dict(line.split(":", 1) for line in Path("/proc/meminfo").read_text().splitlines() if ":" in line)
        total, avail = (float(kv[k].split()[0]) / 2**20 for k in ("MemTotal", "MemAvailable"))
        return total, total - avail
    except Exception:
        return 0.0, 0.0


class _Ram:
    """Peak system memory in use while the run is alive (1 s samples). Not part of any result: it only tells
    which machine the run fits on."""

    def __init__(self) -> None:
        import threading
        self.total, self.peak = _meminfo()
        if self.total:
            threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self) -> None:
        while True:
            self.peak = max(self.peak, _meminfo()[1])
            time.sleep(1.0)

    def note(self, out: str, what: str) -> None:
        if not self.total:
            return
        log(f"자원: 코어 {os.cpu_count()}개, 메모리 최대 {self.peak:.1f} / {self.total:.1f} GB ({what})")
        f = Path(out) / "resources.json"
        prev = json.loads(f.read_text(encoding="utf-8")) if f.exists() else []
        prev.append({"what": what, "cpu_count": os.cpu_count(), "ram_peak_gb": round(self.peak, 2), "ram_total_gb": round(self.total, 2),
                     "at": time.strftime("%Y-%m-%d %H:%M:%S")})
        f.write_text(json.dumps(prev, ensure_ascii=False, indent=1), encoding="utf-8")


_RAM: _Ram | None = None


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ("panel", "eligible", "cost"):
        ap.add_argument(f"--{k}")
    ap.add_argument("--round1", required=True, help="첫 실험의 결과 폴더 (signals.parquet, sic2.parquet)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--stage", default="universe,f00,f01,signals,ledger,report")
    ap.add_argument("--paths", type=int, default=H.N_PATHS)
    ap.add_argument("--chunk", type=int, default=10)
    ap.add_argument("--workers", type=int, default=max(1, min(8, mp.cpu_count() or 1)))
    ap.add_argument("--only", help="이 신호 묶음만 (쉼표로, 예: F0,P3@1). 기본: 전부")
    ap.add_argument("--dry", action="store_true")
    a = ap.parse_args(argv)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    stages = [s.strip() for s in a.stage.split(",") if s.strip()]
    X = inputs(a) if any(s in stages for s in ("universe", "f00", "f01", "signals", "ledger")) else None
    global _RAM
    ram = _RAM = _Ram()
    for name, fn in (("universe", stage_universe), ("f00", stage_f00), ("f01", stage_f01), ("signals", stage_signals), ("ledger", stage_ledger)):
        if name in stages:
            fn(a, X)
            ram.note(a.out, name)
    if "report" in stages:
        stage_report(a)


if __name__ == "__main__":
    main(sys.argv[1:])
