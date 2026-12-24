"""60일 +50%의 추가 표본 확인(A)과 20일 · 5일 움직임의 추가 정보 관찰(B) (C-09). Not a strategy: no exit rule, no pass mark for a system.

    python -m lab.trend_study check   --panel DIR --eligible FILE --out DIR --c08 curves.csv   # group 0, only the definitions of C-08
    python -m lab.trend_study confirm --panel DIR --eligible FILE --out DIR                    # A: groups 1-9, once, approved 2026-12-24
    python -m lab.trend_study explore --panel DIR --eligible FILE --out DIR                    # B: group 0 only
    python -m lab.trend_study dry     --out DIR                                                # synthetic prices, checks the plumbing

Definitions fixed before the run: docs/research/lab/2026-12-24_trend_01_definition.md.

Rows, clock, volatility fifths, peers and the resampling of years are those of lab/asym_study.py (C-08): a row is an
eligible name on a day whose next session opened normally and has 60 sessions left before 2024; entry = that open;
"h sessions" = the close of the h-th session, the entry day being the first. Peers = every such row of the same day,
hash group and volatility fifth, the row itself included. Rows repeat names and dates: they are not trades.

A  one number: mean of (60-session return - mean of its peers) over the rows with r60 >= +50%, on every fifth session.
B  pairs: names of the same day and volatility fifth that are neighbours in a match value (say r60); the one with the
   higher second value (say r20) minus the other. Everything else is a table of means beside the peers.

out/public = tables without symbols. out/private = one row per observation (licensed: stays on the user's drive).
"""
from __future__ import annotations

import argparse
import json
import time
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd

from . import asym_study as a8
from . import bigmove_study as bm
from . import edge_confirm as ec
from . import edge_study as es
from .asym_study import BOOT, LEAST, NAMES, REBOUND, SEED, Cells, bins, by_block, looks, moves, parts, ratios
from .edge_study import STEP, Board, lag, roll, spaced_mask, thirds_in
from .payoff_saved import payoff

STRONG, MAIN = 0.50, 60                               # the approved question; never changed after a result
HS = (5, 10, 20, 40, 60)
SETS = {"60일 +50% 이상": (0.50, np.inf), "+50–90%": (0.50, 0.90), "+90% 이상": (0.90, np.inf)}
SKIP, YEAR = 21, 252                                  # 12-1 month momentum
TOP = 0.90                                            # its top tenth of the day
LOOKS_B = ("전체", "2014–2023", "1999·2000·2009·2020년 제외", "거래대금 500만 달러 이상")
HB = (5, 10, 20, 60)
CALIPER = 0.05                                        # largest gap of a pair in the match value (log return)
inf = np.inf


class Rows(a8.Rows):
    stages = ()


# --------------------------------------------------------------------------- shared

def resample(blocks: int) -> np.ndarray:
    return np.random.default_rng(SEED).multinomial(blocks, np.full(blocks, 1 / blocks), BOOT).astype(float)


def grid_rows(r: Rows, mv: dict) -> np.ndarray:
    """Track B rows of C-08: every fifth session from the first of 1994, r20, z20, r60 and z60 all present."""
    ok = (r.t - r.b.start) % STEP == 0
    for k in ("r20", "z20", "r60", "z60"):
        ok &= np.isfinite(mv[k][r.t, r.col])
    return np.flatnonzero(ok)


def beside(x: np.ndarray, peer: np.ndarray, block: np.ndarray) -> dict:
    """asym_study.Cells.compare for stored rows: x = returns, peer = (win, gain, loss) means of each row's cell."""
    u, b = np.unique(block, return_inverse=True)
    a, z = by_block(parts(x), b, len(u)), by_block(np.column_stack([np.ones(len(x)), peer]).astype("float64"), b, len(u))
    pick = resample(len(u))
    va, vz, da, dz = ratios(a.sum(axis=0)), ratios(z.sum(axis=0)), ratios(pick @ a), ratios(pick @ z)
    out = {}
    for j, k in enumerate(NAMES):
        lo, hi = np.nanquantile(da[:, j] - dz[:, j], [.025, .975])
        out |= {f"peer_{k}": vz[j], f"diff_{k}": va[j] - vz[j], f"diff_{k}_low": lo, f"diff_{k}_high": hi}
    out["mean_low"], out["mean_high"] = np.nanquantile(da[:, 0], [.025, .975])
    return out


def tell(x: np.ndarray, cost: np.ndarray, year: np.ndarray, name: np.ndarray, day: np.ndarray) -> dict:
    """Distribution of the returns x: win, payoff, factor, share of the best rows (of the net sum and of the gains), after cost."""
    d = {"n": len(x), "names": len(np.unique(name)), "days": len(np.unique(day)), **payoff(x)}
    d |= {f"p{int(100 * q)}": np.quantile(x, q) for q in (.05, .10, .25, .75, .90, .95)}
    d |= {"cost": cost.mean(), "net_mean": (x - cost).mean(), "net_median": np.median(x - cost), "net50bp_mean": x.mean() - .005}
    s = ratios(parts(x - cost).sum(axis=0))
    d |= {"net_win": s[1], "net_payoff": s[2], "net_factor": s[3]}
    best = np.argsort(x, kind="stable")[-max(int(round(len(x) * .05)), 1):]
    y = pd.Series(year[best]).value_counts(normalize=True)
    return d | {"top5_names": len(np.unique(name[best])), "top5_year": int(y.index[0]), "top5_year_share": y.iloc[0], "top5_rebound_years": np.isin(year[best], REBOUND).mean()}


# --------------------------------------------------------------------------- A. sixty sessions, +50% or more

def momentum(b: Board) -> tuple[np.ndarray, np.ndarray]:
    """(return from 252 to 21 sessions ago, its percentile among the day's signal rows of the group)."""
    with np.errstate(all="ignore"):
        m = lag(b.c, SKIP) / lag(b.c, YEAR) - 1
    m = np.where(np.isfinite(m) & b.signal, m, np.nan)
    return m, pd.DataFrame(m).rank(axis=1, pct=True).to_numpy("float32")


def collect(b: Board, r: Rows, mv: dict, group: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """(rows with r60 >= +50% or in the top tenth of 12-1 momentum, what happened to every signal, counts of the group)."""
    grid = grid_rows(r, mv)
    mom, rank = momentum(b)
    x, m = mv["r60"][r.t, r.col], rank[r.t, r.col]
    i = grid[(x[grid] >= STRONG) | (m[grid] > TOP)]
    d = pd.DataFrame({"group": group, "t": r.t[i], "col": r.col[i], "y": r.y[i], "q": r.q[i], "fifth": r.fifth[i], "vol": r.vol[i], "r60": x[i], "strong": x[i] >= STRONG, "mom": mom[r.t[i], r.col[i]], "mom_rank": m[i],
                      "money": r.money[i], "cost": r.cost[i], "left": r.left[i], "cell_n": r.count[r.cell[i]]})
    third = np.zeros(len(r.t), int)                   # thirds of 12-1 momentum inside the day and fifth
    third[:] = thirds_in(mom[r.t, r.col], r.cell)
    inner = r.cell.astype("int64") * 4 + third
    for h in HS:
        c = Cells(r, f"ret{h}")
        s = c.s[r.cell[i]]
        d[f"ret{h}"], d[f"win{h}"], d[f"gain{h}"], d[f"loss{h}"] = c.x[i], s[:, 1], s[:, 2], s[:, 3]
        n = np.bincount(inner)
        mean = np.bincount(inner, c.x.astype("float64")) / np.maximum(n, 1)
        d[f"mom_peer{h}"] = np.where((third[i] > 0) & (n[inner[i]] >= 2), mean[inner[i]], np.nan)
    d["peer_cost"] = (np.bincount(r.cell, r.cost) / r.count)[r.cell[i]]
    for h in (5, 20, 60):
        d[f"up{h}"], d[f"dn{h}"] = r.x[f"up{h}"][i], r.x[f"dn{h}"][i]
    d["before60"] = r.x["before60"][i]
    for k, hit in (("up30", r.x["up60"] >= .30), ("up50", r.x["up60"] >= .50), ("fell20", r.x["dn60"] <= -.20), ("fell30", r.x["dn60"] <= -.30), ("end_up50", r.x["ret60"] >= .5), ("end_dn20", r.x["ret60"] <= -.20)):
        d[k], d[f"peer_{k}"] = hit[i], (np.bincount(r.cell, hit) / r.count)[r.cell[i]]
    for h in (20, 60):
        d[f"peer_dn{h}"] = (np.bincount(r.cell, r.x[f"dn{h}"].astype("float64")) / r.count)[r.cell[i]]
    # every signal, with or without an outcome (known at the close)
    with np.errstate(invalid="ignore"):
        good = b.signal & np.all([np.isfinite(mv[k]) for k in ("r20", "z20", "r60", "z60")], axis=0)
        hit = good & (mv["r60"] >= STRONG)
        cross = hit & (lag(mv["r60"], 1) < STRONG)
    on = (np.arange(b.T) - b.start) % STEP == 0
    t, col = np.nonzero(hit & on[:, None])
    why, n = np.unique(b.why_not(t, col), return_counts=True)
    funnel = pd.DataFrame([{"group": group, "what": k or "평가 가능", "n": int(v)} for k, v in zip(why, n)])
    days = np.flatnonzero(on & (np.arange(b.T) >= b.start))
    first = spaced_mask(cross)
    note = {"symbols": len(b.p.symbols), "symbols_in_rows": len(np.unique(r.col)), "rows": len(r.t), "grid": len(grid), "grid_days": days.tolist(), "per_day": (hit & on[:, None]).sum(axis=1)[days].tolist(),
            "cross_all": int(cross.sum()), "cross": int(first.sum()), "cross_live": int((first & b.live).sum()), "cross_names": int(first.any(axis=0).sum()), "cross_years": np.bincount(b.year[np.nonzero(first)[0]], minlength=2024)[1994:].tolist(),
            "sessions": int((np.arange(b.T) >= b.start).sum()), "signal_days": int(hit.sum())}
    return d, funnel, note


def looks_a(d: pd.DataFrame) -> dict:
    y, m = d["y"].to_numpy(), d["money"].to_numpy()
    return {"전체": np.ones(len(d), bool), "1994–2003": y <= 2003, "2004–2013": (y > 2003) & (y <= 2013), "2014–2023": y >= 2014, "1999·2000·2009·2020년 제외": ~np.isin(y, REBOUND), "거래대금 500만 달러 미만": m < 5e6,
            "거래대금 500만–2,000만 달러": (m >= 5e6) & (m < 2e7), "거래대금 2,000만 달러 이상": m >= 2e7, "거래대금 500만 달러 이상": m >= 5e6, "2014–2023, 500만 달러 이상": (y >= 2014) & (m >= 5e6)}


def line_a(d: pd.DataFrame, h: int, block: str | None = None) -> dict:
    x = d[f"ret{h}"].to_numpy()
    b = d[block or ("y" if h >= 40 else "q")].to_numpy()
    v = tell(x, d["cost"].to_numpy(), d["y"].to_numpy(), d["name"].to_numpy(), d["t"].to_numpy()) | beside(x, d[[f"win{h}", f"gain{h}", f"loss{h}"]].to_numpy(), b)
    return v | {"peer_net_mean": v["peer_mean"] - d["peer_cost"].mean(), "vol": d["vol"].median(), "q5": (d["fifth"] == 5).mean(), "value_mid": d["r60"].median()}


def judge_a(main: dict) -> str:
    return "가설 지지 (상대수익률)" if main["diff_mean_low"] > 0 else "근거 부족"


def apart(d: pd.DataFrame, gap: int = MAIN) -> np.ndarray:
    """The first row of a name, then the next one at least `gap` sessions later: holding windows of one name never overlap."""
    keep = np.zeros(len(d), bool)
    t = d["t"].to_numpy()
    for i in d.groupby("name", sort=False).indices.values():
        i = i[np.argsort(t[i])]
        last = -10 ** 6
        for j in i:
            if t[j] - last >= gap:
                keep[j], last = True, t[j]
    return keep


def tables_a(d: pd.DataFrame, funnel: pd.DataFrame, notes: list[dict]) -> dict:
    d = d.copy()
    d["name"] = d["group"].to_numpy("int64") * 100_000 + d["col"].to_numpy()
    s = d[d["strong"]].reset_index(drop=True)
    main = line_a(s, MAIN)
    out = {"main": pd.DataFrame([{"question": "60일 +50% 이상, 60거래일 상대 수익률", "answer": judge_a(main), **main}])}
    rows = []
    for name, (lo, hi) in SETS.items():
        g = s[(s["r60"] >= lo) & (s["r60"] < hi)]
        for look, keep in looks_a(g).items():
            if keep.sum() >= LEAST:
                rows += [{"set": name, "look": look, "h": h, **line_a(g[keep], h)} for h in HS]
    out["detail"] = pd.DataFrame(rows)
    out["groups"] = pd.DataFrame([{"group": int(k), **line_a(g, MAIN)} for k, g in s.groupby("group")])
    rel = s["ret60"] - s["gain60"] + s["loss60"]
    out["years"] = pd.DataFrame([{"year": int(k), "n": len(g), "names": g["name"].nunique(), "mean": g["ret60"].mean(), "median": g["ret60"].median(), "diff_mean": rel[g.index].mean(), "net_mean": (g["ret60"] - g["cost"]).mean(), "without_year": rel[s["y"] != k].mean()} for k, g in s.groupby("y")])
    alone = s[apart(s)]
    day = s.assign(rel=rel).groupby("t").agg(rel=("rel", "mean"), y=("y", "first"))
    v, lo, hi = es.interval(day["rel"], day["y"])
    out["dependence"] = pd.DataFrame([{"way": "주 분석 (연도를 다시 뽑음)", **line_a(s, MAIN)}, {"way": "종목을 다시 뽑음", **line_a(s, MAIN, "name")}, {"way": "같은 종목은 60거래일 이상 떨어진 행만", **line_a(alone, MAIN)},
                                      {"way": "관찰일마다 같은 무게", "n": len(s), "days": len(day), "diff_mean": v, "diff_mean_low": lo, "diff_mean_high": hi}])
    rows = []
    for what, g in (("12-1개월 상위 10%", d[d["mom_rank"] > TOP]), ("60일 +50% 이상, 12-1개월 상위 10%", s[s["mom_rank"] > TOP]), ("60일 +50% 이상, 12-1개월 상위 10% 아님", s[s["mom_rank"] <= TOP]), ("12-1개월 상위 10%, 60일 +50% 미만", d[(d["mom_rank"] > TOP) & ~d["strong"]]),
                    ("60일 +50% 이상, 12-1개월 값 없음", s[s["mom_rank"].isna()])):
        for look in ("전체", "2014–2023", "1999·2000·2009·2020년 제외"):
            k = looks_a(g)[look]
            if k.sum() >= LEAST:
                rows += [{"set": what, "look": look, "h": h, "share_of_strong": g["strong"][k].sum() / max(looks_a(s)[look].sum(), 1), **line_a(g[k], h)} for h in (20, 60)]
    out["momentum"] = pd.DataFrame(rows)
    rows = []
    for look in ("전체", "2014–2023", "1999·2000·2009·2020년 제외"):
        g = s[looks_a(s)[look]]
        for h in (20, 60):
            v, lo, hi = es.interval(g[f"ret{h}"] - g[f"mom_peer{h}"], g["y" if h >= 40 else "q"])
            rows.append({"look": look, "h": h, "n": int(np.isfinite(g[f"mom_peer{h}"]).sum()), "diff": v, "low": lo, "high": hi})
    out["momentum_matched"] = pd.DataFrame(rows)       # peers of the same day, fifth and third of 12-1 momentum
    rows = []
    for name, (lo, hi) in SETS.items():
        g0 = s[(s["r60"] >= lo) & (s["r60"] < hi)]
        for look, keep in looks_a(g0).items():
            g = g0[keep]
            if len(g) < LEAST:
                continue
            w = g["before60"].dropna()
            rows.append({"set": name, "look": look, "n": len(g), **{k: g[k].mean() for k in ("up30", "up50", "fell20", "fell30", "end_up50", "end_dn20")}, **{f"peer_{k}": g[f"peer_{k}"].mean() for k in ("up30", "up50", "fell20", "fell30", "end_up50", "end_dn20")},
                         **{f"dn{h}_mean": g[f"dn{h}"].mean() for h in (5, 20, 60)}, **{f"dn{h}_mid": g[f"dn{h}"].median() for h in (5, 20, 60)}, "peer_dn20_mean": g["peer_dn20"].mean(), "peer_dn60_mean": g["peer_dn60"].mean(), "up60_mid": g["up60"].median(),
                         "winners": len(w), "before_mid": w.median(), "before_p25": w.quantile(.25), "before_p10": w.quantile(.10), "before_below10": (w <= -.10).mean(), "before_below20": (w <= -.20).mean(), "ended": (g["left"] < 60).mean()})
    out["room"] = pd.DataFrame(rows)
    out["funnel"] = funnel.groupby("what", sort=False)["n"].sum().reset_index()
    n = np.sum([x["per_day"] for x in notes], axis=0)
    symbols, sessions = sum(x["symbols"] for x in notes), notes[0]["sessions"]
    out["frequency"] = pd.DataFrame([{"symbols": symbols, "symbols_in_rows": sum(x["symbols_in_rows"] for x in notes), "rows": sum(x["rows"] for x in notes), "grid_rows": sum(x["grid"] for x in notes), "strong_signals": int(n.sum()), "strong_live": len(s), "strong_names": s["name"].nunique(),
                                      "observed_days": len(n), "per_day_mean": n.mean(), "per_day_median": np.median(n), "per_day_p90": np.quantile(n, .9), "per_day_max": int(n.max()), "days_without": (n == 0).mean(),
                                      "cross_all": sum(x["cross_all"] for x in notes), "cross": sum(x["cross"] for x in notes), "cross_live": sum(x["cross_live"] for x in notes), "cross_names": sum(x["cross_names"] for x in notes),
                                      "cross_per_day": sum(x["cross"] for x in notes) / sessions, "cross_per_year": sum(x["cross"] for x in notes) / 30, "signal_days_per_cross": sum(x["signal_days"] for x in notes) / max(sum(x["cross"] for x in notes), 1)}])
    c = np.sum([x["cross_years"] for x in notes], axis=0)
    out["cross_years"] = pd.DataFrame({"year": np.arange(1994, 1994 + len(c)), "first_crossings": c})
    return out


def same_as_c08(s: pd.DataFrame, old: pd.DataFrame) -> pd.DataFrame:
    """Every number that C-08 stored for the two bins above +50%, beside the numbers of this code."""
    s = s[s["strong"]].assign(name=lambda x: x["col"])
    old = old[(old["track"] == "B") & (old["axis"] == "r60") & (old["how"] == "고정 간격") & (old["from"] >= STRONG)]
    rows = []
    for o in old.to_dict("records"):
        g = s[(s["r60"] >= o["from"]) & (s["r60"] < o["to"])]
        v = line_a(g[looks_a(g)[o["look"]]], int(o["h"]))
        for k in ("n", "names", "mean", "win", "payoff", "factor", "median", "net_mean", "top5_gross", "peer_mean", "diff_mean", "diff_mean_low", "diff_mean_high", "peer_payoff", "diff_payoff_low", "diff_payoff_high", "mean_low", "mean_high"):
            rows.append({"from": o["from"], "look": o["look"], "h": o["h"], "what": k, "c08": o[k], "now": v[k], "gap": v[k] - o[k], "same": abs(v[k] - o[k]) <= 2e-5 * max(abs(o[k]), 1e-3) + 1e-7})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- B. what twenty and five sessions add

def shape(b: Board, mv: dict) -> dict:
    """What the closes up to day t show (float32, sessions x names). L = log return."""
    c, out = b.c, {}
    with np.errstate(all="ignore"):
        for k, (new, old) in {"L60": (0, 60), "L40": (20, 60), "L20": (0, 20), "L55": (5, 60), "L5": (0, 5)}.items():
            out[k] = np.log(lag(c, new) / lag(c, old))
        s = lag(b.vol, 60)                            # volatility that ended before the sixty sessions began
        for k, n in {"L60": 60, "L40": 40, "L20": 20, "L55": 55, "L5": 5}.items():
            out[k.replace("L", "S")] = out[k] / (s * np.sqrt(n))
        out["share"] = out["L20"] / out["L60"]
        out["accel"] = (out["L5"] / 5 - out["L55"] / 55) * np.sqrt(5) / lag(b.vol, 5)      # pace of five sessions against the 55 before
        high = roll(c, 60, "max")
        out["depth"] = c / high - 1
        out["shrink"] = roll(b.g, 10, "std", 8) / b.vol
        top, low = roll(c, 20, "max"), roll(c, 20, "min")
        out["hold"] = np.where(top > low, (c - low) / (top - low), np.nan)
        worst = roll(out["depth"], 20, "min")          # deepest close below the running 60-session high in the last 20 sessions
        out["worst"] = worst
        out["recover"] = np.where(worst <= -.10, 1 - out["depth"] / worst, np.nan)
        out["er60"] = (c - lag(c, 60)) / roll(np.abs(c - lag(c, 1)), 60, "sum")
    return {k: np.where(np.isfinite(v), v, np.nan).astype("float32") for k, v in out.items()} | {"r20": mv["r20"], "r60": mv["r60"], "r5": mv["r5"], "z20": mv["z20"], "z60": mv["z60"]}


class Look:
    """Rows of group 0 with their shape, and the peer sums of every horizon."""

    def __init__(self, r: Rows, mv: dict):
        self.r, self.s = r, shape(r.b, mv)
        self.cells = {h: Cells(r, f"ret{h}") for h in HB}
        self.grid = grid_rows(r, mv)

    def v(self, k: str, i: np.ndarray) -> np.ndarray:
        return self.s[k][self.r.t[i], self.r.col[i]]

    def line(self, i: np.ndarray, h: int) -> dict:
        r, x = self.r, self.r.x[f"ret{h}"][i]
        w = r.x["before60"][i]
        w = w[np.isfinite(w)]
        peer = lambda k: (np.bincount(r.cell, r.x[k].astype("float64")) / r.count)[r.cell[i]].mean()
        return tell(x, r.cost[i], r.y[i], r.col[i], r.t[i]) | self.cells[h].compare(i, h) | {"vol": np.median(r.vol[i]), "q5": (r.fifth[i] == 5).mean(), "dn5": r.x["dn5"][i].mean(), "peer_dn5": self.peer_dn(5, i), "dn20": r.x["dn20"][i].mean(), "peer_dn20": self.peer_dn(20, i),
                                                                                           "up30": (r.x["up60"][i] >= .30).mean(), "dn60_20": (r.x["dn60"][i] <= -.20).mean(), "before_mid": np.median(w) if len(w) >= 30 else np.nan, "before_below10": (w <= -.10).mean() if len(w) >= 30 else np.nan}

    def peer_dn(self, h: int, i: np.ndarray) -> float:
        if not hasattr(self, "_dn"):
            self._dn = {k: np.bincount(self.r.cell, self.r.x[f"dn{k}"].astype("float64")) / self.r.count for k in (5, 20)}
        return self._dn[h][self.r.cell[i]].mean()

    def lines(self, i: np.ndarray, only=LOOKS_B, hs=HB, **key) -> list[dict]:
        out = []
        for name, keep in looks(self.r, i).items():
            if name in only and keep.sum() >= LEAST:
                out += [{**key, "look": name, "h": h, **self.line(i[keep], h)} for h in hs]
        return out


def table_overlap(o: Look) -> tuple[pd.DataFrame, pd.DataFrame]:
    """How often the two strengths are the same names, and what followed when only one of them was there."""
    r, i = o.r, o.grid
    day = r.t[i].astype("int64")
    pct = {k: pd.Series(o.v(k, i)).groupby(day).rank(pct=True).to_numpy() for k in ("r20", "r60")}
    val = {k: o.v(k, i) for k in ("r20", "r60", "z20", "z60")}
    pairs = {"r20 ≥ 20%, r60 ≥ 30%": (val["r20"] >= .20, val["r60"] >= .30), "r20 ≥ 30%, r60 ≥ 50%": (val["r20"] >= .30, val["r60"] >= .50), "r20 ≥ 50%, r60 ≥ 50%": (val["r20"] >= .50, val["r60"] >= .50),
             "Z20 ≥ 2, Z60 ≥ 2": (val["z20"] >= 2, val["z60"] >= 2), "그날 상위 10%": (pct["r20"] > .9, pct["r60"] > .9)}
    rows, sets = [], []
    for name, (a, z) in pairs.items():
        both = a & z
        rows.append({"pair": name, "n": len(i), "short": int(a.sum()), "long": int(z.sum()), "both": int(both.sum()), "long_given_short": both.sum() / a.sum(), "short_given_long": both.sum() / z.sum(), "of_either": both.sum() / (a | z).sum(), "lift": both.mean() / (a.mean() * z.mean()),
                     "short_names": len(np.unique(r.col[i[a]])), "both_names": len(np.unique(r.col[i[both]]))})
        if name.startswith(("r20 ≥ 20", "r20 ≥ 30", "Z20")):
            for who, k in (("둘 다", both), ("20일만", a & ~z), ("60일만", z & ~a), ("20일 전체", a), ("60일 전체", z)):
                sets += o.lines(i[k], pair=name, who=who)
    return pd.DataFrame(rows), pd.DataFrame(sets)


RISES = ((.20, .30), (.30, .50), (.50, inf), (.30, inf))
SHARES = (-inf, 0, 1 / 3, 2 / 3, 1, inf)


def table_share(o: Look) -> pd.DataFrame:
    """Strong sixty sessions by how much of the (log) rise came in the last twenty."""
    i, rows = o.grid, []
    r60, part = o.v("r60", i), bins(o.v("share", i), SHARES)
    for lo, hi in RISES:
        for j in range(len(SHARES) - 1):
            k = i[(r60 >= lo) & (r60 < hi) & (part == j)]
            if len(k) >= LEAST:
                rows += o.lines(k, only=LOOKS_B[:3], rise_from=lo, rise_to=hi, share_from=SHARES[j], share_to=SHARES[j + 1], rise_mid=np.median(o.v("r60", k)), r20_mid=np.median(o.v("r20", k)))
    return pd.DataFrame(rows)


def table_cross(o: Look) -> tuple[pd.DataFrame, dict]:
    """C-05's five by five for windows that do not overlap: the earlier part (rows, ranked inside the day) and the recent
    part (columns, ranked inside the day and row), in % and in units of the volatility before the window."""
    rows, kept = [], {}
    i = o.grid
    day = o.r.t[i].astype("int64")
    for kind, a, z in (("40일 × 20일", "L40", "L20"), ("55일 × 5일", "L55", "L5"), ("40일 × 20일 (σ)", "S40", "S20"), ("55일 × 5일 (σ)", "S55", "S5")):
        old, new = o.v(a, i), o.v(z, i)
        p = thirds_in(old, day, 5)
        s = thirds_in(new, day * 10 + p, 5)
        kept[kind] = (p, s)
        for x in range(1, 6):
            for y in range(0, 6):
                k = (p == x) & ((s == y) | (y == 0))
                rows += o.lines(i[k], only=LOOKS_B[:3] if y in (0, 1, 5) else LOOKS_B[:1], kind=kind, early=x, recent=y, early_mid=np.median(np.expm1(o.v(a.replace("S", "L"), i[k]))), recent_mid=np.median(np.expm1(o.v(z.replace("S", "L"), i[k]))))
    return pd.DataFrame(rows), kept


def gap(o: Look, i: np.ndarray, j: np.ndarray, h: int) -> dict:
    """Mean of the peer-relative returns of rows i minus that of rows j, years (quarters) resampled together."""
    r, c = o.r, o.cells[h]
    rel = lambda k: c.x[k] - (c.s[r.cell[k], 2] - c.s[r.cell[k], 3])
    bi, bj = r.block(i, h), r.block(j, h)
    u, code = np.unique(np.r_[bi, bj], return_inverse=True)
    one = lambda k, b: np.stack([np.bincount(b, rel(k), len(u)), np.bincount(b, minlength=len(u))], axis=1)
    a, z, pick = one(i, code[:len(i)]), one(j, code[len(i):]), resample(len(u))
    f = lambda w: (w @ a)[:, 0] / (w @ a)[:, 1] - (w @ z)[:, 0] / (w @ z)[:, 1]
    with np.errstate(all="ignore"):
        lo, hi = np.nanquantile(f(pick), [.025, .975])
    return {"n": len(i), "n_other": len(j), "diff": f(np.ones((1, len(u))))[0], "low": lo, "high": hi}


def table_gaps(o: Look, kept: dict) -> pd.DataFrame:
    rows, i = [], o.grid
    for kind, (p, s) in kept.items():
        cell = lambda x, y: (p == x) & (s == y)
        for name, a, z in (("강한 앞 추세: 최근 상위 − 최근 하위", cell(5, 5), cell(5, 1)), ("약한 앞 추세: 최근 상위 − 최근 하위", cell(1, 5), cell(1, 1)), ("최근 상위: 강한 앞 추세 − 약한 앞 추세", cell(5, 5), cell(1, 5)),
                           ("앞 추세 상위 20% − 하위 20%", p == 5, p == 1)):
            for look, keep in looks(o.r, i).items():
                if look in LOOKS_B[:3] and min((a & keep).sum(), (z & keep).sum()) >= LEAST:
                    rows += [{"kind": kind, "what": name, "look": look, "h": h, **gap(o, i[a & keep], i[z & keep], h)} for h in HB]
    return pd.DataFrame(rows)


BURST = (-inf, -.15, -.10, -.05, 0, .05, .10, .15, .20, .30, inf)


def table_burst(o: Look) -> pd.DataFrame:
    """The last five sessions in fixed steps, every trading day, by the trend of the 55 sessions before them."""
    r = o.r
    i = np.arange(len(r.t))
    old, new = o.v("L55", i), o.v("L5", i)
    ok = np.isfinite(old) & np.isfinite(new)
    i, old, new = i[ok], np.expm1(old[ok]), np.expm1(new[ok])
    p, part, rows = thirds_in(old, r.t[i].astype("int64"), 5), bins(new, BURST), []
    for name, k in (("약한 앞 추세 (하위 20%)", p == 1), ("가운데 60%", (p > 1) & (p < 5)), ("강한 앞 추세 (상위 20%)", p == 5), ("앞 55일 +50% 이상", old >= .50)):
        for j in range(len(BURST) - 1):
            e = i[k & (part == j)]
            if len(e) >= LEAST:
                rows += o.lines(e, only=LOOKS_B[:3], trend=name, r5_from=BURST[j], r5_to=BURST[j + 1], r5_mid=np.median(o.v("r5", e)), early_mid=np.expm1(np.median(o.v("L55", e))))
    return pd.DataFrame(rows)


FORMS = {"depth": "60일 고가까지 거리", "shrink": "최근 10일 변동성 ÷ 60일 변동성", "hold": "최근 20일 종가 범위 안의 위치", "recover": "10% 넘게 내린 뒤 되찾은 비율", "accel": "최근 5일 속도 − 앞 55일 속도 (σ)", "er60": "60일 경로 효율 ER60", "L5": "최근 5일 수익률"}


def strong_rows(o: Look) -> np.ndarray:
    """Rows whose trend of 60 to 5 sessions ago is in the day's top fifth."""
    i = o.grid
    return i[thirds_in(o.v("L55", i), o.r.t[i].astype("int64"), 5) == 5]


def kinds(o: Look, i: np.ndarray) -> np.ndarray:
    """Four shapes of the last sessions, the first that fits."""
    v = {k: o.v(k, i) for k in ("accel", "depth", "shrink", "worst", "recover")}
    with np.errstate(invalid="ignore"):
        return np.select([(v["accel"] >= 1.5) & (v["depth"] >= -.02), (v["depth"] <= -.10) & (v["recover"] < .5), (v["worst"] <= -.10) & (v["recover"] >= .5), (v["depth"] >= -.05) & (v["shrink"] <= .7)],
                         ["가속", "조정 중", "조정 뒤 재상승", "고가 근처 변동성 수축"], "그 밖")


def table_forms(o: Look) -> tuple[pd.DataFrame, pd.DataFrame]:
    i, rows, four = strong_rows(o), [], []
    day = o.r.t[i].astype("int64")
    for f, label in FORMS.items():
        x = o.v(f, i)
        p = thirds_in(x, day, 5)
        for j in range(1, 6):
            k = p == j
            if k.sum() >= LEAST:
                rows += o.lines(i[k], only=LOOKS_B[:3], form=f, label=label, part=j, value=np.median(x[k]), early_mid=np.expm1(np.median(o.v("L55", i[k]))))
    kind = kinds(o, i)
    for name in ("가속", "고가 근처 변동성 수축", "조정 중", "조정 뒤 재상승", "그 밖"):
        k = i[kind == name]
        if len(k) >= LEAST:
            four += o.lines(k, shape=name, share=len(k) / len(i), early_mid=np.expm1(np.median(o.v("L55", k))), r5_mid=np.median(o.v("r5", k)))
    four += o.lines(i, shape="강한 앞 추세 전체", share=1.0, early_mid=np.expm1(np.median(o.v("L55", i))), r5_mid=np.median(o.v("r5", i)))
    return pd.DataFrame(rows), pd.DataFrame(four)


def matched(o: Look, i: np.ndarray, match: str, value: str) -> tuple[np.ndarray, np.ndarray]:
    """(rows with the higher value, rows with the lower value): neighbours in `match` inside a day and volatility fifth."""
    m, v = o.v(match, i), o.v(value, i)
    ok = np.isfinite(m) & np.isfinite(v)
    i, m, v = i[ok], m[ok], v[ok]
    cell = o.r.cell[i]
    order = np.lexsort((o.r.col[i], m, cell))
    i, m, v, cell = i[order], m[order], v[order], cell[order]
    place = np.arange(len(i)) - np.r_[0, np.flatnonzero(np.diff(cell)) + 1][np.cumsum(np.r_[0, np.diff(cell) != 0])] if len(i) else np.zeros(0, int)
    a = np.flatnonzero(place[:-1] % 2 == 0) if len(i) else np.zeros(0, int)
    a = a[(cell[a] == cell[a + 1]) & (m[a + 1] - m[a] <= CALIPER) & (v[a] != v[a + 1])]
    up = v[a + 1] > v[a]
    return i[np.where(up, a + 1, a)], i[np.where(up, a, a + 1)]


PAIRS = (("20일 | 60일 같음", "전체", "L60", "L20"), ("20일 | 60일 같음", "60일 +30% 이상", "L60", "L20"), ("20일 | 앞 40일 같음 (비중복)", "전체", "L40", "L20"), ("20일 | 앞 40일 같음 (비중복)", "앞 40일 상위 20%", "L40", "L20"),
         ("5일 | 60일 같음", "60일 +30% 이상", "L60", "L5"), ("5일 | 앞 55일 같음 (비중복)", "전체", "L55", "L5"), ("5일 | 앞 55일 같음 (비중복)", "앞 55일 상위 20%", "L55", "L5"), ("고가까지 거리 | 앞 55일 같음", "앞 55일 상위 20%", "L55", "depth"),
         ("변동성 비율 | 앞 55일 같음", "앞 55일 상위 20%", "L55", "shrink"), ("20일 범위 위치 | 앞 55일 같음", "앞 55일 상위 20%", "L55", "hold"), ("되찾은 비율 | 앞 55일 같음", "앞 55일 상위 20%", "L55", "recover"), ("ER60 | 60일 같음", "60일 +30% 이상", "L60", "er60"))


def population(o: Look, name: str) -> np.ndarray:
    i = o.grid
    if name == "60일 +30% 이상":
        return i[o.v("r60", i) >= .30]
    if name == "앞 55일 상위 20%":
        return strong_rows(o)
    if name == "앞 40일 상위 20%":
        return i[thirds_in(o.v("L40", i), o.r.t[i].astype("int64"), 5) == 5]
    return i


def pair_line(o: Look, a: np.ndarray, z: np.ndarray, h: int) -> dict:
    r, x, y = o.r, o.r.x[f"ret{h}"][a], o.r.x[f"ret{h}"][z]
    _, b = np.unique(r.block(a, h), return_inverse=True)
    size = b.max() + 1
    pick = resample(size)
    n = np.bincount(b, minlength=size)
    out = {"n": len(a), "names": len(np.unique(np.r_[r.col[a], r.col[z]]))}
    many = {"mean": x - y, "net": (x - r.cost[a]) - (y - r.cost[z]), "win": (x > 0).astype(float) - (y > 0)}
    if h == HB[0]:
        many |= {"dn5": r.x["dn5"][a] - r.x["dn5"][z]}
    if h == 20:
        many |= {"dn20": r.x["dn20"][a] - r.x["dn20"][z]}
    if h == 60:
        many |= {"up30": (r.x["up60"][a] >= .3).astype(float) - (r.x["up60"][z] >= .3), "dn60_20": (r.x["dn60"][a] <= -.2).astype(float) - (r.x["dn60"][z] <= -.2)}
    for k, d in many.items():
        s = np.bincount(b, d.astype("float64"), size)
        lo, hi = np.quantile((pick @ s) / (pick @ n), [.025, .975])
        out |= {f"{k}": s.sum() / len(a), f"{k}_low": lo, f"{k}_high": hi}
    pa, pz = by_block(parts(x), b, size), by_block(parts(y), b, size)
    va, vz = ratios(pa.sum(axis=0)), ratios(pz.sum(axis=0))
    lo, hi = np.nanquantile(ratios(pick @ pa)[:, 2] - ratios(pick @ pz)[:, 2], [.025, .975])
    return out | {"high_mean": va[0], "low_mean": vz[0], "high_payoff": va[2], "low_payoff": vz[2], "payoff": va[2] - vz[2], "payoff_low": lo, "payoff_high": hi, "high_factor": va[3], "low_factor": vz[3], "high_net": (x - r.cost[a]).mean(), "low_net": (y - r.cost[z]).mean()}


def table_pairs(o: Look) -> pd.DataFrame:
    rows = []
    for name, who, match, value in PAIRS:
        i = population(o, who)
        a, z = matched(o, i, match, value)
        if len(a) < LEAST:
            continue
        far = np.abs(o.v(value, a) - o.v(value, z))
        far = far >= np.quantile(far, 2 / 3)
        for look, keep in looks(o.r, a).items():
            if look not in LOOKS_B:
                continue
            for size, k in (("모든 쌍", keep), ("차이가 큰 1/3", keep & far)):
                if k.sum() < LEAST:
                    continue
                p, q = a[k], z[k]
                about = {"pair": name, "who": who, "look": look, "size": size, "covered": 2 * len(a) / len(i), "high_value": np.median(o.v(value, p)), "low_value": np.median(o.v(value, q)), "match_gap": np.mean(o.v(match, p) - o.v(match, q)),
                         "vol_gap": np.mean(o.r.vol[p] / o.r.vol[q] - 1), "r60_mid": np.median(o.v("r60", p))}
                rows += [{**about, "h": h, **pair_line(o, p, q, h)} for h in HB]
    return pd.DataFrame(rows)


def judge_b(d: pd.DataFrame) -> pd.DataFrame:
    """The reading fixed before the run, on all pairs. A role is a hypothesis from a sample that was looked at many times."""
    rows = []
    need = LOOKS_B[:3]
    for (name, who), g in d[d["size"] == "모든 쌍"].groupby(["pair", "who"], sort=False):
        t = g.set_index(["look", "h"])

        def holds(k, h):
            if not all((x, h) in t.index for x in need):
                return False
            v = t.loc[(need[0], h)]
            return bool(v[f"{k}_low"] * v[f"{k}_high"] > 0 and all(np.sign(t.loc[(x, h), k]) == np.sign(v[k]) for x in need[1:]))
        late, soon, risk = [h for h in (20, 60) if holds("mean", h)], [h for h in (5, 10) if holds("mean", h)], [h for k, h in (("dn5", 5), ("dn20", 20)) if holds(k, h)]
        role = (["종목 선별"] if late else []) + (["진입 시점"] if soon and not late else []) + (["초기 역행"] if risk else [])
        rows.append({"pair": name, "who": who, "selection_h": " · ".join(map(str, late)), "timing_h": " · ".join(map(str, soon)), "adverse_h": " · ".join(map(str, risk)), "role": " + ".join(role) or "근거 부족"})
    return pd.DataFrame(rows)


def table_slopes(o: Look) -> pd.DataFrame:
    """Return on the earlier and the recent part together, inside a day and volatility fifth, both in the same unit
    (volatility x sqrt(60)). Their difference says what moving the rise into the recent part changes at the same r60."""
    rows, i = [], o.grid
    r = o.r
    unit = r.vol[i] * np.sqrt(60)
    for kind, old, new in (("40일 + 20일", "L40", "L20"), ("55일 + 5일", "L55", "L5")):
        x = np.column_stack([o.v(old, i) / unit, o.v(new, i) / unit]).astype("float64")
        x = np.clip(x, *np.quantile(x, [.01, .99], axis=0))
        _, cell = np.unique(r.cell[i], return_inverse=True)
        n = np.bincount(cell)
        flat = lambda v: v - (np.bincount(cell, v) / n)[cell]
        x = np.column_stack([flat(x[:, 0]), flat(x[:, 1])])
        for look, keep in looks(r, i).items():
            if look not in LOOKS_B[:3] or keep.sum() < LEAST:
                continue
            for h in HB:
                y = flat(r.x[f"ret{h}"][i].astype("float64"))[keep]
                xx = x[keep]
                _, b = np.unique(r.block(i[keep], h), return_inverse=True)
                size = b.max() + 1
                m = np.stack([np.bincount(b, v, size) for v in (xx[:, 0] ** 2, xx[:, 0] * xx[:, 1], xx[:, 1] ** 2, xx[:, 0] * y, xx[:, 1] * y)], axis=1)

                def solve(s):
                    a, c, d, u, v = np.moveaxis(s, -1, 0)
                    det = a * d - c * c
                    p, q = (d * u - c * v) / det, (a * v - c * u) / det
                    return np.stack([p, q, q - p], axis=-1)
                v, (lo, hi) = solve(m.sum(axis=0)), np.quantile(solve(resample(size) @ m), [.025, .975], axis=0)
                rows.append({"kind": kind, "look": look, "h": h, "n": int(keep.sum())} | {f"{k}{s}": w[j] for j, k in enumerate(("early", "recent", "recent_minus_early")) for s, w in (("", v), ("_low", lo), ("_high", hi))})
    return pd.DataFrame(rows)


def explore(r: Rows, mv: dict, done=lambda *_: None) -> dict:
    o, t = Look(r, mv), {}
    t["overlap"], t["sets"] = table_overlap(o)
    t["share"] = table_share(o)
    done("B1 겹침과 최근 몫")
    t["cross"], kept = table_cross(o)
    t["gaps"], t["slopes"] = table_gaps(o, kept), table_slopes(o)
    done("B1 · B2 비중복 교차표")
    t["burst"] = table_burst(o)
    t["forms"], t["shapes"] = table_forms(o)
    done("B2 단기 움직임과 가격 구조")
    t["pairs"] = table_pairs(o)
    t["roles"] = judge_b(t["pairs"])
    done("짝 비교와 역할")
    i = o.grid
    t["values"] = pd.DataFrame([{"value": k, "n": int(np.isfinite(v).sum()), **{f"p{q}": np.nanquantile(v, q / 100) for q in (1, 5, 25, 50, 75, 95, 99)}} for k, v in ((k, o.v(k, i)) for k in o.s)])
    return t


# --------------------------------------------------------------------------- run

class Clock:
    def __init__(self, log):
        self.began = self.last = time.time()
        self.spent, self.log = {}, log

    def __call__(self, what: str) -> None:
        now = time.time()
        self.spent[what] = round(now - self.last, 1)
        self.last = now
        self.log(f"[{now - self.began:5.0f}초] {what} ({a8.peak_mb() or 0:,.0f} MB)")


def rows_of(p: bm.Prices, money: np.ndarray | None = None) -> tuple[Board, Rows, dict]:
    none = np.full(p.close.shape, np.nan, "float32")
    b = Board(p, none, none, *bm.volatility(p))
    return b, Rows(b, money), moves(b)


def folders(out: Path) -> tuple[Path, Path]:
    public, private = Path(out) / "public", Path(out) / "private"
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    return public, private


def write(public: Path, tables: dict, meta: dict, clock: Clock, figures: str | None) -> None:
    for n, d in tables.items():
        d.to_csv(public / f"{n}.csv", index=False, float_format="%.6g")
    clock("표 저장")
    peak = a8.peak_mb()
    (public / "meta.json").write_text(json.dumps({"task": "C-09", "version": "v1", **meta, "from": bm.START, "to": bm.END, "seconds": round(time.time() - clock.began, 1), "seconds_by_part": clock.spent, "peak_memory_mb": peak, "seed": SEED, "bootstrap": BOOT, "smallest_group": LEAST,
                                                  "holdout_2024_used": False, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, ensure_ascii=False, indent=2), encoding="utf-8")
    if figures and find_spec("matplotlib") and find_spec("lab.trend_figures"):
        from . import trend_figures
        getattr(trend_figures, figures)(public, public / "figures")
        clock("그림")


def confirm(load, groups, out: Path, meta: dict, log=print) -> None:
    """A. Group by group, a finished group is not read again; the answer is written once."""
    public, private = folders(out)
    if (public / "main.csv").exists():
        raise SystemExit(f"이미 실행한 결과가 있습니다: {public} (확인은 한 번만)")
    clock, rows, funnels, notes = Clock(log), [], [], []
    for k in groups:
        done = private / f"group_{k}.json"
        if not done.exists():
            p, money = load(k)
            b, r, mv = rows_of(p, money)
            d, f, note = collect(b, r, mv, k)
            d["symbol"], d["date"] = p.symbols[d["col"]], p.dates[d["t"]]
            d.to_parquet(private / f"rows_{k}.parquet")
            f.to_parquet(private / f"funnel_{k}.parquet")
            done.write_text(json.dumps(note), encoding="utf-8")
            del p, money, b, r, mv, d, f
        rows.append(pd.read_parquet(private / f"rows_{k}.parquet"))
        funnels.append(pd.read_parquet(private / f"funnel_{k}.parquet"))
        notes.append(json.loads(done.read_text(encoding="utf-8")))
        clock(f"묶음 {k}: 종목 {notes[-1]['symbols']:,}개, 관찰 행 {notes[-1]['rows']:,}개")
    t = tables_a(pd.concat(rows, ignore_index=True), pd.concat(funnels, ignore_index=True), notes)
    write(public, t, meta | {"study": "A", "sample": f"groups {min(groups)}-{max(groups)} of 10", "symbols": sum(n["symbols"] for n in notes), "rows": sum(n["rows"] for n in notes)}, clock, "write_a")
    log(f"끝: {public}")


def check(load, out: Path, c08: Path, meta: dict, log=print) -> None:
    """The definitions only: the two bins above +50% of C-08, number by number. Nothing new is written about group 0."""
    public, _ = folders(out)
    clock = Clock(log)
    p, money = load(0)
    b, r, mv = rows_of(p, money)
    d, _, note = collect(b, r, mv, 0)
    s = same_as_c08(d, pd.read_csv(c08))
    clock("group 0 계산")
    write(public, {"same": s}, meta | {"study": "check", "sample": "group 0 of 10", "rows": note["rows"], "grid_rows": note["grid"], "strong_rows": int(d["strong"].sum()), "same": int(s["same"].sum()), "numbers": len(s)}, clock, None)
    log(f"C-08과 같은 값 {int(s['same'].sum())}/{len(s)}, 관찰 행 {note['rows']:,}, 5일 주기 {note['grid']:,}, +50% 이상 {int(d['strong'].sum()):,}")


def observe(load, out: Path, meta: dict, log=print) -> None:
    """B. Group 0 only."""
    public, _ = folders(out)
    clock = Clock(log)
    p, money = load(0)
    b, r, mv = rows_of(p, money)
    clock(f"행 {len(r.t):,}개")
    write(public, explore(r, mv, clock), meta | {"study": "B", "sample": "group 0 of 10", "symbols": len(p.symbols), "symbols_in_rows": int(len(np.unique(r.col))), "rows": len(r.t), "grid_rows": len(grid_rows(r, mv))}, clock, "write_b")
    log(f"끝: {public}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="60일 +50%의 추가 표본 확인(A)과 20일 · 5일 움직임의 관찰(B)")
    ap.add_argument("what", choices=("check", "confirm", "explore", "dry"))
    ap.add_argument("--panel", type=Path)
    ap.add_argument("--eligible", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--c08", type=Path, help="C-08의 curves.csv (check)")
    ap.add_argument("--code", default="", help="실행한 커밋 (기록용)")
    a = ap.parse_args(argv)
    if a.what == "dry":
        made = lambda k: (bm.dry_prices(200, 3200), None)
        confirm(made, (1, 2), a.out / "A", {"source": "synthetic"})
        return observe(made, a.out / "B", {"source": "synthetic"})
    if not a.panel or not a.eligible or (a.what == "check" and not a.c08):
        ap.error("--panel 과 --eligible 이 필요합니다 (check는 --c08도)")

    def load(k):
        p = es.load_group(a.panel, a.eligible, k)
        return p, ec.money_of(a.panel, p)
    meta = {"source": "CRSP panel_daily3000", "code": a.code}
    if a.what == "check":
        check(load, a.out, a.c08, meta)
    elif a.what == "confirm":
        confirm(load, range(1, 10), a.out, meta)
    else:
        observe(load, a.out, meta)


if __name__ == "__main__":
    main()
