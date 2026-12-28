"""C-14: 강세 종목이 드문 시장에서 나온 강세 신호의 수익은 어떤 시기 · 종목 · 수익 구조에서 생겼나 (group 0, 탐색).

    python -m lab.breadth_study run --panel DIR --stored FILE --eligible FILE --fix FILE --trades FILE --expected DIR --out DIR --code HASH

No trade is calculated here. The outcomes are the stored rows of C-13 (lab/winner_study.py, commit 4d13fc9); the only new thing read
from prices is one line per day: the share of strong names and the state of the market, with the definitions of winner_study.states.
Before anything else the stored tables of C-13 (states.csv: 32 lines) must come out again, digit for digit; if not, the run stops.

Plan: docs/research/lab/2026-12-28_breadth_01_plan.md, with the points fixed in the approval of 2026-12-28 19:32 KST:
an episode ends when the next evaluated signal of a rare day is more than 60 sessions away; leaving an episode out drops the trades of
every state in that period; the top trades are chosen by the absolute return and the same trades leave the relative return.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import asym_study as a8
from . import bigmove_study as bm
from . import clean_calendar as cc
from . import sell_study as ss
from . import winner_study as ws

HORIZONS = (250, 60)
RARE, MIDDLE, COMMON, REST, ALL = "드묾", "보통", "흔함", "나머지 (보통 + 흔함)", "모두"
GROUPS = {RARE: (RARE,), MIDDLE: (MIDDLE,), COMMON: (COMMON,), REST: (MIDDLE, COMMON), ALL: (RARE, MIDDLE, COMMON)}
BREADTH, SPY200, SPYHIGH = "+50% 이상 오른 종목의 비율", "SPY 200일 평균", "SPY 52주 고가까지"
WORDS = {"지난 5년의 하위 1/3": RARE, "가운데 1/3": MIDDLE, "지난 5년의 상위 1/3": COMMON}
SIDES = {SPY200: ("위", "아래"), SPYHIGH: ("−5% 안", "−15 – −5%", "−15% 아래")}
LOOKS = ws.LOOKS
GAP, SMALL, READ = 60, 5, 20                                       # sessions between episodes; cells that are only counted; cells that are read
TOPS, QUANTILES = (.01, .05, .10), (.10, .25, .50, .75, .90, .95, .99)
EDGES = {250: (-.5, -.3, 0, .5, 1, 2), 60: (-1 / 3, -.2, 0, .2, .5, 1)}
SHIFTS, APART, SEED = 200, 252, 20261228
EXPECTED = {"rows": 204950, "signals": 4182, "eligible_cells_1994_on": 1568030, "sessions": 8312, "signal_days_open": 7301}
KINDS = ("win", "fail", "deep")


# --------------------------------------------------------------------------- the one new thing: a line per day

def daily(p: bm.Prices, b) -> pd.DataFrame:
    """Share of strong names, its rank in the last 1,260 sessions and the states of the evening of each day (winner_study.states)."""
    said = ws.states(SimpleNamespace(p=p, b=b, T=len(p.dates)))
    ok = p.eligible & (b.fifth > 0)
    count = ok.sum(axis=1)
    r60 = ss.moves(SimpleNamespace(c=b.c, vol=b.vol))["r60"]
    with np.errstate(all="ignore"):
        strong = (ok & (r60 >= ss.STRONG)).sum(axis=1)
        share = np.where(count >= 30, strong / count, np.nan)
    rank = ws.trailing(share)
    state = np.where(np.isfinite(rank), np.array([RARE, MIDDLE, COMMON], object)[np.searchsorted((1 / 3, 2 / 3), np.nan_to_num(rank))], None)
    theirs = said[BREADTH].map(WORDS)
    if not (pd.Series(state).fillna("") == theirs.fillna("")).all():
        raise AssertionError("시장 폭의 상태가 winner_study.states와 다름")
    return pd.DataFrame({"t": np.arange(len(p.dates)), "date": p.dates, "names": count, "strong": strong, "share": share, "rank": rank, "state": state, SPY200: said[SPY200], SPYHIGH: said[SPYHIGH],
                         "looked_back": pd.Series(share).rolling(1260, min_periods=1).count().astype(int), "spy": p.spy})


# --------------------------------------------------------------------------- stored trades + the day

def join(d: pd.DataFrame, days: pd.DataFrame) -> pd.DataFrame:
    """The state of its day beside every stored row; t and date must agree."""
    at = days.iloc[d["t"]]
    if not (pd.DatetimeIndex(at["date"]) == pd.DatetimeIndex(d["date"])).all():
        raise SystemExit("거래표와 시장 상태의 날짜가 다름")
    return d.assign(**{k: at[k].to_numpy() for k in ("state", SPY200, SPYHIGH, "looked_back")})


def sample(d: pd.DataFrame, h: int, flag: str = "signal") -> pd.DataFrame:
    """Evaluated rows of one horizon as in C-13 (valid, sold, with a pool), one name per column. A signal is compared with its pool without itself (e_)."""
    e = {"signal": "e_", "grid": "g_"}[flag]
    x = d[d[flag] & d["valid"] & d[f"net{h}"].notna() & d[f"{e}net{h}"].notna()]
    x = x.rename(columns={f"{e}{k}{h}": f"e_{k}" for k in ws.OUT} | {f"{k}{h}": k for k in ws.OUT})
    x = x[["t", "date", "year", "month", "col", "cell", "fifth", "market", "state", SPY200, SPYHIGH, "looked_back", *ws.OUT, *(f"e_{k}" for k in ws.OUT)]].reset_index(drop=True)
    return x.assign(rel=x["net"] - x["e_net"], **{f"x_{k}": x[k] - x[f"e_{k}"] for k in KINDS})


def reproduce(d: pd.DataFrame, stored: pd.DataFrame) -> pd.DataFrame:
    """Every line of the C-13 table for the three states used here, calculated again. ok = the same up to the printed digits."""
    rows, back = [], {v: k for k, v in WORDS.items()}
    for name, flag in ws.SAMPLES.items():
        for h in HORIZONS:
            x = sample(d, h, flag)
            wins = x["win"].sum()
            for what, col, values in ((BREADTH, "state", back), *((k, k, dict(zip(v, v))) for k, v in SIDES.items())):
                for v, word in values.items():
                    z = x[x[col] == v]
                    now = {"n": len(z), "days": z["t"].nunique(), "years": z["year"].nunique(), "largest_year": z["year"].value_counts(normalize=True).max(), "share_of_winners": z["win"].sum() / wins, "share_of_rows": len(z) / len(x),
                           **{k: z[k].mean() for k in ws.OUT}, **{f"pool_{k}": z[f"e_{k}"].mean() for k in ws.OUT}}
                    s = stored[(stored["sample"] == name) & (stored["horizon"] == h) & (stored["state"] == what) & (stored["value"] == word)]
                    old = s.iloc[0] if len(s) == 1 else {}
                    for k, y in now.items():
                        rows.append({"sample": name, "horizon": h, "state": what, "value": word, "what": k, "stored": old.get(k, np.nan), "now": y, "ok": bool(len(s) == 1 and np.isclose(y, old[k], rtol=1e-5, atol=1e-9, equal_nan=True))})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- numbers of a group of trades

def tell(g: pd.DataFrame) -> dict:
    """Counts with their own denominators, then the means. net = after cost; e_ = the pool of the day; rel = net - e_net."""
    out = {"n": len(g), "days": g["t"].nunique(), "years": g["year"].nunique(), "names": g["col"].nunique()}
    out |= {k: g[k].mean() for k in ("net", "e_net", "rel")} | {"median_net": g["net"].median(), "median_rel": g["rel"].median()}
    for k in KINDS:
        out |= {f"n_{k}": int(g[k].sum()), k: g[k].mean(), f"e_{k}": g[f"e_{k}"].mean()}
    return out


def pick(g: pd.DataFrame, group: str) -> pd.DataFrame:
    return g[g["state"].isin(GROUPS[group])]


def interval(g: pd.DataFrame, cols: list, h: int, boot: ws.Boot, months: np.ndarray, less: pd.DataFrame | None = None) -> dict:
    """2.5–97.5% of the mean of each column (minus that of `less`) over resampled calendar months; both groups share the draw."""
    if not len(g) or (less is not None and not len(less)):
        return {}
    many = boot.get(len(months), min(ws.BLOCK[h], len(months)))
    def mean(x):
        at = np.searchsorted(months, x["month"].to_numpy())
        s = many @ np.stack([np.bincount(at, v, len(months)) for v in (np.ones(len(x)), *(x[c].to_numpy(float) for c in cols))], axis=1)
        with np.errstate(all="ignore"):
            return s[:, 1:] / s[:, :1]
    v = mean(g) - (0 if less is None else mean(less))
    return {k: x for c, y in zip(cols, v.T) for k, x in zip((f"{c}_lo", f"{c}_hi"), ws.ends(y))}


def table_summary(x: dict, days: pd.DataFrame, boot: ws.Boot) -> pd.DataFrame:
    rows, cols = [], ["net", "e_net", "rel"]
    for h, g in x.items():
        for name in LOOKS:
            z = ws.look(g, name)
            months, open_ = np.sort(z["month"].unique()), ws.look(days, name)
            for k in GROUPS:
                a = pick(z, k)
                rows.append({"horizon": h, "look": name, "state": k, "state_days": len(pick(open_, k)), **tell(a), "spy": a["spy"].mean(), **interval(a, cols, h, boot, months)})
    return pd.DataFrame(rows)


def table_contrast(x: dict, boot: ws.Boot) -> pd.DataFrame:
    """Rare minus the rest; own = how much of the relative gap is the signals' own return, pool = how much is the pool paying less."""
    rows, cols = [], ["net", "e_net", "rel", "x_win", "x_fail", "win", "fail"]
    for h, g in x.items():
        for name in LOOKS:
            z = ws.look(g, name)
            a, b = pick(z, RARE), pick(z, REST)
            rows.append({"horizon": h, "look": name, "n_rare": len(a), "n_rest": len(b), **{c: a[c].mean() - b[c].mean() for c in cols}, **interval(a, cols, h, boot, np.sort(z["month"].unique()), b)})
    return pd.DataFrame(rows).rename(columns=lambda c: c.replace("x_win", "win_over_pool").replace("x_fail", "fail_over_pool"))


# --------------------------------------------------------------------------- 1. when

def parts(g: pd.DataFrame, by: str, N: int) -> pd.DataFrame:
    """One line per value of `by`: counts, means, and its part of the mean of the whole state (sum of the cell / all trades of the state)."""
    z = g.groupby(by).agg(n=("net", "size"), days=("t", "nunique"), names=("col", "nunique"), net=("net", "mean"), rel=("rel", "mean"), n_win=("win", "sum"), n_fail=("fail", "sum"), sum_net=("net", "sum"), sum_rel=("rel", "sum")).reset_index()
    z["part_net"], z["part_rel"] = z.pop("sum_net") / N, z.pop("sum_rel") / N
    return z


COUNTS = ("horizon", "n", "days", "years", "names", "state_days", "sessions", "n_other_states")
FEW = f"{SMALL}건 미만인 칸의 합"


def hide(t: pd.DataFrame, key: list, label: str) -> pd.DataFrame:
    """Public form: a cell of fewer than SMALL trades keeps its counts only; one more line per `key` holds those cells together
    (parts and numbers of trades are summed, means weighted by the trades), and is itself only counted when it is as small."""
    cols, out = [c for c in t.select_dtypes("number") if c not in COUNTS and c not in key and c != label], []
    summed = [c for c in cols if c.startswith(("part_", "n_"))]
    mean = [c for c in cols if c in ("net", "e_net", "rel", *KINDS, *(f"e_{k}" for k in KINDS))]
    for k, g in t.groupby(key, sort=False):
        small, n = g["n"] < SMALL, int(g.loc[g["n"] < SMALL, "n"].sum())
        out.append(g.astype({label: object}).assign(**{c: g[c].astype(float).where(~small) for c in cols}, only_counted=small))
        if small.any():
            one = dict(zip(key, k)) | {label: FEW, "n": n, "only_counted": n < SMALL}
            if n >= SMALL:
                one |= g.loc[small, summed].sum().to_dict() | {c: np.average(g.loc[small, c], weights=g.loc[small, "n"]) for c in mean}
            out.append(pd.DataFrame([one]))
    return pd.concat(out, ignore_index=True)


def table_periods(x: dict, days: pd.DataFrame, by: str) -> pd.DataFrame:
    out = []
    for h, g in x.items():
        for k in GROUPS:
            a = pick(g, k)
            z = parts(a, by, len(a))
            z["state_days"] = z[by].map(pick(days, k).groupby(by).size())
            out.append(z.assign(horizon=h, state=k))
    return pd.concat(out, ignore_index=True)


def table_spread(months: pd.DataFrame, years: pd.DataFrame, x: dict) -> pd.DataFrame:
    """How the result is spread over months and years: how many are positive and what the largest ones hold."""
    rows = []
    for unit, t, every, top in (("월", months, 348, 10), ("연도", years, 29, 3)):
        for (h, k), z in t.groupby(["horizon", "state"], sort=False):
            g = pick(x[h], k)
            by = {"월": "month", "연도": "year"}[unit]
            row = {"horizon": h, "state": k, "unit": unit, "of": every, "with_a_signal": len(z), "top": top}
            for v in ("net", "rel"):
                best = z.nlargest(top, f"part_{v}")
                left = g[~g[by].isin(best[by])]
                row |= {f"{v}_positive": int((z[f"part_{v}"] > 0).sum()), f"{v}_mean": g[v].mean(), f"{v}_part_of_top": best[f"part_{v}"].sum(), f"{v}_trades_in_top": int(best["n"].sum()), f"{v}_mean_without_top": left[v].mean(), f"{v}_trades_left": len(left)}
            rows.append(row)
    return pd.DataFrame(rows)


def episodes(g: pd.DataFrame) -> pd.DataFrame:
    """Runs of evaluated signals on rare days: a new one starts when the next signal day is more than GAP sessions later."""
    t = np.sort(pick(g, RARE)["t"].unique())
    k = np.r_[0, np.cumsum(np.diff(t) > GAP)]
    return pd.DataFrame({"t": t, "k": k}).groupby("k")["t"].agg(first="min", last="max").reset_index(drop=True)


def gap_of(g: pd.DataFrame, v: str) -> float:
    return pick(g, RARE)[v].mean() - pick(g, REST)[v].mean()


def table_episodes(x: dict, days: pd.DataFrame) -> pd.DataFrame:
    """One line per episode; without_ = rare minus the rest when the trades of every state in that period are left out."""
    rows = []
    for h, g in x.items():
        N = len(pick(g, RARE))
        for i, e in episodes(g).iterrows():
            inside = g["t"].between(e["first"], e["last"])
            a = g[inside & (g["state"] == RARE)]
            rows.append({"horizon": h, "state": RARE, "episode": i + 1, "from": days["date"].iloc[e["first"]], "to": days["date"].iloc[e["last"]], "sessions": e["last"] - e["first"] + 1, "n": len(a), "days": a["t"].nunique(), "names": a["col"].nunique(),
                         "n_other_states": int(inside.sum()) - len(a), "net": a["net"].mean(), "rel": a["rel"].mean(), "n_win": a["win"].sum(), "n_fail": a["fail"].sum(), "part_net": a["net"].sum() / N, "part_rel": a["rel"].sum() / N,
                         "without_net": gap_of(g[~inside], "net"), "without_rel": gap_of(g[~inside], "rel"), "rare_net_without": pick(g[~inside], RARE)["net"].mean(), "rare_rel_without": pick(g[~inside], RARE)["rel"].mean()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 3. in what shape

def pairs(d: pd.DataFrame, g: pd.DataFrame, h: int) -> pd.DataFrame:
    """Every single name of the pool of every signal, never the signal itself. w = 1 / names in the pool: each signal weighs the same,
    a name that stands in the pools of two signals counts for each. Its weighted mean is the mean of e_net."""
    pool = d.loc[d["valid"] & d[f"net{h}"].notna() & d["cell"].isin(g["cell"]), ["cell", "col", f"net{h}"]].rename(columns={f"net{h}": "net", "col": "other"})
    m = g[["cell", "col", "state", "e_net"]].assign(i=np.arange(len(g))).merge(pool, on="cell")
    m = m[m["other"] != m["col"]]
    m["w"] = 1 / m.groupby("i")["i"].transform("size")
    mean = (m["net"] * m["w"]).groupby(m["i"]).sum()
    if len(mean) != len(g) or not np.allclose(mean, g["e_net"], rtol=1e-9, atol=1e-12):
        raise AssertionError("비교 종목 하나하나의 평균이 저장된 비교 집단의 평균과 다름")
    return m[["i", "state", "net", "w"]]


def quantile(v: np.ndarray, w: np.ndarray | None, q) -> np.ndarray:
    """Plain: numpy's. Weighted: the smallest value at which the summed weight reaches q."""
    if w is None:
        return np.quantile(v, q)
    o = np.argsort(v, kind="stable")
    c = np.cumsum(w[o])
    return v[o][np.minimum(np.searchsorted(c, np.asarray(q) * c[-1] * (1 - 1e-12)), len(v) - 1)]


def best(v: np.ndarray, w: np.ndarray | None, share: float) -> np.ndarray:
    """The `share` of the trades with the highest net return: share x n rounded half up (421 -> 4); weighted: until that weight is full."""
    o = np.argsort(-v, kind="stable")
    out = np.zeros(len(v), bool)
    if w is None:
        out[o[:int(np.floor(len(v) * share + .5))]] = True
    else:
        c = np.cumsum(w[o])
        out[o[c - w[o] / 2 < share * c[-1]]] = True
    return out


def table_shape(x: dict, m: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(quantiles, what the highest returns hold) for signals and for the single names of their pools."""
    q, top = [], []
    for h in x:
        for who, source in (("강세 신호", x[h]), ("비교 종목 하나하나", m[h])):
            for k in GROUPS:
                g = pick(source, k)
                v, w = g["net"].to_numpy(), None if who == "강세 신호" else g["w"].to_numpy()
                one = np.ones(len(v)) if w is None else w
                head = {"horizon": h, "who": who, "state": k, "n": len(v)}
                plus = (v * one)[v > 0].sum()
                q.append(head | {"mean": np.average(v, weights=one), **{f"q{100 * a:02.0f}": y for a, y in zip(QUANTILES, quantile(v, w, QUANTILES))}, "positive": np.average(v > 0, weights=one), "mean_of_gains": np.average(v[v > 0], weights=one[v > 0]), "mean_of_losses": np.average(v[v <= 0], weights=one[v <= 0])})
                for share in TOPS:
                    s = best(v, w, share)
                    row = head | {"top": share, "n_top": int(s.sum()), "smallest_in_top": v[s].min(), "part_net": (v * one)[s].sum() / one.sum(), "of_gains": (v * one)[s].sum() / plus, "mean": np.average(v, weights=one), "mean_without": np.average(v[~s], weights=one[~s])}
                    if w is None:
                        row |= {"rel": g["rel"].mean(), "rel_without": g["rel"][~s].mean(), "years_of_top": g["year"][s].nunique(), "names_of_top": g["col"][s].nunique()}
                        if s.sum() < SMALL:
                            row |= dict.fromkeys(("smallest_in_top", "part_net", "of_gains"), np.nan)
                    top.append(row)
    return pd.DataFrame(q), pd.DataFrame(top)


def bin_of(v: np.ndarray, h: int) -> np.ndarray:
    """0 .. 6. A line at or below 0 belongs to the bin under it, a line above 0 to the bin over it: failures and winners are whole bins."""
    return sum(((v > e) if e <= 0 else (v >= e)).astype(int) for e in EDGES[h])


def bin_names(h: int) -> list:
    e = [f"{100 * a:+.0f}%".replace("-", "−").replace("+0%", "0%") for a in EDGES[h]]
    return [f"{e[0]} 이하", *(f"{a} – {b}" for a, b in zip(e[:-1], e[1:])), f"{e[-1]} 이상"]


def table_bins(x: dict, m: dict) -> pd.DataFrame:
    """Per return bin: share of the trades and its part of the mean, for signals and for the single names of their pools."""
    rows = []
    for h in x:
        for who, source in (("강세 신호", x[h]), ("비교 종목 하나하나", m[h])):
            for k in GROUPS:
                g = pick(source, k)
                v, w, b = g["net"].to_numpy(), np.ones(len(g)) if who == "강세 신호" else g["w"].to_numpy(), bin_of(g["net"].to_numpy(), h)
                for i, name in enumerate(bin_names(h)):
                    s = b == i
                    rows.append({"horizon": h, "who": who, "state": k, "bin": name, "n": int(s.sum()), "share": w[s].sum() / w.sum(), "part_net": (v * w)[s].sum() / w.sum()})
    return pd.DataFrame(rows)


def table_hist(x: dict, m: dict) -> pd.DataFrame:
    rows = []
    for h in x:
        edges = ws.BINS[h]
        for who, source in (("강세 신호", x[h]), ("비교 종목 하나하나", m[h])):
            for k in GROUPS:
                g = pick(source, k)
                w = np.ones(len(g)) if who == "강세 신호" else g["w"].to_numpy()
                s = np.histogram(g["net"], edges, weights=w)[0] / w.sum()
                rows += [{"horizon": h, "who": who, "state": k, "from": a, "to": b, "share": y} for a, b, y in zip(edges[:-1], edges[1:], s)]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- 4. which names, 5. SPY, 6. how often

def table_names(x: dict) -> pd.DataFrame:
    rows = []
    for h, g in x.items():
        for k in GROUPS:
            a = pick(g, k)
            c = a["col"].value_counts()
            w = a[a["win"] == 1]
            rows.append({"horizon": h, "state": k, "n": len(a), "names": len(c), "signals_of_the_most_frequent": int(c.iloc[0]), "share_of_the_ten_most_frequent": c.iloc[:10].sum() / len(a), "names_with_one_signal": int((c == 1).sum()), "winners": len(w), "names_of_winners": w["col"].nunique()})
    return pd.DataFrame(rows)


def table_kinds(x: dict) -> pd.DataFrame:
    """By volatility fifth and by the 60-session correlation with the market (halves inside each state)."""
    rows = []
    for h, g in x.items():
        for k in GROUPS:
            a = pick(g, k)
            cut = a["market"].median()
            for what, value, s in (*(("변동성 5분위", f"{i}", a["fifth"] == i) for i in range(1, 6)), ("시장과의 60일 상관", "낮은 절반", a["market"] <= cut), ("시장과의 60일 상관", "높은 절반", a["market"] > cut)):
                z = a[s]
                rows.append({"horizon": h, "state": k, "what": what, "value": value, "cut": cut if what.startswith("시장") else np.nan, **tell(z), "part_net": z["net"].sum() / len(a), "part_rel": z["rel"].sum() / len(a)})
    return pd.DataFrame(rows)


def table_spy(x: dict, days: pd.DataFrame, boot: ws.Boot) -> pd.DataFrame:
    """Share of strong names x state of SPY. spy = holding SPY from the close of t+1 to the close of t+h+1, without cost."""
    rows = []
    for h, g in x.items():
        months = np.sort(g["month"].unique())
        for what, sides in SIDES.items():
            for side in sides:
                for k in GROUPS:
                    a = pick(g[g[what] == side], k)
                    few = len(a) < READ
                    rows.append({"horizon": h, "spy_state": what, "side": side, "state": k, "state_days": len(pick(days[days[what] == side], k)), **tell(a), "spy": a["spy"].mean(), "read": not few, **({} if few else interval(a, ["net", "rel"], h, boot, months))})
    return pd.DataFrame(rows)


def table_often(x: dict, days: pd.DataFrame) -> pd.DataFrame:
    g, rows = x[HORIZONS[0]], []
    for k in GROUPS:
        a, open_ = pick(g, k), pick(days, k)
        t, per = np.sort(a["t"].unique()), a.groupby("t").size()
        gaps = np.diff(t)
        i = int(gaps.argmax())
        rows.append({"state": k, "all_days": len(days), "state_days": len(open_), "signal_days": len(t), "signals": len(a), "per_100_state_days": 100 * len(a) / len(open_), "per_year": len(a) / 29, "years_with_a_signal": a["year"].nunique(), "years_without": ", ".join(str(y) for y in range(1994, 2023) if y not in set(a["year"])),
                     "months_with_a_signal": a["month"].nunique(), "longest_gap_sessions": int(gaps[i]), "gap_from": days["date"].iloc[t[i] - days["t"].iloc[0]].date(), "gap_to": days["date"].iloc[t[i + 1] - days["t"].iloc[0]].date(), "median_gap_sessions": float(np.median(gaps)),
                     "days_with_1": int((per == 1).sum()), "days_with_2_4": int(per.between(2, 4).sum()), "days_with_5": int((per >= 5).sum()), "signals_with_less_than_5_years_of_history": int((a["looked_back"] < 1260).sum())})
    return pd.DataFrame(rows)


def table_missed(d: pd.DataFrame) -> pd.DataFrame:
    """Where the big winners were: of the strong signals, and of every eligible name on each 20th session."""
    rows = []
    for name, flag in ws.SAMPLES.items():
        for h in HORIZONS:
            g = sample(d, h, flag)
            for k in GROUPS:
                a = pick(g, k)
                rows.append({"sample": name, "horizon": h, "state": k, "n": len(a), "share_of_rows": len(a) / len(g), "winners": int(a["win"].sum()), "of_winners": int(g["win"].sum()), "share_of_winners": a["win"].sum() / g["win"].sum(), "missed_when_only_these_days": 1 - a["win"].sum() / g["win"].sum(), "share_of_net_sum": a["net"].sum() / g["net"].sum()})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- for reference: no line to pass

def shifted(x: dict, days: pd.DataFrame, n: int = SHIFTS) -> pd.DataFrame:
    """Rare minus the rest when the calendar of states is moved around the circle by at least APART sessions."""
    state, L, t0 = days["state"].to_numpy(), len(days), int(days["t"].iloc[0])
    moves = np.sort(np.random.default_rng(SEED).choice(np.arange(APART, L - APART + 1), n, replace=False))
    rows = []
    for h, g in x.items():
        at, rel, net = g["t"].to_numpy() - t0, g["rel"].to_numpy(), g["net"].to_numpy()
        for i, k in enumerate(moves):
            there = state[(at + k) % L]
            rare, rest = there == RARE, np.isin(there.astype(str), GROUPS[REST])
            rows.append({"horizon": h, "shift": int(k), "n_rare": int(rare.sum()), "rel": rel[rare].mean() - rel[rest].mean(), "net": net[rare].mean() - net[rest].mean()})
    return pd.DataFrame(rows)


def table_reference(x: dict, contrast: pd.DataFrame, ep: pd.DataFrame, shift: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for h, g in x.items():
        c = contrast[(contrast["horizon"] == h) & (contrast["look"] == "전체")].iloc[0]
        cut = np.zeros(len(g), bool)
        for k in (RARE, MIDDLE, COMMON):
            i = np.flatnonzero(g["state"] == k)
            cut[i[best(g["net"].to_numpy()[i], None, TOPS[0])]] = True
        e, s = ep[ep["horizon"] == h], shift[shift["horizon"] == h]
        for v in ("rel", "net"):
            rows.append({"horizon": h, "value": {"rel": "상대수익", "net": "절대수익"}[v], "rare_minus_rest": gap_of(g, v), "block_lo": c[f"{v}_lo"], "block_hi": c[f"{v}_hi"], "without_top_1pct": gap_of(g[~cut], v), "removed": int(cut.sum()), "episodes": len(e), "without_one_episode_min": e[f"without_{v}"].min(), "without_one_episode_max": e[f"without_{v}"].max(),
                         "shift_q05": s[v].quantile(.05), "shift_median": s[v].median(), "shift_q95": s[v].quantile(.95), "shifts_below": float((s[v] < gap_of(g, v)).mean()), "shifts": len(s)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- run

def signal_days(days: pd.DataFrame) -> pd.DataFrame:
    """The sessions on which C-13 looked for signals: from 1994 to the last day whose sale 251 sessions later lies in the data."""
    last = min(int(np.searchsorted(days["date"], pd.Timestamp(ws.LAST_SIGNAL), side="right")) - 1, len(days) - 2 - max(HORIZONS))
    w = days[(days["date"] >= pd.Timestamp(bm.START)) & (days["t"] <= last)]
    y, m = pd.DatetimeIndex(w["date"]).year, pd.DatetimeIndex(w["date"]).month
    return w.assign(year=y, month=(y - 1994) * 12 + m - 1)


def analyse(d: pd.DataFrame, days: pd.DataFrame) -> tuple[dict, dict]:
    """(public tables, private tables). d = stored rows with their state, days = every session of the data."""
    x, boot = {}, ws.Boot()
    spy = days["spy"].to_numpy()
    for h in HORIZONS:
        g = sample(d, h)
        at = g["t"].to_numpy()
        x[h] = g.assign(spy=spy[at + h + 1] / spy[at + 1] - 1)
    if not all((x[h][["t", "col"]].to_numpy() == x[HORIZONS[0]][["t", "col"]].to_numpy()).all() for h in HORIZONS):
        raise AssertionError("60일과 250일의 평가 표본이 다름")
    window = signal_days(days)
    if not d["t"].between(window["t"].iloc[0], window["t"].iloc[-1]).all():
        raise AssertionError("연구 구간 밖의 행이 있음")
    m = {h: pairs(d, x[h], h) for h in HORIZONS}
    years, months, ep, contrast, shift = table_periods(x, window, "year"), table_periods(x, window, "month"), table_episodes(x, days), table_contrast(x, boot), shifted(x, window)
    q, top = table_shape(x, m)
    label = lambda t: t.assign(month=[f"{1994 + v // 12}-{v % 12 + 1:02d}" for v in t["month"]])
    kinds = table_kinds(x)
    kinds["cell"] = kinds.pop("what") + " " + kinds.pop("value")
    spy_t = table_spy(x, window, boot)
    few = spy_t["n"] < SMALL
    counts = {"horizon", "spy_state", "side", "state", "state_days", "n", "days", "years", "names", "read"}
    spy_t.loc[few, [c for c in spy_t if c not in counts]] = np.nan
    bins = table_bins(x, m)
    bins.loc[bins["n"] < SMALL, "part_net"] = np.nan
    public = {"summary": table_summary(x, window, boot), "contrast": contrast, "years": hide(years, ["horizon", "state"], "year"), "months": hide(label(months), ["horizon", "state"], "month"), "spread": table_spread(months, years, x), "episodes": hide(ep, ["horizon", "state"], "episode"), "quantiles": q, "top": top, "bins": bins, "hist": table_hist(x, m),
              "names": table_names(x), "kinds": hide(kinds, ["horizon", "state"], "cell"), "spy": spy_t, "often": table_often(x, window), "missed": table_missed(d), "shifts": shift, "reference": table_reference(x, contrast, ep, shift),
              "days": window[["date", "names", "strong", "share", "rank", "state", SPY200, SPYHIGH, "looked_back"]]}
    k = np.full(len(x[HORIZONS[0]]), 0)
    for i, e in episodes(x[HORIZONS[0]]).iterrows():
        k[x[HORIZONS[0]]["t"].between(e["first"], e["last"])] = i + 1
    private = {"years": years, "months": label(months), "episodes": ep, **{f"trades_{h}": x[h].assign(episode=k) for h in HORIZONS}}
    return public, private


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(1 << 22):
            h.update(part)
    return h.hexdigest()


def run(panel: Path, stored: Path, eligible: Path, fix: Path, trades: Path, expected: Path, out: Path, code: str, log=print) -> None:
    t0, public, private = time.time(), out / "public", out / "private"
    say = lambda what: log(f"[{time.time() - t0:5.0f}초, {a8.peak_mb() or 0:,.0f} MB] {what}")
    if (private / "days.parquet").exists() or (public / "DONE").exists():
        raise SystemExit("C-14의 시장 상태가 이미 계산돼 있음: 다시 계산하지 않음 (표만 다시 만들려면 tables)")
    d = pd.read_parquet(trades)
    say(f"저장된 거래표 {len(d):,}행")
    if len(d) != EXPECTED["rows"]:
        raise SystemExit("거래표의 행 수가 다름")
    g = cc.Group(panel, stored, fix, True, pd.read_parquet(eligible))
    p, b = g.p, cc.Board(g.p)
    s0 = int(np.searchsorted(p.dates, pd.Timestamp(bm.START)))
    got = {"rows": len(d), "sessions": len(p.dates), "eligible_cells_1994_on": int(p.eligible[s0:].sum())}
    if p.dates[-1] > pd.Timestamp("2023-12-31") or not cc.sessions_of(p.dates).all():
        raise SystemExit("휴장일 줄이나 2024년 자료가 남아 있음")
    days = daily(p, b)
    private.mkdir(parents=True, exist_ok=True), public.mkdir(parents=True, exist_ok=True)
    got |= {"signal_days_open": len(signal_days(days)), "signals": len(sample(join(d, days), 250))}
    days.to_parquet(private / "days.parquet")
    say(f"날짜별 시장 상태 {len(days):,}일 저장. 개수 {got}")
    meta = {"task": "C-14", "code": code, "group": 0, "trades_calculated": False, "accounts_run": False, "counts": got, "calendar": g.moved,
            "inputs": {f.name: sha(f) for f in (trades, eligible, fix, stored)}, "panel_close": sha(panel / "close.parquet")}
    (private / "meta_states.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    del g, p, b
    tables(trades, expected, out, say, t0)


def tables(trades: Path, expected: Path, out: Path, say=print, t0: float | None = None) -> None:
    """Everything after the states: the comparison with C-13, then the tables. Reads the stored states, no price."""
    public, private, t0 = out / "public", out / "private", t0 or time.time()
    meta = json.loads((private / "meta_states.json").read_text(encoding="utf-8"))
    days, d = pd.read_parquet(private / "days.parquet"), pd.read_parquet(trades)
    if sha(trades) != meta["inputs"][trades.name]:
        raise SystemExit("거래표가 상태를 계산할 때와 다름")
    d = join(d, days)
    check = reproduce(d, pd.read_csv(expected / "states.csv"))
    check.to_csv(public / "check.csv", index=False, float_format="%.10g")
    wrong = {k: (v, meta["counts"].get(k)) for k, v in EXPECTED.items() if meta["counts"].get(k) != v}
    say(f"C-13과 대조: {int(check['ok'].sum())} / {len(check)}개 값이 같음, 다른 개수 {wrong}")
    if wrong or not check["ok"].all():
        raise SystemExit("C-13이 재현되지 않음: 집계하지 않고 멈춤\n" + check[~check["ok"]].head(40).to_string())
    pub, priv = analyse(d, days)
    for k, t in pub.items():
        t.to_csv(public / f"{k}.csv", index=False, float_format="%.6g")
    for k, t in priv.items():
        t.to_parquet(private / f"{k}.parquet")
    meta |= {"compared_with_c13": len(check), "equal": int(check["ok"].sum()), "resamples": ws.BOOT, "block_months": ws.BLOCK, "shifts": SHIFTS, "seed": SEED, "episode_gap_sessions": GAP, "only_counted_below": SMALL, "read_from": READ,
             "peak_memory_mb": a8.peak_mb(), "seconds": round(time.time() - t0, 1), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (public / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (public / "DONE").write_text(meta["finished"] + "\n", encoding="utf-8")
    say(f"끝: {public}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="강세 종목이 드문 시장의 수익 (C-14)")
    ap.add_argument("what", choices=("run", "tables"))
    for k in ("panel", "stored", "eligible", "fix"):
        ap.add_argument(f"--{k}", type=Path)
    for k in ("trades", "expected", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--code", default="")
    a = ap.parse_args(argv)
    if a.what == "tables":
        return tables(a.trades, a.expected, a.out)
    run(a.panel, a.stored, a.eligible, a.fix, a.trades, a.expected, a.out, a.code)


if __name__ == "__main__":
    main()
