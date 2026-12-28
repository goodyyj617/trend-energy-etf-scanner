"""C-13: 사는 날 저녁의 가격만으로 나중의 큰 승자와 실패를 가를 수 있는가 (group 0, 1994–2022년, 거래 단위, 탐색).

    python -m lab.winner_study check --panel DIR --stored FILE --fix FILE --c12 FILE --out DIR --code HASH     # list of names, counts, features
    python -m lab.winner_study run   --panel DIR --stored FILE --fix FILE --c12 FILE --out DIR --code HASH     # once, after check

Known at the close of day t, bought at the open of t+1, sold h = 60 or 250 sessions after t the way lab/capital_study.py sells
(first normal open, delisting bar, 70% of the last close after 60 silent sessions), net of cost. Prices are repaired by
lab/clean_calendar.py (G140). Definitions fixed before the run: docs/research/lab/2026-12-28_select_01_definition.md.

Two groups are kept apart (G141). The pool = every eligible name of the same day and volatility fifth: it gives the rank of a feature
and the outcome one could have had without choosing. The whole sample = the pool itself on every 20th session; the signal sample =
first crossings of +50% in 60 sessions, compared with each other after the outcome of their own pool is taken off.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import asym_study as a8
from . import bigmove_study as bm
from . import capital_study as cs
from . import clean_calendar as cc
from . import edge_confirm as ec
from . import sell_study as ss

LAST_SIGNAL = "2022-12-31"
HORIZONS = (250, 60)
WIN, FAIL = {250: 1.0, 60: .5}, {250: -.30, 60: -.20}
DEEP = {h: 1 / (1 + x) - 1 for h, x in WIN.items()}               # the mirror image of the winner line in logs: -50% and -33.3%
STEP, LEAST, MANY = 20, 12, 200                                   # grid of the whole sample, names per cell, pairs needed for a direct comparison
BACK, CLOSES = 252, 227
BLOCK, BOOT, SEED = {250: 24, 60: 12}, 2000, 20261228             # months, resamples
FEATURES = {"high": "52주 고가까지 거리", "low": "52주 저가 대비 상승", "before": "앞선 190일 수익률", "calm": "앞선 190일 변동성 ÷ 최근 60일 변동성", "market": "시장과의 상관 (60일)",
            "r63": "63일 수익률", "er63": "ER63 (경로 효율)", "te63": "TE63 (수익률 × ER)", "jump": "가장 큰 하루의 몫 (63일)"}
RISING = ("er63", "te63")                                         # ranked among names that rose over the 63 sessions
LOOKS = {"전체": (1994, 2022, ()), "1994–2008": (1994, 2008, ()), "2009–2022": (2009, 2022, ()), "1998·1999·2020 제외": (1994, 2022, (1998, 1999, 2020))}
HALVES = ("1994–2008", "2009–2022")
SAMPLES = {"전체 적격": "grid", "강세 신호": "signal"}
OUT = ("win", "fail", "deep", "net")
UNFILLED, UNFINISHED = 9, -1                                      # next to cs.SALE, cs.EVENT, cs.SILENT
CALIPER = {"r63": .05, "sigma": .10}                              # |difference of log(1 + r63)|, |difference of ln σ|


# --------------------------------------------------------------------------- the market, and what a trade pays

class World:
    """Repaired prices of a group and what is needed to sell. event = session of the corrected delisting bar, cs.NEVER = none."""

    def __init__(self, p: bm.Prices, event: np.ndarray):
        self.p, self.event, self.b = p, event, cc.Board(p)
        self.T, N = len(p.dates), len(p.symbols)
        self.has = np.isfinite(p.close)
        self.opened, self.silent = np.full((self.T + 1, N), cs.NEVER, "int32"), np.full((self.T + 1, N), cs.NEVER, "int32")
        since = np.zeros((self.T, N), "int32")
        for s in range(self.T):
            since[s] = np.where(self.has[s], 0, (since[s - 1] if s else 0) + 1)
        for s in range(self.T - 1, -1, -1):
            self.opened[s] = np.where(self.b.normal[s], s, self.opened[s + 1])
            self.silent[s] = np.where(since[s] == cs.BASE.quiet, s, self.silent[s + 1])
        self.cap = None if p.cap_rank is None else pd.DataFrame(p.cap_rank).ffill().to_numpy("float32")
        self.s0 = int(np.searchsorted(p.dates, pd.Timestamp(bm.START)))
        self.last = int(np.searchsorted(p.dates, pd.Timestamp(LAST_SIGNAL), side="right")) - 1
        if self.last + max(HORIZONS) + 1 > self.T - 1:
            raise AssertionError("마지막 신호의 250일 결과가 자료 안에 없음")
        self.market = market_return(p, self.has, self.b.c)

    def cost(self, t: np.ndarray, col: np.ndarray) -> np.ndarray:
        cap = np.full(len(t), np.nan) if self.cap is None else self.cap[t, col]
        return ec.one_way(pd.DataFrame({"cap": cap, "y": self.b.year[t]}))


def paid(w: World, t: np.ndarray, col: np.ndarray, h: int) -> tuple[np.ndarray, np.ndarray]:
    """(net return, how it ended) of buying at the open of t+1 and planning to sell h sessions after t: cs.Exits and cs.trade_net
    for one planned day. how: cs.SALE, cs.EVENT, cs.SILENT, UNFILLED = no normal open on t+1, UNFINISHED = still held when the data end."""
    day = t + h
    sale, gone, still = w.opened[day + 1, col], w.event[col], w.silent[t + 1, col]
    at = np.minimum(np.minimum(sale, gone), still)
    how = np.where(at == gone, cs.EVENT, np.where(at == sale, cs.SALE, cs.SILENT))
    a = np.minimum(at, w.T - 1)
    close, open_ = w.b.c[a, col].astype(float), w.p.open[a, col].astype(float)
    got = np.select([how == cs.SALE, how == cs.EVENT], [open_ * (1 - w.cost(day, col)), close], close * cs.BASE.stale)
    with np.errstate(all="ignore"):
        net = got / (w.p.open[t + 1, col].astype(float) * (1 + w.cost(t, col))) - 1
    filled = w.b.normal[t + 1, col]
    how = np.where(~filled, UNFILLED, np.where(at >= cs.NEVER, UNFINISHED, how))
    return np.where((how == UNFILLED) | (how == UNFINISHED), np.nan, net), how


# --------------------------------------------------------------------------- features at the close of t

def market_return(p: bm.Prices, has: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Equal-weighted simple return of day s over the names that were eligible the evening before."""
    out = np.full(len(p.dates), np.nan)
    for s in range(1, len(out)):
        j = np.flatnonzero(p.eligible[s - 1] & has[s] & has[s - 1])
        if len(j):
            out[s] = (c[s, j].astype(float) / c[s - 1, j] - 1).mean()
    return out


def features(w: World, t: np.ndarray, col: np.ndarray, chunk: int = 20000) -> pd.DataFrame:
    """The nine features, nan where one cannot be calculated. A day without a close carries the last one on."""
    parts = []
    for a in range(0, len(t), chunk):
        parts.append(_features(w, t[a:a + chunk], col[a:a + chunk]))
    return pd.concat(parts, ignore_index=True)


def _features(w: World, t: np.ndarray, col: np.ndarray) -> pd.DataFrame:
    day = t[:, None] + np.arange(1 - BACK, 1)
    if day.min() < 0:
        raise ValueError("252거래일 이전 자료가 필요함")
    C, seen = w.b.c[day, col[:, None]].astype(float), w.has[day, col[:, None]]
    now, k = C[:, -1], BACK - 1                                      # column k - n = n sessions before t
    enough = seen.sum(axis=1) >= CLOSES
    with np.errstate(all="ignore"):
        high, low = np.where(seen, C, -np.inf).max(axis=1), np.where(seen, C, np.inf).min(axis=1)
        step = np.log(C[:, 1:] / C[:, :-1])                          # column i = return of day t - 250 + i
        real = np.where(seen[:, 1:] & seen[:, :-1], step, np.nan)
        old = real[:, 1:191]                                         # days t-249 .. t-60
        n = np.isfinite(old).sum(axis=1)
        mean = np.nansum(old, axis=1) / n
        sd = np.sqrt(np.nansum((old - mean[:, None]) ** 2, axis=1) / (n - 1))
        x, m = np.expm1(real[:, -60:]), w.market[t[:, None] + np.arange(-59, 1)]
        both = np.isfinite(x) & np.isfinite(m)
        cnt = both.sum(axis=1)
        x, m = np.where(both, x, 0), np.where(both, m, 0)
        x, m = np.where(both, x - (x.sum(axis=1) / cnt)[:, None], 0), np.where(both, m - (m.sum(axis=1) / cnt)[:, None], 0)
        corr = (x * m).sum(axis=1) / np.sqrt((x ** 2).sum(axis=1) * (m ** 2).sum(axis=1))
        r63 = now / C[:, k - 63] - 1
        way = np.abs(np.diff(C[:, k - 63:], axis=1)).sum(axis=1)
        er = np.maximum(now - C[:, k - 63], 0) / way
        up = np.maximum(step[:, -63:], 0)
        jump = up.max(axis=1) / up.sum(axis=1)
        d = pd.DataFrame({"high": np.where(enough, now / high - 1, np.nan), "low": np.where(enough, now / low - 1, np.nan), "before": C[:, k - 60] / C[:, k - 250] - 1,
                          "calm": np.where(n >= 120, sd / w.b.vol[t, col], np.nan), "market": np.where(cnt >= 40, corr, np.nan), "r63": r63, "er63": er, "te63": r63 * er, "jump": jump})
    return d.where(np.isfinite(d))


# --------------------------------------------------------------------------- the two samples and their pool

def signals(w: World) -> pd.DataFrame:
    return cs.strong(w.b, w.s0, w.last + 1)[0][["t", "col", "sigma", "fifth", "r60"]]


def rows_of(w: World, sig: pd.DataFrame) -> pd.DataFrame:
    """Every eligible name on the grid days, and the pool of every signal: one row per day and name."""
    grid = np.zeros(w.T, bool)
    grid[w.s0:w.last + 1:STEP] = True
    cell = np.zeros((w.T, 6), bool)
    cell[grid, 1:] = True
    cell[sig["t"], sig["fifth"]] = True
    parts = []
    for t in np.flatnonzero(cell.any(axis=1)):
        col = np.flatnonzero(w.b.signal[t] & cell[t, w.b.fifth[t]])
        parts.append(np.c_[np.full(len(col), t), col])
    t, col = np.concatenate(parts).T
    d = pd.DataFrame({"t": t, "col": col, "fifth": w.b.fifth[t, col].astype(int), "sigma": w.b.vol[t, col].astype(float), "grid": grid[t]})
    key = pd.MultiIndex.from_arrays([sig["t"], sig["col"]])
    d["signal"] = pd.MultiIndex.from_arrays([d["t"], d["col"]]).isin(key)
    if d["signal"].sum() != len(sig):
        raise AssertionError("비교 집단에 들어 있지 않은 신호가 있음")
    d["cell"], d["year"] = d["t"] * 10 + d["fifth"], w.b.year[d["t"]].astype(int)
    d["month"] = (d["year"] - 1994) * 12 + np.asarray(w.p.dates.month)[d["t"]] - 1
    return pd.concat([d, features(w, d["t"].to_numpy(), d["col"].to_numpy())], axis=1)


def rank_in(d: pd.DataFrame, value: str, cell: str, ok: pd.Series, least: int = LEAST) -> pd.Series:
    """(average rank - 1/2) / n inside a cell among the rows `ok`; nan in cells with fewer than `least` of them."""
    x = d[value].where(ok)
    g = x.groupby(d[cell])
    n = g.transform("count")
    return ((g.rank(method="average") - .5) / n).where(n >= least)


def thirds(share: pd.Series) -> pd.Series:
    """-1, 0, 1 = lowest, middle, highest third; nan stays."""
    return pd.Series(np.select([share <= 1 / 3, share > 2 / 3], [-1.0, 1.0], 0.0), share.index).where(share.notna())


def place(d: pd.DataFrame) -> pd.DataFrame:
    """Adds valid, the rank of every feature in its pool (p_), and the thirds: g_ whole sample, s_ among signals by that rank,
    v_ among the signals of a calendar year by the value itself (secondary)."""
    d["valid"] = d[list(FEATURES)].notna().all(axis=1)
    everyone = pd.Series(1, d.index)
    for f in FEATURES:
        ok = d["valid"] & ((d["r63"] > 0) if f in RISING else True)
        d[f"p_{f}"] = rank_in(d, f, "cell", ok)
        d[f"g_{f}"] = thirds(d[f"p_{f}"]).where(d["grid"])
        mine = d["signal"] & d[f"p_{f}"].notna()
        z = d.assign(all=everyone)
        d[f"s_{f}"] = thirds(rank_in(z, f"p_{f}", "all", mine))
        d[f"v_{f}"] = thirds(rank_in(z, f, "year", mine, 15))
    d["pool"] = d["valid"].groupby(d["cell"]).transform("sum")
    return d


def outcomes(w: World, d: pd.DataFrame) -> pd.DataFrame:
    """Per horizon: net, how, win, fail, deep, and what the pool of the same day and fifth paid (e_: for a signal without itself)."""
    t, col = d["t"].to_numpy(), d["col"].to_numpy()
    for h in HORIZONS:
        d[f"net{h}"], d[f"how{h}"] = paid(w, t, col, h)
        good = d["valid"] & d[f"net{h}"].notna()
        d[f"win{h}"] = (d[f"net{h}"] >= WIN[h]).astype(float).where(good)
        d[f"fail{h}"], d[f"deep{h}"] = ((d[f"net{h}"] <= x[h]).astype(float).where(good) for x in (FAIL, DEEP))
        for k in OUT:
            x = d[f"{k}{h}"].where(good)
            g = x.groupby(d["cell"])
            total, n = g.transform("sum"), g.transform("count")
            own = d["signal"].astype(float)
            d[f"e_{k}{h}"] = ((total - own * x) / (n - own)).where(n >= LEAST)
            d[f"g_{k}{h}"] = (total / n).where(n >= LEAST)
    return d


# --------------------------------------------------------------------------- differences with intervals

def draws(M: int, block: int, seed: int = SEED, boot: int = BOOT) -> np.ndarray:
    """resamples x months: how often a month is drawn when M months are filled with circular blocks."""
    rng, k = np.random.default_rng(seed), int(np.ceil(M / block))
    i = ((rng.integers(0, M, (boot, k))[:, :, None] + np.arange(block)) % M).reshape(boot, -1)[:, :M]
    out = np.zeros((boot, M))
    np.add.at(out, (np.arange(boot)[:, None], i), 1)
    return out


class Boot:
    """The same resamples for everything that is looked at over the same months."""

    def __init__(self):
        self.kept = {}

    def get(self, M: int, block: int) -> np.ndarray:
        if (M, block) not in self.kept:
            self.kept[M, block] = draws(M, block)
        return self.kept[M, block]


def ends(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    return tuple(np.percentile(x, (2.5, 97.5))) if len(x) >= BOOT / 2 else (np.nan, np.nan)


def look(d: pd.DataFrame, name: str) -> pd.DataFrame:
    a, z, out = LOOKS[name]
    return d[d["year"].between(a, z) & ~d["year"].isin(out)]


def contrast(d: pd.DataFrame, group: str, h: int, boot: Boot, expected: str) -> dict:
    """Highest minus lowest third of `group`: win, fail and deep rate, mean net, each after the pool's own is taken off.
    balance = ln(observed / expected winners) - ln(observed / expected failures), highest minus lowest; tilt = the same with the
    deep losses, which lie as far below 0 in logs as the winner line lies above: a wider spread alone does not raise it."""
    y, e, K = [f"{k}{h}" for k in OUT], [f"{expected}{k}{h}" for k in OUT], len(OUT)
    x = d[d[group].isin((-1, 1)) & d[y[-1]].notna() & d[e[-1]].notna()]
    months = np.sort(d["month"].unique())
    at, up = np.searchsorted(months, x["month"].to_numpy()), x[group].to_numpy() > 0
    out = {"n_high": int(up.sum()), "n_low": int((~up).sum())}
    if not out["n_high"] or not out["n_low"]:
        return out
    col = np.c_[np.ones(len(x)), x[y].to_numpy(float), x[e].to_numpy(float)]
    S = np.stack([np.stack([np.bincount(at[m], col[m, k], len(months)) for k in range(1 + 2 * K)], axis=1) for m in (up, ~up)], axis=2)   # months x (1 + 2K) x (high, low)
    def stats(s):
        with np.errstate(all="ignore"):
            gap = {k: (s[..., 1 + i, :] - s[..., 1 + K + i, :]) / s[..., 0, :] for i, k in enumerate(OUT)}
            size = {k: np.log(s[..., 1 + i, :] / s[..., 1 + K + i, :]) for i, k in enumerate(OUT[:3])}
            side = lambda v: v[..., 0] - v[..., 1]
            return {**{k: side(v) for k, v in gap.items()}, "balance": side(size["win"] - size["fail"]), "tilt": side(size["win"] - size["deep"])}
    one, many = stats(S.sum(axis=0)), stats(np.tensordot(boot.get(len(months), min(BLOCK[h], len(months))), S, 1))
    for k in one:
        out[k] = float(one[k]) if np.isfinite(one[k]) else np.nan
        out[f"{k}_lo"], out[f"{k}_hi"] = ends(many[k])
    per = pd.DataFrame({"year": x["year"].to_numpy(), "up": up, **{k: x[a].to_numpy() - x[b].to_numpy() for k, a, b in zip(OUT, y, e)}}).groupby(["year", "up"])[list(OUT)].agg(["mean", "size"])
    m, n = per.xs("mean", axis=1, level=1).unstack("up"), per[("win", "size")].unstack("up")
    good = (n >= 5).all(axis=1)
    for k in OUT:
        g = (m[(k, True)] - m[(k, False)])[good]
        out[f"{k}_years"], out[f"{k}_years_up"] = float(g.mean()) if len(g) else np.nan, int((g > 0).sum())
    out["years"] = int(good.sum())
    return out


def table_features(d: pd.DataFrame, boot: Boot) -> pd.DataFrame:
    rows = []
    for sample, kinds in (("전체 적격", (("g_", "같은 칸 안의 순위", "g_"),)), ("강세 신호", (("s_", "비교 집단 안의 순위", "e_"), ("v_", "같은 해 신호끼리의 값", "e_")))):
        x = d[d[SAMPLES[sample]] & d["valid"]]
        for pre, how, expected in kinds:
            for h in HORIZONS:
                for f in FEATURES:
                    for name in LOOKS:
                        rows.append({"sample": sample, "how": how, "horizon": h, "feature": f, "label": FEATURES[f], "look": name, **contrast(look(x, name), f"{pre}{f}", h, boot, expected)})
    return pd.DataFrame(rows)


def judge(t: pd.DataFrame) -> pd.DataFrame:
    """Exploratory marks per sample, ranking, horizon and feature; the value names the end that is meant. The rules are those of the
    definition memo, section 6. clear = the 95% interval leaves out 0 and both halves have the sign of the whole.
    avoid: clearly fewer failures, by a larger factor than winners, and winners not clearly fewer. capture: clearly more winners and
    the tilt interval leaves out 0 on that side. unsure: failures or winners clearly differ, but a wider or narrower spread would do
    the same (the end with more of them). strong: the mean differs clearly and one of the two tails agrees."""
    rows = []
    out0 = lambda r, k: r[f"{k}_lo"] > 0 or r[f"{k}_hi"] < 0
    side = lambda up: "상위 1/3" if up else "하위 1/3"
    for key, g in t.groupby(["sample", "how", "horizon", "feature"], sort=False):
        g = g.set_index("look")
        r, halves = g.loc["전체"], [g.loc[x] for x in HALVES]
        clear = lambda k: out0(r, k) and all(np.sign(x[k]) == np.sign(r[k]) for x in halves)
        row = {**dict(zip(("sample", "how", "horizon", "feature"), key)), "label": r["label"], "avoid": "", "capture": "", "unsure": "", "strong": ""}
        few, many = -np.sign(r["fail"]), np.sign(r["win"])                    # the end with fewer failures, with more winners (1 = highest third)
        if clear("fail") and r["balance"] * few > 0 and not (clear("win") and many != few):
            row["avoid"] = side(few > 0)
        if clear("win") and out0(r, "tilt") and np.sign(r["tilt"]) == many:
            row["capture"] = side(many > 0)
        if not row["avoid"] and not row["capture"] and (clear("fail") or clear("win")):
            row["unsure"] = side(few < 0 if clear("fail") else many > 0)
        if clear("net") and (r["fail"] * np.sign(r["net"]) <= 0 or many == np.sign(r["net"])):
            row["strong"] = side(r["net"] > 0)
        for k in (*OUT, "balance", "tilt"):
            row |= {k: r[k], f"{k}_lo": r[f"{k}_lo"], f"{k}_hi": r[f"{k}_hi"]}
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- what every third looks like

def tell(x: pd.DataFrame, h: int, expected: str) -> dict:
    y = x[f"net{h}"].dropna()
    if not len(y):
        return {"n": 0}
    q = y.quantile([.05, .25, .5, .75, .95]).to_numpy()
    out = {"n": len(y), "names": int(x.loc[y.index, "col"].nunique()), "days": int(x.loc[y.index, "t"].nunique()), "win": x[f"win{h}"].mean(), "fail": x[f"fail{h}"].mean(), "deep": x[f"deep{h}"].mean(), "mean": y.mean(), "q05": q[0], "q25": q[1], "median": q[2], "q75": q[3], "q95": q[4],
           "positive": (y > 0).mean(), "below_-50%": (y <= -.5).mean(), "pool_win": x[f"{expected}win{h}"].mean(), "pool_fail": x[f"{expected}fail{h}"].mean(), "pool_deep": x[f"{expected}deep{h}"].mean(), "pool_mean": x[f"{expected}net{h}"].mean(), "sigma": x.loc[y.index, "sigma"].median()}
    return out


PLACE = {-1.0: "하위 1/3", 0.0: "가운데 1/3", 1.0: "상위 1/3"}


def groups_of(d: pd.DataFrame):
    """(sample, feature, third, rows, prefix of the pool's own outcome)"""
    for sample, pre, expected in (("전체 적격", "g_", "g_"), ("강세 신호", "s_", "e_")):
        x = d[d[SAMPLES[sample]] & d["valid"]]
        yield sample, "", "모두", x, expected
        for f in FEATURES:
            for v, name in PLACE.items():
                yield sample, f, name, x[x[pre + f] == v], expected
        yield sample, "er63", "63일 동안 오르지 않음", x[x["r63"] <= 0], expected


def table_thirds(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sample, f, name, x, e in groups_of(d):
        value = x[f].quantile([.1, .5, .9]).to_numpy() if f else [np.nan] * 3
        for h in HORIZONS:
            rows.append({"sample": sample, "horizon": h, "feature": f, "third": name, "value_q10": value[0], "value_q50": value[1], "value_q90": value[2], "rank_median": x[f"p_{f}"].median() if f else np.nan, **tell(x, h, e)})
    return pd.DataFrame(rows)


BINS = {250: np.r_[-np.inf, np.arange(-.9, 3.01, .1), np.inf], 60: np.r_[-np.inf, np.arange(-.9, 2.01, .1), np.inf]}


def table_hist(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sample, f, name, x, _ in groups_of(d):
        for h in HORIZONS:
            y = x[f"net{h}"].dropna().to_numpy()
            n = np.histogram(y, BINS[h])[0]
            rows += [{"sample": sample, "horizon": h, "feature": f, "third": name, "from": a, "to": b, "n": int(k), "share": k / max(len(y), 1)} for a, b, k in zip(BINS[h][:-1], BINS[h][1:], n)]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- signals against their pool, years, direct pairs

def means(x: pd.DataFrame, cols: list, h: int, boot: Boot, months: np.ndarray | None = None) -> dict:
    """Mean of each column over the rows with its month-block interval."""
    x = x.dropna(subset=cols)
    months = np.sort(x["month"].unique()) if months is None else months
    if not len(x):
        return {"n": 0}
    at = np.searchsorted(months, x["month"].to_numpy())
    S = np.stack([np.bincount(at, v, len(months)) for v in (np.ones(len(x)), *(x[c].to_numpy(float) for c in cols))], axis=1)
    many = boot.get(len(months), min(BLOCK[h], len(months))) @ S
    out = {"n": len(x)}
    for k, c in enumerate(cols):
        with np.errstate(all="ignore"):
            out[c] = S[:, k + 1].sum() / len(x)
            out[f"{c}_lo"], out[f"{c}_hi"] = ends(many[:, k + 1] / many[:, 0])
    return out


def table_versus(d: pd.DataFrame, boot: Boot) -> pd.DataFrame:
    """All signals together against the other eligible names of their day and fifth."""
    x, rows = d[d["signal"] & d["valid"]], []
    for h in HORIZONS:
        for name in LOOKS:
            g = look(x, name)
            z = g.assign(**{k: g[f"{k}{h}"] - g[f"e_{k}{h}"] for k in OUT})
            g = g[z["net"].notna()]
            rows.append({"horizon": h, "look": name, **means(z, list(OUT), h, boot, np.sort(z["month"].unique())), **{f"signal_{k}": g[f"{k}{h}"].mean() for k in OUT}, **{f"pool_{k}": g[f"e_{k}{h}"].mean() for k in OUT}})
    return pd.DataFrame(rows)


def table_years(d: pd.DataFrame) -> pd.DataFrame:
    x, rows = d[d["signal"] & d["valid"]], []
    for h in HORIZONS:
        for y, g in x.groupby("year"):
            g = g[g[f"net{h}"].notna() & g[f"e_net{h}"].notna()]
            rows.append({"horizon": h, "year": y, "n": len(g), "days": g["t"].nunique(), **{f"signal_{k}": g[f"{k}{h}"].mean() for k in OUT}, **{f"pool_{k}": g[f"e_{k}{h}"].mean() for k in OUT}})
    return pd.DataFrame(rows)


def table_direct(d: pd.DataFrame, boot: Boot) -> pd.DataFrame:
    """Signals of the same day and fifth against each other: the one with the highest and the one with the lowest value of a feature."""
    rows = []
    for h in HORIZONS:
        x = d[d["signal"] & d["valid"] & d[f"net{h}"].notna()]
        x = x[x.groupby("cell")["cell"].transform("size") >= 2]
        cells = x["cell"].nunique()
        for f in FEATURES:
            row = {"horizon": h, "feature": f, "label": FEATURES[f], "cells_with_two_signals": cells, "days": x["t"].nunique(), "years": x["year"].nunique()}
            if cells >= MANY:
                z = x.sort_values(["cell", f, "col"])
                a, b = z.groupby("cell").tail(1).set_index("cell"), z.groupby("cell").head(1).set_index("cell").reindex(z["cell"].drop_duplicates())
                a = a.reindex(b.index)
                differ = (a[f] != b[f]).to_numpy()
                g = pd.DataFrame({"month": a["month"], **{k: a[f"{k}{h}"] - b[f"{k}{h}"] for k in OUT}})[differ]
                row |= means(g, list(OUT), h, boot)
            rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- does ER add anything to the plain return?

def overlap(d: pd.DataFrame) -> pd.DataFrame:
    """How alike the orders by r63, ER63 and TE63 are among the names that rose: whole sample = inside a cell, signals = by the
    rank in their pool, the orders that make the thirds."""
    rows = []
    for sample, flag in SAMPLES.items():
        x = d[d[flag] & d["valid"]]
        up = x[x["r63"] > 0].assign(all=1)
        yes = pd.Series(True, up.index)
        q = pd.DataFrame({f: rank_in(up, f, "cell", yes) if flag == "grid" else rank_in(up, f"p_{f}", "all", up[f"p_{f}"].notna()) for f in ("r63", *RISING)}).dropna()
        top, near = q.apply(thirds) == 1, q.rank().corr()
        both = lambda a, b: float((top[a] & top[b]).sum() / max(top[a].sum(), 1))
        rows.append({"sample": sample, "n": len(q), "share_not_rising": float((x["r63"] <= 0).mean()), "spearman_te_r63": near.loc["te63", "r63"], "spearman_te_er": near.loc["te63", "er63"], "spearman_r63_er": near.loc["r63", "er63"],
                     "top_third_te_also_top_r63": both("te63", "r63"), "top_third_te_also_top_er": both("te63", "er63"), "top_third_r63_also_top_er": both("r63", "er63")})
    return pd.DataFrame(rows)


def pair_up(r: np.ndarray, s: np.ndarray, v: np.ndarray) -> list[tuple[int, int]]:
    """Pairs (higher v, lower v) of rows with nearly the same r and s. In the order of r, each takes the free partner whose v differs most."""
    order, used, out = np.argsort(r, kind="stable"), np.zeros(len(r), bool), []
    for a, i in enumerate(order):
        if used[i]:
            continue
        rest = order[a + 1:]
        j = rest[~used[rest] & (r[rest] - r[i] <= CALIPER["r63"]) & (np.abs(s[rest] - s[i]) <= CALIPER["sigma"]) & (v[rest] != v[i])]
        if len(j):
            j = j[np.argmax(np.abs(v[j] - v[i]))]
            used[i] = used[j] = True
            out.append((i, j) if v[i] > v[j] else (j, i))
    return out


def table_pairs(d: pd.DataFrame, boot: Boot) -> pd.DataFrame:
    """ER63 at (nearly) the same 63-session return and volatility, same day and fifth: higher minus lower ER."""
    rows = []
    for sample in SAMPLES:
        for least in (0.0, .30):
            for h in HORIZONS:
                x = d[d[SAMPLES[sample]] & d["valid"] & (d["r63"] > least) & d[f"net{h}"].notna()].reset_index(drop=True)
                r, s, v = np.log1p(x["r63"].to_numpy()), np.log(x["sigma"].to_numpy()), x["er63"].to_numpy()
                found = []
                for _, i in x.groupby("cell").indices.items():
                    if len(i) > 1:
                        found += [(i[a], i[b]) for a, b in pair_up(r[i], s[i], v[i])]
                base = {"sample": sample, "r63_above": least, "horizon": h, "names_available": len(x), "pairs": len(found)}
                if len(found) < MANY:
                    rows.append({**base, "part": "모든 짝"})
                    continue
                a, b = np.array(found).T
                z = pd.DataFrame({"month": x["month"].to_numpy()[a], "gap": v[a] - v[b], "left_r": r[a] - r[b], "left_s": s[a] - s[b], **{k: x[f"{k}{h}"].to_numpy()[a] - x[f"{k}{h}"].to_numpy()[b] for k in OUT}})
                for part, g in (("모든 짝", z), ("ER 차이가 큰 1/3", z[z["gap"] >= z["gap"].quantile(2 / 3)])):
                    rows.append({**base, "part": part, "paired_share": 2 * len(found) / len(x), "er_gap": g["gap"].mean(), "left_log_r63": g["left_r"].mean(), "left_ln_sigma": g["left_s"].mean(), **means(g, list(OUT), h, boot)})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- the state of the market on the day

def trailing(x: np.ndarray, back: int = 1260, least: int = 250) -> np.ndarray:
    """Share of the last `back` days (today included) with a value at or below today's."""
    return pd.Series(x).rolling(back, min_periods=least).rank(pct=True).to_numpy()


def states(w: World) -> pd.DataFrame:
    """Five descriptions of the evening of day t, from the past only."""
    p, b = w.p, w.b
    spy = pd.Series(p.spy)
    ok = p.eligible & (b.fifth > 0)
    count = ok.sum(axis=1)
    every = SimpleNamespace(signal=ok, c=b.c, vol=b.vol)
    mv = ss.moves(every)
    with np.errstate(all="ignore"):
        strong = np.where(count >= 30, (ok & (mv["r60"] >= ss.STRONG)).sum(axis=1) / count, np.nan)
        sigma = np.array([np.median(b.vol[t, ok[t]]) if count[t] >= 30 else np.nan for t in range(w.T)])
        first = ss.crossings(every, mv).sum(axis=1)
        dense = pd.Series(first).rolling(20).sum().to_numpy() / pd.Series(count).rolling(20).mean().to_numpy() * 100
    dense = np.where(np.isfinite(strong), dense, np.nan)
    level = (spy / spy.rolling(200, min_periods=200).mean() - 1).to_numpy()
    down = (spy / spy.rolling(BACK, min_periods=200).max() - 1).to_numpy()
    cut = lambda x, edges, names: np.where(np.isfinite(x), np.array(names, object)[np.searchsorted(edges, np.nan_to_num(x))], None)
    three = lambda x: cut(trailing(x), (1 / 3, 2 / 3), ("지난 5년의 하위 1/3", "가운데 1/3", "지난 5년의 상위 1/3"))
    return pd.DataFrame({"SPY 200일 평균": cut(level, (0,), ("아래", "위")), "SPY 52주 고가까지": cut(down, (-.15, -.05), ("−15% 아래", "−15 – −5%", "−5% 안")), "+50% 이상 오른 종목의 비율": three(strong),
                         "적격 종목 변동성의 중앙값": three(sigma), "최근 20일 강세 신호의 밀도": three(dense)})


def table_states(w: World, d: pd.DataFrame, boot: Boot) -> pd.DataFrame:
    s, rows = states(w), []
    for sample, expected in (("강세 신호", "e_"), ("전체 적격", "g_")):
        x = d[d[SAMPLES[sample]] & d["valid"]]
        for h in HORIZONS:
            g = x[x[f"net{h}"].notna() & x[f"{expected}net{h}"].notna()]
            g = g.rename(columns={f"{k}{h}": k for k in OUT})
            for name in s:
                at = s[name].to_numpy()[g["t"]]
                for v in pd.unique(s[name].dropna()):
                    z = g[at == v]
                    rows.append({"sample": sample, "horizon": h, "state": name, "value": v, "days": z["t"].nunique(), "years": z["year"].nunique(), "largest_year": z["year"].value_counts(normalize=True).max() if len(z) else np.nan, "share_of_winners": z["win"].sum() / max(g["win"].sum(), 1), "share_of_rows": len(z) / max(len(g), 1),
                                 **means(z, list(OUT), h, boot), **{f"pool_{k}": z[f"{expected}{k}{h}"].mean() for k in OUT}})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- counts

def table_sample(w: World, d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sample, flag in SAMPLES.items():
        x = d[d[flag]]
        put = lambda what, n: rows.append({"sample": sample, "what": what, "n": int(n), "share": n / max(len(x), 1)})
        put("행 (날짜 × 종목)", len(x))
        put("  서로 다른 날짜", x["t"].nunique())
        put("  서로 다른 종목", x["col"].nunique())
        for f, name in FEATURES.items():
            put(f"  계산할 수 없음: {name}", x[f].isna().sum())
        put("아홉 특징이 모두 있는 행", x["valid"].sum())
        x = x[x["valid"]]
        put("  63일 동안 오르지 않은 행 (ER63 · TE63 순위에서 따로 둠)", (x["r63"] <= 0).sum())
        put(f"  같은 날 · 같은 변동성 종목이 {LEAST}개 미만인 행", (x["pool"] < LEAST).sum())
        put("  다음 거래일에 살 수 없던 행", (x["how250"] == UNFILLED).sum())
        for h in HORIZONS:
            put(f"  {h}일 결과가 확정되지 않은 행", (x[f"how{h}"] == UNFINISHED).sum())
            for k, name in ((cs.SALE, "예정대로 매도"), (cs.EVENT, "그 전에 상장폐지"), (cs.SILENT, "기록 없이 거래가 끊김")):
                put(f"  {h}일: {name}", (x[f"how{h}"] == k).sum())
    n = d[d["signal"]].groupby("t").size()
    rows += [{"sample": "강세 신호", "what": f"하루에 신호가 {k}인 날", "n": int(v), "share": v / max(len(n), 1)} for k, v in (("1개", (n == 1).sum()), ("2–4개", n.between(2, 4).sum()), ("5개 이상", (n >= 5).sum()))]
    size = d[d["valid"]].groupby("cell").size()
    rows += [{"sample": "비교 집단", "what": k, "n": int(v), "share": np.nan} for k, v in (("칸의 수", len(size)), ("칸마다 종목 수의 중앙값", size.median()), ("칸마다 종목 수의 최소", size.min()))]
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- run

def study(w: World, log=lambda *_: None) -> tuple[dict, pd.DataFrame]:
    sig = signals(w)
    d = place(rows_of(w, sig))
    log(f"신호 {len(sig):,}건, 계산에 쓰는 행 {len(d):,}개 (전체 적격 {int(d['grid'].sum()):,}), 특징 계산 끝")
    d, boot = outcomes(w, d), Boot()
    log("거래 결과 계산 끝")
    main = table_features(d, boot)
    log("특징 표 끝")
    return {"sample": table_sample(w, d), "features": main, "labels": judge(main), "thirds": table_thirds(d), "hist": table_hist(d), "versus": table_versus(d, boot), "years": table_years(d),
            "direct": table_direct(d, boot), "overlap": overlap(d), "pairs": table_pairs(d, boot), "states": table_states(w, d, boot)}, d


def crsp_world(panel: Path, stored: Path, fix: Path, private: Path, make: bool, log=print) -> tuple[World, dict]:
    """The repaired market of group 0. make: rebuild the list of eligible names (needs memory) and store it for the run."""
    dates = bm.read_wide(panel / "close.parquet", [bm.BENCHMARK]).index
    found = cc.compare(dates)
    if found["sessions_missing_in_the_data"] or found["duplicates"] or dates[-1] > pd.Timestamp("2023-12-31"):
        raise SystemExit(f"달력이 맞지 않음: {found}")
    names = private / "eligible.parquet"
    if make:
        private.mkdir(parents=True, exist_ok=True)
        cc.eligibility(panel, 0, {"new": (True, True)})["new"][1].to_parquet(names)
        log("적격 목록 저장")
    g = cc.Group(panel, stored, fix, True, pd.read_parquet(names))
    if not cc.sessions_of(g.p.dates).all() or g.p.dates[-1] > pd.Timestamp("2023-12-31"):
        raise SystemExit("휴장일 줄이나 2024년 자료가 남아 있음")
    return World(g.p, g.event), {"calendar": found, "delisting_bars": g.moved}


def shifts(w: World, sig: pd.DataFrame, dates: pd.DatetimeIndex, then: pd.DataFrame, near: int = 5) -> pd.DataFrame:
    """Candidates of C-12 that the repair removed or added: is the same name a candidate within `near` sessions of the old day?"""
    until = pd.Timestamp(cs.END)
    old = pd.DataFrame({"symbol": then["symbol"].astype(str), "date": dates[then["t"]]})
    new = pd.DataFrame({"symbol": w.p.symbols[sig["col"]].astype(str), "date": w.p.dates[sig["t"]]})
    new = new[new["date"] < w.p.dates[np.searchsorted(w.p.dates, until, side="right") - 1]]
    both = old.merge(new, on=["symbol", "date"], how="outer", indicator=True)
    gone, fresh = both[both["_merge"] == "left_only"].copy(), both[both["_merge"] == "right_only"].copy()
    for x in (gone, fresh):
        x["at"] = np.searchsorted(w.p.dates, x["date"])
    pair = gone.merge(fresh, on="symbol")
    pair = pair[(pair["at_x"] - pair["at_y"]).abs() <= near]
    moved = pair.drop_duplicates(["symbol", "at_x"]).drop_duplicates(["symbol", "at_y"])
    return pd.DataFrame([("없어진 후보", len(gone)), ("새로 생긴 후보", len(fresh)), (f"그중 같은 종목의 신호가 {near}거래일 안에서 옮겨진 것 (짝)", len(moved)), ("짝을 뺀 없어진 후보", len(gone) - len(moved)), ("짝을 뺀 새 후보", len(fresh) - len(moved))], columns=["what", "n"])


def run(panel: Path, stored: Path, fix: Path, c12: Path, out: Path, code: str, check: bool, log=print) -> None:
    t0 = time.time()
    say = lambda what: log(f"[{time.time() - t0:5.0f}초, {a8.peak_mb() or 0:,.0f} MB] {what}")
    public, private, counted = out / "public", out / "private", out / "public" / "g140"
    if (public / "DONE").exists():
        raise SystemExit("C-13의 결과가 이미 있음: 다시 돌리지 않음")
    if not (counted / "DONE").exists():
        raise SystemExit("G140 개수 집계가 먼저 끝나야 함")
    w, meta = crsp_world(panel, stored, fix, private, check, say)
    sig = signals(w)
    until = int(np.searchsorted(w.p.dates, pd.Timestamp(cs.END), side="right")) - 1
    now, then = int((sig["t"] < until).sum()), int(pd.read_csv(counted / "steps.csv")["candidates"].iloc[-1])
    say(f"신호 {len(sig):,}건, 그중 C-12와 같은 기간 {now:,}건 (G140 집계 {then:,}건)")
    if now != then:
        raise SystemExit("G140 집계와 신호 수가 다름")
    if check:
        moved = shifts(w, sig, bm.read_wide(panel / "close.parquet", [bm.BENCHMARK]).index, pd.read_parquet(c12, columns=["t", "symbol"]))
        moved.to_csv(counted / "shifts.csv", index=False)
        d = place(rows_of(w, sig))
        say(f"행 {len(d):,}, 특징이 모두 있는 행 {int(d['valid'].sum()):,}, 전체 적격 {int(d['grid'].sum()):,}\n{moved.to_string(index=False)}")
        say(d.loc[d["signal"], list(FEATURES)].describe().T.to_string())
        return
    tables, d = study(w, say)
    public.mkdir(parents=True, exist_ok=True)
    for k, x in tables.items():
        x.to_csv(public / f"{k}.csv", index=False, float_format="%.6g")
    d.assign(date=w.p.dates[d["t"]], symbol=w.p.symbols[d["col"]]).to_parquet(private / "rows.parquet")
    meta = {"task": "C-13", "code": code, "group": 0, "signals_from": str(w.p.dates[w.s0].date()), "signals_to": str(w.p.dates[w.last].date()), "outcomes_to": str(w.p.dates[-1].date()), "signals": len(sig), "rows": len(d), "resamples": BOOT, "block_months": BLOCK,
            "winner": WIN, "failure": FAIL, "mirror": DEEP, **meta, "accounts_run": False, "seconds": round(time.time() - t0, 1), "peak_memory_mb": a8.peak_mb(), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (public / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (public / "DONE").write_text(meta["finished"] + "\n", encoding="utf-8")
    say(f"끝: {public}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="큰 승자와 실패의 선별 (C-13)")
    ap.add_argument("what", choices=("check", "run"))
    for k in ("panel", "stored", "fix", "c12", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--code", default="")
    a = ap.parse_args(argv)
    run(a.panel, a.stored, a.fix, a.c12, a.out, a.code, a.what == "check")


if __name__ == "__main__":
    main()
