"""같은 진입에서 매도 방법만 바꾸면 거래 손익이 어떻게 달라지는가 (C-10, group 0의 탐색, 거래 단위). No account, no sizing.

    python -m lab.exit_study --panel DIR --eligible FILE --out DIR      # CRSP, group 0, once, approved 2026-12-24
    python -m lab.exit_study --dry --out DIR                            # synthetic prices, checks the plumbing

Settings fixed before the run: docs/research/lab/2026-12-24_exit_01_settings.md.

Entries  강세 = first day with a 60-session return >= +50% (> 20 sessions after the previous one); 일반 = five eligible names
         per 강세 entry, same day and volatility fifth, below +50%. Bought at the next session's open, the same amount each.
Days     the entry day is session 1. Every method decides on the close of a planned day d and sells at the first normal open
         after it, so a method is nothing but one planned day per trade, and `Trades.net[i, d]` holds what that day pays.
Ends     a delisting pays the last close of the panel (it holds the delisting return); a series that stops without one, or
         finds no open until the end of 2023, is 'unfilled' and only valued at its last price.
Placebo  the planned days of a method, shuffled 200 times among trades of the same group and volatility fifth
         `far`  entered more than 250 sessions apart (main; added before the run, see `far_shuffles`),
         `near` in the same entry quarter (as in the settings table; it leaks later market moves, so it is only shown).

out/public = tables without symbols. out/private = one row per trade (licensed: stays on the user's drive).
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from importlib.util import find_spec
from pathlib import Path

import numpy as np
import pandas as pd

from . import asym_study as a8
from . import bigmove_study as bm
from . import edge_confirm as ec
from . import edge_study as es
from .asym_study import BOOT, REBOUND, SEED
from .edge_study import Board, lag, spaced_mask

STRONG, PER, NEED = 0.50, 5, 270
HS = (60, 250)
FIXED = (5, 10, 20, 40, 60, 120, 250)
RULES = {"L 3σ": ("L", 3), "L 5σ": ("L", 5), "L 8σ": ("L", 8), "T 5σ": ("T", 5), "T 8σ": ("T", 8), "T 12σ": ("T", 12), "S 20일": ("S", 20), "S 40일": ("S", 40), "L 5σ + T 8σ": ("LT", (5, 8))}
FIRST = ("L 5σ", "T 8σ", "S 20일")                     # read first: 강세, H = 250
GROUPS = ("강세", "일반")
SHUFFLES, SMALL, TAIL = 200, 10, 0.05
BIG_LOSS, BIG_WIN = -0.20, 0.50
FILLED, WAITED, DELISTED, UNFILLED = 0, 1, 2, 3
BINS = np.r_[-1.05, np.arange(-0.9, 2.01, 0.1), np.inf]
STATS = ("mean", "win", "payoff", "factor", "big_loss", "big_win", "winners", "losers", "held", "per_day")


# --------------------------------------------------------------------------- entries

def moves(b: Board) -> dict:
    """r20, z20, r60, z60 of asym_study.moves; the others are not needed."""
    out = {}
    for n in (20, 60):
        with np.errstate(all="ignore"):
            g = b.c / lag(b.c, n)
            z = np.log(g) / (lag(b.vol, n) * np.sqrt(n))
        out[f"r{n}"], out[f"z{n}"] = np.where(np.isfinite(g), g - 1, np.nan).astype("float32"), np.where(np.isfinite(z), z, np.nan).astype("float32")
    return out


def crossings(b: Board, mv: dict) -> np.ndarray:
    """First crossings of +50% as counted in study A (lab/trend_study.collect)."""
    with np.errstate(invalid="ignore"):
        good = b.signal & np.all([np.isfinite(v) for v in mv.values()], axis=0)
        return spaced_mask(good & (mv["r60"] >= STRONG) & (lag(mv["r60"], 1) < STRONG))


def entries(b: Board, r60: np.ndarray, first: np.ndarray, money: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(one row per trade that is entered, what happened to every signal and draw)."""
    count = []
    t, col = np.nonzero(first)
    room = t + NEED <= b.T - 1
    opened = np.zeros(len(t), bool)
    opened[room] = b.normal[t[room] + 1, col[room]]
    count += [("강세", "첫 돌파 신호", len(t)), ("강세", "진입 뒤 270거래일이 2023년 안에 없음", (~room).sum()), ("강세", "다음 거래일에 거래 또는 시가 없음", (room & ~opened).sum()), ("강세", "진입", opened.sum())]
    t, col = t[opened], col[opened]
    with np.errstate(invalid="ignore"):
        pool = b.signal & (r60 < STRONG)                       # also drops names whose 60-session return is unknown
    rng, roots, cols, short = np.random.default_rng(SEED), [], [], 0
    for i, (day, j) in enumerate(zip(t, col)):
        names = np.flatnonzero(pool[day] & (b.fifth[day] == b.fifth[day, j]))
        short += len(names) < PER
        pick = rng.choice(names, min(PER, len(names)), replace=False) if len(names) else names
        roots += [i] * len(pick)
        cols += pick.tolist()
    roots, cols = np.array(roots, int), np.array(cols, int)
    ok = b.normal[t[roots] + 1, cols]
    count += [("일반", "뽑은 종목", len(cols)), ("일반", "후보가 5개 미만인 강세 진입", short), ("일반", "다음 거래일에 거래 또는 시가 없음", (~ok).sum()), ("일반", "진입", ok.sum())]
    d = pd.concat([pd.DataFrame({"group": "강세", "root": np.arange(len(t)), "t": t, "col": col}), pd.DataFrame({"group": "일반", "root": roots[ok], "t": t[roots[ok]], "col": cols[ok]})], ignore_index=True)
    day, c = d["t"].to_numpy(), d["col"].to_numpy()
    d["w"] = 1 / d.groupby(["group", "root"])["root"].transform("size")
    d["y"], d["q"] = b.year[day + 1].astype(int), b.quarter[day + 1].astype(int)         # of the entry day
    d["fifth"], d["sigma"], d["r60"], d["money"] = b.fifth[day, c].astype(int), b.vol[day, c].astype(float), r60[day, c], money[day, c]
    cap = b.p.cap_rank[day, c] if b.p.cap_rank is not None else np.full(len(d), np.nan)
    d["cost"] = 2 * ec.one_way(pd.DataFrame({"cap": cap, "y": b.year[day]}))
    return d, pd.DataFrame(count, columns=["group", "what", "n"])


# --------------------------------------------------------------------------- what every planned day pays

class Trades:
    """d plus: close / entry on days with a trade (path), and per planned day 0..250 the net return, sessions held and kind of end."""

    def __init__(self, b: Board, d: pd.DataFrame, codes: dict):
        self.d, H = d, max(HS)
        t, col, T = d["t"].to_numpy(), d["col"].to_numpy(), b.T
        gone = np.array([str(s) in codes for s in b.p.symbols]) & (b.last < T - 1)
        nxt = np.full((T + 1, b.c.shape[1]), T, "int32")       # first normal open at or after a session, T = none
        for s in range(T - 1, -1, -1):
            nxt[s] = np.where(b.normal[s], s, nxt[s + 1])
        self.entry = b.p.open[t + 1, col].astype("float64")
        day = t[:, None] + np.arange(H + 1)                    # planned day d is session t + d
        cc = col[:, None]
        traded = np.isfinite(b.p.close[day, cc]) & (b.p.volume[day, cc] > 0)
        self.path = np.where(traded, b.p.close[day, cc] / self.entry[:, None], np.nan)
        self.path[:, 0] = np.nan
        sell = nxt[day + 1, cc]
        found = sell < T
        last = b.last[col]
        price = np.where(found, b.p.open[np.minimum(sell, T - 1), cc], b.c[last, col][:, None]).astype("float64")
        self.end = np.where(found, np.where(sell == day + 1, FILLED, WAITED), np.where(gone[col][:, None], DELISTED, UNFILLED)).astype("int8")
        self.gross = price / self.entry[:, None] - 1
        self.net = self.gross - d["cost"].to_numpy()[:, None]
        self.held = np.maximum(np.where(found, sell, last[:, None]) - (t[:, None] + 1), 1).astype("float64")
        self.never = (self.end[:, 1:] == UNFILLED).any(axis=1)
        self.i = np.arange(len(d))

    def pick(self, table: np.ndarray, plan: np.ndarray) -> np.ndarray:
        return table[self.i, plan]


def first_day(hit: np.ndarray) -> np.ndarray:
    """First column that is True, 999 if none."""
    return np.where(hit.any(axis=1), hit.argmax(axis=1), 999)


def trigger(tr: Trades, kind: str, k) -> tuple[np.ndarray, np.ndarray]:
    """(day on which the rule first holds at a close with a trade, 999 = never; the line on that day / entry, nan for S)."""
    P, sigma = tr.path, tr.d["sigma"].to_numpy()
    if kind == "LT":
        (a, la), (c, lc) = trigger(tr, "L", k[0]), trigger(tr, "T", k[1])
        return np.minimum(a, c), np.where(c < a, lc, np.where(a < c, la, np.fmax(la, lc)))
    with np.errstate(invalid="ignore"):
        if kind == "S":                                        # one look: day k, or the next day with a trade
            look = first_day(np.isfinite(P) & (np.arange(P.shape[1]) >= k))
            at = np.minimum(look, P.shape[1] - 1)
            return np.where((look < 999) & (P[tr.i, at] <= 1), look, 999), np.full(len(P), np.nan)
        base = np.ones_like(P) if kind == "L" else np.maximum(np.fmax.accumulate(np.where(np.isfinite(P), P, 1.0), axis=1), 1.0)
        line = base * np.exp(-k * sigma)[:, None]
        day = first_day(P <= line)
    return day, np.where(day < 999, line[tr.i, np.minimum(day, P.shape[1] - 1)], np.nan)


def plan_of(day: np.ndarray, H: int) -> np.ndarray:
    """Planned day of a method: the day of its rule, H when it did not hold before H (also when the series ended first)."""
    return np.where(day < H, day, H)


# --------------------------------------------------------------------------- placebo

def cells(d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(cell per trade, 0 quarter x fifth / 1 year x fifth / 2 year): trades of cells below 10 are pooled one step wider."""
    g = pd.factorize(d["group"])[0]
    keys = [g * 10 ** 6 + d["q"] * 10 + d["fifth"], g * 10 ** 6 + d["y"] * 10 + d["fifth"], g * 10 ** 6 + d["y"] * 10]
    cell, level = np.full(len(d), -1, "int64"), np.zeros(len(d), int)
    left = np.ones(len(d), bool)
    for step, key in enumerate(keys):
        key = key.to_numpy()
        n = pd.Series(key[left]).value_counts()
        ok = left & (np.isin(key, n.index[n >= SMALL]) if step < 2 else True)
        cell[ok], level[ok] = key[ok] + step * 10 ** 8, step
        left &= ~ok
    return np.unique(cell, return_inverse=True)[1], level


def shuffles(cell: np.ndarray, seed: int = SEED) -> np.ndarray:
    """SHUFFLES x trades: whose planned day a trade receives."""
    rng, home = np.random.default_rng(seed), np.argsort(cell, kind="stable")
    out = np.empty((SHUFFLES, len(cell)), "int32")
    for s in range(SHUFFLES):
        out[s, home] = np.argsort(cell + rng.random(len(cell)), kind="stable")
    return out


def far_shuffles(d: pd.DataFrame, gap: int = max(HS), least: int = 50, rounds: int = 200) -> tuple[np.ndarray, float]:
    """(SHUFFLES x trades, share of trades left with a donor inside `gap`). A donor of the same quarter whose rule fired because
    the market fell hands its day to a trade entered earlier, which then sells before that fall: later prices leak into the
    placebo (a price without memory shows it, scripts/exit_null.py). Donors more than `gap` sessions away share no window."""
    rng, t = np.random.default_rng(SEED + 1), d["t"].to_numpy()
    cell = (d["group"].map({g: i for i, g in enumerate(GROUPS)}) * 10 + d["fifth"]).to_numpy()
    n = np.bincount(cell)
    cell = np.where(n[cell] >= least, cell, cell // 10 * 10)               # small fifths of a group together
    out, bad = shuffles(cell, SEED + 1), 0
    member = {c: np.flatnonzero(cell == c) for c in np.unique(cell)}
    for who in out:
        for m in member.values():
            for _ in range(rounds):
                i = m[np.abs(t[who[m]] - t[m]) <= gap]
                if not len(i):
                    break
                k = rng.choice(m, len(i))                                  # trade donors with a random other trade where that helps both
                _, one = np.unique(k, return_index=True)
                i, k = i[one], k[one]
                free = ~np.isin(k, i)
                i, k = i[free], k[free]
                ok = (np.abs(t[who[k]] - t[i]) > gap) & (np.abs(t[who[i]] - t[k]) > gap)
                i, k = i[ok], k[ok]
                who[i], who[k] = who[k].copy(), who[i].copy()
        bad += (np.abs(t[who] - t) <= gap).mean()
    return out, bad / len(out)


# --------------------------------------------------------------------------- numbers

def features(net: np.ndarray, held: np.ndarray, top: np.ndarray, low: np.ndarray) -> np.ndarray:
    """Per trade what the statistics add up: 1, net, gain?, gain, loss, big loss?, big win?, net of the winners, of the losers, sessions."""
    up = net > 0
    return np.stack([np.ones(len(net)), net, up, np.where(up, net, 0), np.where(up, 0, -net), net <= BIG_LOSS, net >= BIG_WIN, np.where(top, net, 0), np.where(low, net, 0), held], axis=1).astype("float64")


def numbers(s: np.ndarray, base: np.ndarray) -> np.ndarray:
    """STATS from weighted sums of features over the last axis; base = the sums of holding to H (denominator of winners and losers)."""
    n, net, u, g, l, bl, bw, top, low, held = np.moveaxis(s, -1, 0)
    with np.errstate(all="ignore"):
        return np.stack([net / n, u / n, (g / u) / (l / (n - u)), g / l, bl / n, bw / n, top / base[..., 7], low / base[..., 8], held / n, net / held], axis=-1)


def quantiles(x: np.ndarray, w: np.ndarray, q=(.05, .25, .50, .75, .95)) -> np.ndarray:
    o = np.argsort(x, kind="stable")
    c = np.cumsum(w[o])
    return x[o][np.minimum(np.searchsorted(c, np.array(q) * c[-1]), len(x) - 1)]


def by_year(f: np.ndarray, w: np.ndarray, block: np.ndarray, size: int) -> np.ndarray:
    return np.stack([np.bincount(block, w * f[:, j], size) for j in range(f.shape[1])], axis=1)


def draws(size: int) -> np.ndarray:
    return np.random.default_rng(SEED).multinomial(size, np.full(size, 1 / size), BOOT).astype(float)


def looks(d: pd.DataFrame, never: np.ndarray) -> dict:
    y = d["y"].to_numpy()
    return {"전체": np.ones(len(d), bool), "2014년 이후": y >= 2014, "네 해 제외": ~np.isin(y, REBOUND), "거래대금 500만 달러 이상": d["money"].to_numpy() >= 5e6, "미체결 진입 제외": ~never}


def extremes(x: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(best, worst) TAIL of the weight."""
    o = np.argsort(x, kind="stable")
    c = np.cumsum(w[o]) / w.sum()
    top, low = np.zeros(len(x), bool), np.zeros(len(x), bool)
    low[o[c <= TAIL + 1e-12]], top[o[c > 1 - TAIL + 1e-12]] = True, True
    return top, low


class Book:
    """All methods on one list of entries."""

    def __init__(self, tr: Trades):
        self.tr, d = tr, tr.d
        self.w = d["w"].to_numpy()
        self.side = {g: (d["group"] == g).to_numpy() for g in GROUPS}
        self.cell, self.level = cells(d)
        self.near = shuffles(self.cell)
        self.far, self.close = far_shuffles(d)
        self.when = {k: trigger(tr, *v) for k, v in RULES.items()}
        self.f, self.plan, self.mid = {}, {}, {}
        for H in HS:
            hold = tr.net[:, H]
            top, low = np.zeros(len(d), bool), np.zeros(len(d), bool)
            for m in self.side.values():
                top[m], low[m] = extremes(hold[m], self.w[m])
            self.f[H, "top"], self.f[H, "low"] = top, low
            for h in FIXED:
                if h <= H:
                    self.add(H, f"F {h}일", np.full(len(d), h), False)
            for k in RULES:
                self.add(H, k, plan_of(self.when[k][0], H), True)

    def add(self, H: int, name: str, plan: np.ndarray, placebo: bool) -> None:
        tr, top, low = self.tr, self.f[H, "top"], self.f[H, "low"]
        self.plan[H, name] = plan
        self.f[H, name] = features(tr.pick(tr.net, plan), tr.pick(tr.held, plan), top, low)
        if placebo:
            self.f[H, name, "near"] = np.mean([features(tr.pick(tr.net, plan[who]), tr.pick(tr.held, plan[who]), top, low) for who in self.near], axis=0)
            total, mid = np.zeros_like(self.f[H, name]), {g: [] for g in GROUPS}
            for who in self.far:
                p = plan[who]
                net = tr.pick(tr.net, p)
                total += features(net, tr.pick(tr.held, p), top, low)
                for g, m in self.side.items():
                    mid[g].append(quantiles(net[m], self.w[m]))
            self.f[H, name, "placebo"] = total / SHUFFLES
            self.mid[H, name] = {g: np.mean(v, axis=0) for g, v in mid.items()}


# --------------------------------------------------------------------------- tables

def compare(book: Book, keep: np.ndarray, H: int, name: str) -> dict:
    """STATS of a method, of holding to H and of its placebo; differences with 95% from the same resampled entry years."""
    w, y = book.w[keep], book.tr.d["y"].to_numpy()[keep]
    u, block = np.unique(y, return_inverse=True)
    pick = draws(len(u))
    s = {k: by_year(book.f[key][keep], w, block, len(u)) for k, key in (("", (H, name)), ("hold", (H, f"F {H}일")), ("placebo", (H, name, "placebo")), ("near", (H, name, "near"))) if key in book.f}
    base = s["hold"]
    v = {k: (numbers(x.sum(axis=0), base.sum(axis=0)), numbers(pick @ x, pick @ base)) for k, x in s.items()}
    out = {}
    for j, k in enumerate(STATS):
        out[k] = v[""][0][j]
        out[f"{k}_low"], out[f"{k}_high"] = np.nanquantile(v[""][1][:, j], [.025, .975])
        for other in ("hold", "placebo", "near"):
            if other in v and (other != "near" or k in ("mean", "held")):
                out[f"{other}_{k}"] = v[other][0][j]
                out[f"vs_{other}_{k}"] = v[""][0][j] - v[other][0][j]
                out[f"vs_{other}_{k}_low"], out[f"vs_{other}_{k}_high"] = np.nanquantile(v[""][1][:, j] - v[other][1][:, j], [.025, .975])
    return out


def table_methods(book: Book) -> pd.DataFrame:
    rows, tr = [], book.tr
    for g, side in book.side.items():
        for look, inside in looks(tr.d, tr.never).items():
            keep = side & inside
            if keep.sum() < a8.LEAST:
                continue
            for H in HS:
                for name in [f"F {h}일" for h in FIXED if h <= H] + list(RULES):
                    plan = book.plan[H, name]
                    net, held, w = tr.pick(tr.net, plan)[keep], tr.pick(tr.held, plan)[keep], book.w[keep]
                    q = quantiles(net, w)
                    r = {"group": g, "look": look, "H": H, "method": name, "n": int(keep.sum()), "early": np.average(plan[keep] < H, weights=w), **dict(zip(("p5", "p25", "median", "p75", "p95"), q)),
                         "held_median": quantiles(held, w, (.5,))[0], "winners_sold": np.average((plan < H)[keep & book.f[H, "top"]]) if (keep & book.f[H, "top"]).any() else np.nan}
                    if look == "전체" and (H, name) in book.mid:
                        r |= {f"placebo_{k}": v for k, v in zip(("p5", "p25", "median", "p75", "p95"), book.mid[H, name][g])}
                    rows.append(r | compare(book, keep, H, name))
    return pd.DataFrame(rows)


def table_between(book: Book) -> pd.DataFrame:
    """강세 minus 일반: how much more (net mean) a rule adds there, against holding to H and against its placebo."""
    rows, d = [], book.tr.d
    for look, inside in looks(d, book.tr.never).items():
        u, block = np.unique(d["y"], return_inverse=True)
        pick = draws(len(u))
        for H in HS:
            for name in RULES:
                r = {"look": look, "H": H, "method": name}
                for other, key in (("hold", (H, f"F {H}일")), ("placebo", (H, name, "placebo"))):
                    x = book.f[H, name][:, 1] - book.f[key][:, 1]
                    one, many = 0.0, 0.0
                    for g, sign in zip(GROUPS, (1, -1)):
                        k = book.side[g] & inside
                        s = by_year(np.stack([x[k], np.ones(k.sum())], axis=1), book.w[k], block[k], len(u))
                        with np.errstate(all="ignore"):
                            one, many = one + sign * s[:, 0].sum() / s[:, 1].sum(), many + sign * (pick @ s[:, 0]) / (pick @ s[:, 1])
                    r[f"vs_{other}"] = one
                    r[f"vs_{other}_low"], r[f"vs_{other}_high"] = np.nanquantile(many, [.025, .975])
                rows.append(r)
    return pd.DataFrame(rows)


def table_fills(book: Book) -> pd.DataFrame:
    """How trades ended and how far below its line a sale was filled."""
    tr, rows = book.tr, []
    for g, side in book.side.items():
        for H in HS:
            for name in [f"F {h}일" for h in FIXED if h <= H] + list(RULES):
                plan = book.plan[H, name]
                end = tr.pick(tr.end, plan)
                r = {"group": g, "H": H, "method": name, "n": int(side.sum())} | {k: int((end[side] == v).sum()) for k, v in (("next_open", FILLED), ("waited", WAITED), ("delisted", DELISTED), ("unfilled", UNFILLED))}
                if name in RULES:
                    day, line = book.when[name]
                    sold = side & (day < H)
                    r |= {"fired": int(sold.sum()), "fired_then_delisted": int((end[sold] == DELISTED).sum())}
                    k = sold & (end <= WAITED) & np.isfinite(line)
                    if k.sum() >= 30:
                        gap = (1 + tr.pick(tr.gross, plan)[k]) / line[k] - 1
                        r |= {f"gap_{n}": v for n, v in zip(("p5", "p25", "median", "p75"), np.quantile(gap, (.05, .25, .5, .75)))} | {"gap_mean": gap.mean(), "gap_worse_5pct": (gap < -.05).mean(), "gap_worse_10pct": (gap < -.10).mean()}
                rows.append(r)
    return pd.DataFrame(rows)


def table_hist(book: Book) -> pd.DataFrame:
    """Share of trades per 10-point bin of the net return: method, holding to H, placebo."""
    rows, tr = [], book.tr
    edges = np.r_[-np.inf, BINS[1:]]
    for g, side in book.side.items():
        w = book.w[side]
        count = lambda net: np.histogram(net[side], edges, weights=w)[0] / w.sum()
        for H in HS:
            for name in [f"F {H}일", *RULES]:
                plan = book.plan[H, name]
                share = count(tr.pick(tr.net, plan))
                other = np.mean([count(tr.pick(tr.net, plan[who])) for who in book.far], axis=0) if name in RULES else np.full(len(share), np.nan)
                rows += [{"group": g, "H": H, "method": name, "from": a, "to": z, "share": s, "placebo": o} for a, z, s, o in zip(BINS[:-1], BINS[1:], share, other)]
    return pd.DataFrame(rows)


def table_years(book: Book) -> pd.DataFrame:
    rows, y, tr = [], book.tr.d["y"].to_numpy(), book.tr
    for g, side in book.side.items():
        for year in np.unique(y):
            k = side & (y == year)
            mean = lambda x: np.average(x[k], weights=book.w[k])
            r = {"group": g, "year": int(year), "n": int(k.sum()), "winners": int((k & book.f[250, "top"]).sum()), "hold250": mean(tr.net[:, 250])}
            for name in FIRST:
                r |= {f"{name}": mean(book.f[250, name][:, 1]), f"{name} 대조군": mean(book.f[250, name, "placebo"][:, 1])}
            rows.append(r)
    return pd.DataFrame(rows)


def table_sample(book: Book) -> pd.DataFrame:
    d, rows = book.tr.d, []
    for g, side in book.side.items():
        e = d[side]
        r = {"group": g, "n": len(e), "names": e["col"].nunique(), "days": e["t"].nunique(), "weight": e["w"].sum(), "repeated": int(e.duplicated(["t", "col"]).sum()), "from_year": int(e["y"].min()), "to_year": int(e["y"].max()), "since_2014": int((e["y"] >= 2014).sum()), "rebound_years": int(e["y"].isin(REBOUND).sum()),
             "liquid": int((e["money"] >= 5e6).sum()), "never_filled": int(book.tr.never[side].sum()), "cost_mean": np.average(e["cost"], weights=e["w"]), **{f"sigma_{k}": v for k, v in zip(("p5", "p25", "median", "p75", "p95"), quantiles(e["sigma"].to_numpy(), e["w"].to_numpy()))},
             "top_fifth": np.average(e["fifth"] == 5, weights=e["w"]), **{f"cell_{k}": np.mean(book.level[side] == j) for j, k in enumerate(("quarter_fifth", "year_fifth", "year"))}, "cells": len(np.unique(book.cell[side])),
             "far_left_close": book.close, "cells_below_10": int((np.unique(book.cell[side], return_counts=True)[1] < SMALL).sum())}
        for H in HS:
            top = e[book.f[H, "top"][side]]
            r |= {f"winners{H}": len(top), f"winner_line{H}": book.tr.net[side, H][book.f[H, "top"][side]].min(), f"loser_line{H}": book.tr.net[side, H][book.f[H, "low"][side]].max(), f"winners_rebound{H}": top["y"].isin(REBOUND).mean(), f"delisted_by{H}": int((book.tr.end[side, H] == DELISTED).sum())}
        rows.append(r)
    return pd.DataFrame(rows)


def tables(book: Book) -> dict:
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice")     # a statistic without its denominator in a small look stays empty
        return {"methods": table_methods(book), "between": table_between(book), "fills": table_fills(book), "hist": table_hist(book), "years": table_years(book), "sample": table_sample(book)}


# --------------------------------------------------------------------------- run

def prepare(p: bm.Prices, money: np.ndarray | None = None) -> tuple[Book, pd.DataFrame]:
    none = np.full(p.close.shape, np.nan, "float32")
    b = Board(p, none, none, *bm.volatility(p))
    b.fwd, b.up, b.dn = {}, {}, {}                            # 60-session outcomes of the older studies: not used, much memory
    mv = moves(b)
    first = crossings(b, mv)
    d, funnel = entries(b, mv["r60"], first, money if money is not None else es.roll(p.close * p.volume, 20, "mean", 10))
    return Book(Trades(b, d, p.merged)), funnel


def run(p: bm.Prices, out: Path, meta: dict, money: np.ndarray | None = None, began: float | None = None, log=print) -> Path:
    began = began or time.time()
    public, private = Path(out) / "public", Path(out) / "private"
    if (public / "methods.csv").exists() and meta["source"] != "synthetic":
        raise SystemExit(f"이미 실행한 결과가 있습니다: {public} (한 번만 실행)")
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    say = lambda what: log(f"[{time.time() - began:5.0f}초] {what} ({a8.peak_mb() or 0:,.0f} MB)")
    say("자료 읽기")
    book, funnel = prepare(p, money)
    say(f"진입 {len(book.w):,}건, 매도 방식과 대조군")
    t = tables(book) | {"funnel": funnel}
    for n, x in t.items():
        x.to_csv(public / f"{n}.csv", index=False, float_format="%.6g")
    d = book.tr.d
    keep = d.assign(symbol=p.symbols[d["col"]], date=p.dates[d["t"]], entry=book.tr.entry)
    for H in HS:
        for name in RULES:
            keep[f"{H} {name}"] = book.plan[H, name]
    keep.to_parquet(private / "trades.parquet")
    np.savez_compressed(private / "paid.npz", net=book.tr.net.astype("float32"), end=book.tr.end)
    say("표 저장")
    (public / "meta.json").write_text(json.dumps({"task": "C-10", "version": "v1", **meta, "symbols": len(p.symbols), "entries": {g: int(m.sum()) for g, m in book.side.items()}, "from": bm.START, "to": bm.END, "seconds": round(time.time() - began, 1), "peak_memory_mb": a8.peak_mb(),
                                                  "seed": SEED, "bootstrap": BOOT, "shuffles": SHUFFLES, "holdout_2024_used": False, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, ensure_ascii=False, indent=2), encoding="utf-8")
    if find_spec("matplotlib") and find_spec("lab.exit_figures"):
        from .exit_figures import write_figures
        write_figures(public, public / "figures")
        say("그림")
    log(f"끝: {public}")
    return public


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="같은 진입, 다른 매도 (거래 단위, group 0의 탐색)")
    ap.add_argument("--panel", type=Path)
    ap.add_argument("--eligible", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry", action="store_true", help="가상 가격으로 계산 과정만 확인")
    ap.add_argument("--code", default="", help="실행한 커밋 (기록용)")
    a = ap.parse_args(argv)
    if a.dry:
        p = bm.dry_prices(260, 3200)
        p.merged = {s: 500 for s in p.symbols}
        run(p, a.out, {"source": "synthetic"})
        return
    if not a.panel or not a.eligible:
        ap.error("--panel 과 --eligible 이 필요합니다 (또는 --dry)")
    began = time.time()
    p = es.load_group(a.panel, a.eligible, 0)
    info = pd.read_csv(a.panel / "info.csv", dtype={"symbol": str}).set_index("symbol")
    p.merged = info["delist_code"].dropna().to_dict()
    p.symbols = p.symbols.astype(str)
    run(p, a.out, {"source": "CRSP panel_daily3000", "sample": "group 0 of 10", "code": a.code}, ec.money_of(a.panel, p), began)


if __name__ == "__main__":
    main()
