"""한정된 돈과 자리에서 언제 팔아야 자산이 더 빨리 느는가 (C-12, group 0의 탐색, 계좌 단위).

    python -m lab.capital_study --panel DIR --eligible FILE --fix FILE --rates DIR --out DIR --code HASH     # CRSP, once, approved 2026-12-28
    ... --check                                                       # only the data, the list of signals and their count, no account

Settings fixed before the run: docs/research/lab/2026-12-28_capital_01_settings.md. Synthetic worlds: scripts/capital_null.py.

Signal    first day with a 60-session return >= +50% (> 20 sessions after the previous one), decided on that day's close with
          nothing a later day shows (G138). Whether it can be bought is only seen at the next open; a failed order is cancelled.
Methods   the five planned-day rules of lab/sell_study.py (hold 250, hold 120, L 5σ, T 8σ, S day 20), one session per plan.
Accounts  재사용   proceeds and slot are used again from the close of the day they come back
          묶어 둔  buys what the hold account of the same repetition buys, sells by the method, uses nothing before that account's slot is free
          무관한 날짜  planned days taken from entries > 250 sessions apart (a diagnosis: nobody could know these days)
Money     decided at the close, never more than the cash that is there. A delisting is valued at the corrected bar and paid
          `delay` sessions later; a series that falls silent without one is paid `stale` of its last price after 60 sessions (G139).

One engine runs all repetitions of an account side by side; tests/capital_walk.py is a second, slow implementation it must equal.
out/public = tables without names. out/private = nothing but the list of signals (licensed: stays on the user's drive).
"""
from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from . import asym_study as a8
from . import bigmove_study as bm
from . import edge_confirm as ec
from . import edge_study as es
from . import sell_study as ss
from .asym_study import REBOUND

SEED, REPS, H = 20261228, 200, 250
END = "2022-11-30"
METHODS = {"F 250일": ("F", 250), "F 120일": ("F", 120), "L 5σ": ("L", 5), "T 8σ": ("T", 8), "S 20일": ("S", 20)}
HOLD, FIRST = "F 250일", ("L 5σ", "T 8σ", "S 20일")            # the three main comparisons: FIRST against HOLD
FREE, ORDER, HELD, TRANSIT, LOCKED = 0, 1, 2, 3, 4
SALE, EVENT, SILENT = 0, 1, 2                                  # how a position ends
CODES = {1: "샀음", 2: "다음 날 정상 시가가 없어 취소", 3: "이미 가진 종목", 4: "빈자리 없음", 5: "현금 부족 (목표 금액의 10% 미만)", 6: "한 주 또는 거래대금 한도 미달"}
KRW = 1334.03                                                  # won per dollar, FRED DEXKOUS 2026-10-16, held fixed
BLOCK, BOOT, WINDOW = 24, 1000, 36                             # months


@dataclass(frozen=True)
class Setup:
    slots: int = 20
    see: float = 0.5
    inverse: bool = False                                      # amount by 1/σ
    rule_cost: float = 1.0                                     # sell cost of rule sales, times
    whole: bool = False                                        # whole shares at the price of the day, 1% of the 20-day dollar volume
    tax: bool = False
    ordinary: bool = False
    cost: float = 1.0
    delay: int = 20                                            # sessions from the delisting bar to usable cash
    stale: float = 0.70                                        # paid for a series that fell silent without a delisting record
    quiet: int = 60                                            # ... after this many sessions without a close
    start: float = 1.0
    exempt: float = 2.5e6 / KRW


BASE = Setup()
VARIANTS = {"기본": BASE, "자리 10개": replace(BASE, slots=10), "신호 전부, 자리 40개": replace(BASE, slots=40, see=1.0), "신호 전부, 자리 20개": replace(BASE, see=1.0), "σ에 반비례한 금액": replace(BASE, inverse=True),
            "규칙 매도 비용 2배": replace(BASE, rule_cost=2.0), "소액 계좌 (15,000달러, 온주)": replace(BASE, whole=True, start=15000.0), "세금": replace(BASE, tax=True, start=15000.0), "일반 진입": replace(BASE, ordinary=True)}
RECOVERY = {"상장폐지 회수 즉시": replace(BASE, delay=0), "상장폐지 회수 60거래일 뒤": replace(BASE, delay=60), "기록 없는 중단 100% 회수": replace(BASE, stale=1.0), "기록 없는 중단 0% 회수": replace(BASE, stale=0.0)}


@dataclass
class Market:
    """Sessions x names, everything an account may read. close carries the last value on; has = there is a close that day."""
    dates: pd.DatetimeIndex
    open: np.ndarray
    close: np.ndarray
    volume: np.ndarray
    has: np.ndarray
    normal: np.ndarray
    event: np.ndarray                                          # session of the corrected delisting bar, a large number = none
    rf: np.ndarray
    cost: np.ndarray                                           # one way, by the market-value rank last known that day
    s0: int
    s1: int
    raw: np.ndarray | None = None                              # price of the day, not adjusted
    adv: np.ndarray | None = None                              # 20-session mean dollar volume up to the day


NEVER = 10 ** 6


# --------------------------------------------------------------------------- when a position ends

class Exits:
    """For signal i and planned day d (0..250): the session the position ends, how, and the cost of the decision day."""

    def __init__(self, m: Market, sig: pd.DataFrame, quiet: int = BASE.quiet):
        t, col, T = sig["t"].to_numpy(), sig["col"].to_numpy(), len(m.dates)
        opened, silent = np.full((T + 1, m.close.shape[1]), NEVER, "int32"), np.full((T + 1, m.close.shape[1]), NEVER, "int32")
        since = np.zeros((T, m.close.shape[1]), "int32")
        for s in range(T):
            since[s] = np.where(m.has[s], 0, (since[s - 1] if s else 0) + 1)
        for s in range(T - 1, -1, -1):
            opened[s] = np.where(m.normal[s], s, opened[s + 1])
            silent[s] = np.where(since[s] == quiet, s, silent[s + 1])
        self.day = np.minimum(t[:, None] + np.arange(H + 1), T - 1)
        cc = col[:, None]
        sale, gone, still = opened[np.minimum(self.day + 1, T), cc], m.event[col][:, None], silent[np.minimum(t + 1, T), col][:, None]
        self.at = np.minimum(np.minimum(sale, gone), still).astype("int32")
        self.kind = np.where(self.at == gone, EVENT, np.where(self.at == sale, SALE, SILENT)).astype("int8")
        self.cost = m.cost[self.day, cc].astype("float32")
        self.waited = (self.kind == SALE) & (self.at > self.day + 1) & (self.at < NEVER)
        self.filled = m.normal[t + 1, col]


def path_of(m: Market, sig: pd.DataFrame) -> SimpleNamespace:
    """Closes with a trade / entry price on day 0..250, in the form sell_study.trigger reads."""
    t, col = sig["t"].to_numpy(), sig["col"].to_numpy()
    day, cc = np.minimum(t[:, None] + np.arange(H + 1), len(m.dates) - 1), col[:, None]
    entry = m.open[t + 1, col].astype("float64")
    with np.errstate(all="ignore"):
        path = np.where(m.has[day, cc] & (m.volume[day, cc] > 0), m.close[day, cc] / entry[:, None], np.nan)
    path[:, 0] = np.nan
    return SimpleNamespace(path=path, d=sig, i=np.arange(len(sig)))


def plans(m: Market, sig: pd.DataFrame) -> dict:
    tr = path_of(m, sig)
    return {k: np.full(len(sig), n) if kind == "F" else ss.plan_of(ss.trigger(tr, kind, n)[0], H) for k, (kind, n) in METHODS.items()}


# --------------------------------------------------------------------------- the accounts

@dataclass
class Result:
    equity: np.ndarray                                         # repetitions x sessions
    code: np.ndarray                                           # per signal, see CODES, 0 = not seen
    want: np.ndarray
    spend: np.ndarray                                          # nan = not bought
    slot: np.ndarray                                           # -1 = no order
    release: np.ndarray                                        # session after whose close slot and money are free
    contrib: np.ndarray                                        # sum of (gain - bill interest) / equity of the day before
    interest: np.ndarray
    taxed: np.ndarray
    use: dict                                                  # per repetition: averages over the sessions
    removed: np.ndarray | None = None                          # daily contribution of the best 1, 5, 10 trades


TOPS = (1, 5, 10)
SMALLEST = 0.10


def simulate(m: Market, sig: pd.DataFrame, x: Exits, plan: np.ndarray, seen: np.ndarray, prio: np.ndarray, s: Setup, early: bool = False,
             lead: Result | None = None, rank: np.ndarray | None = None) -> Result:
    """All repetitions side by side. sig sorted by t; plan (signals) or (repetitions x signals); early = plans below 250 are rule sales."""
    (R, n), N = seen.shape, s.slots
    plan = np.broadcast_to(plan, (R, n))
    t, col = sig["t"].to_numpy(), sig["col"].to_numpy()
    weight = sig["weight"].to_numpy() if s.inverse else np.full(n, 1 / N)
    days = range(m.s0, m.s1 + 1)
    first = np.searchsorted(t, np.arange(m.s0, m.s1 + 2))
    out = Result(np.empty((R, len(days))), np.zeros((R, n), "int8"), np.full((R, n), np.nan), np.full((R, n), np.nan), np.full((R, n), -1, "int8"), np.full((R, n), NEVER, "int32"),
                 np.zeros((R, n)), np.zeros(R), np.zeros(R), {}, None if rank is None else np.zeros((R, len(days), len(TOPS))))
    cash, E = np.full(R, s.start), np.full(R, s.start)
    st, sg, cl = np.zeros((R, N), "int8"), np.zeros((R, N), "int64"), np.full((R, N), -1, "int64")
    units, val, end, kind, until, money, shares, acc = (np.zeros((R, N)) for _ in range(8))
    gain, owed, due = np.zeros(R), np.zeros(R), np.zeros(R)
    use = {k: np.zeros(R) for k in ("stock", "slots", "transit", "silent", "silent_max", "weight_max", "turnover", "costs", "releases", "empty")}
    put = lambda r, v: np.bincount(r, v, R)
    for q, d in enumerate(days):
        rf, C, was = m.rf[d], m.close[d].astype("float64"), val.copy()
        flow = np.zeros((R, N))                                                       # money into the slot minus money out of it
        gone = np.zeros((R, N), bool)
        if q:
            r, k = np.nonzero(st == ORDER)
            if len(r):
                i, j = sg[r, k], cl[r, k]
                ok = m.normal[d, j]
                a, b = r[~ok], k[~ok]
                out.code[a, i[~ok]], out.release[a, i[~ok]], gone[a, b] = 2, d, True
                r, k, i, j = r[ok], k[ok], i[ok], j[ok]
                price, c, paid = m.open[d, j].astype("float64"), m.cost[d - 1, j].astype("float64") * s.cost, money[r, k]
                if s.whole:
                    raw = price * m.raw[d, j].astype("float64") / C[j]
                    paid = np.minimum(shares[r, k], np.floor(paid / (raw * (1 + c)) + 1e-9)) * raw * (1 + c)
                units[r, k], st[r, k], flow[r, k] = paid / (1 + c) / price, HELD, paid
                p = plan[r, i]
                end[r, k], kind[r, k] = x.at[i, p], x.kind[i, p]
                out.code[r, i], out.spend[r, i] = 1, paid
                cash -= put(r, paid)
                use["turnover"] += put(r, paid) / E
                use["costs"] += put(r, paid - paid / (1 + c)) / E
            out.interest += cash * rf
            cash *= 1 + rf
            tied = st == LOCKED
            out.interest += (val * tied).sum(axis=1) * rf
            val[tied] *= 1 + rf
            r, k = np.nonzero((st == HELD) & (end == d))
            if len(r):
                i, j, how = sg[r, k], cl[r, k], kind[r, k]
                p = plan[r, i]
                c = x.cost[i, p].astype("float64") * s.cost * np.where(early & (p < H), s.rule_cost, 1.0)
                gross = units[r, k] * np.select([how == SALE, how == EVENT], [m.open[d, j].astype("float64"), C[j]], C[j] * s.stale)
                back = np.where(how == SALE, gross * (1 - c), gross)
                use["costs"] += put(r, gross - back) / E
                gain += put(r, back - out.spend[r, i])
                val[r, k] = back
                away = how == EVENT
                st[r, k] = np.where(away, TRANSIT, LOCKED)
                until[r, k] = np.where(away, d + s.delay, d if lead is None else lead.release[r, i])
            back = ((st == TRANSIT) | (st == LOCKED)) & (until <= d)
            cash += (val * back).sum(axis=1)
            flow -= val * back
            r, k = np.nonzero(back)
            out.release[r, sg[r, k]] = d
            use["releases"] += put(r, np.ones(len(r)))
            gone |= back
        held = st == HELD
        val = np.where(held, units * C[cl], np.where(gone | (st == ORDER), 0.0, val))
        day = (val - was - flow - rf * (was + np.where(flow > 0, flow, 0))) / E[:, None]
        acc += day
        if rank is not None:
            level = np.where(st == FREE, 0, rank[np.arange(R)[:, None], sg])
            for z, top in enumerate(TOPS):
                out.removed[:, q, z] = np.where((level > 0) & (level <= top), day, 0).sum(axis=1)
        r, k = np.nonzero(gone)
        out.contrib[r, sg[r, k]] = acc[r, k]
        for a in (st, val, acc, units):
            a[gone] = 0
        cl[gone] = -1
        if s.tax:
            if d == m.s1 or m.dates[d + 1].year != m.dates[d].year:
                bill = 0.22 * np.maximum(gain - s.exempt, 0)
                owed, gain, out.taxed = owed + bill, np.zeros(R), out.taxed + bill
            if m.dates[d].month == 5 and m.dates[d + 1].month == 6:
                due, owed = due + owed, np.zeros(R)
            pay = np.minimum(cash, due)
            cash, due = cash - pay, due - pay
        stock = np.where(st == HELD, val, 0)
        E = cash + val.sum(axis=1) - owed - due
        if (cash < -1e-9 * s.start).any() or not (E > 0).all():
            raise AssertionError(f"현금 또는 자산이 음수: {m.dates[d].date()}")
        out.equity[:, q] = E
        quiet = np.where((st == HELD) & ~m.has[d][cl], val, 0).sum(axis=1) / E
        use["stock"] += stock.sum(axis=1) / E
        use["slots"] += (st != FREE).mean(axis=1)
        use["empty"] += (st == FREE).sum(axis=1)
        use["transit"] += np.where(st == TRANSIT, val, 0).sum(axis=1) / E
        use["silent"] += quiet
        use["silent_max"] = np.maximum(use["silent_max"], quiet)
        use["weight_max"] = np.maximum(use["weight_max"], stock.max(axis=1) / E)
        a, b = first[q], first[q + 1]
        if a == b or d == m.s1:
            continue
        sees = seen[:, a:b] if lead is None else lead.slot[:, a:b] >= 0
        order = np.argsort(np.where(sees, prio[:, a:b], np.inf), axis=1)
        many, left = sees.sum(axis=1), cash - owed - due
        for z in range(many.max()):
            r = np.flatnonzero(many > z)
            i = a + order[r, z]
            j, want = col[i], E[r] * weight[i]
            if lead is None:
                free = st[r] == FREE
                code = np.where((cl[r] == j[:, None]).any(axis=1), 3, np.where(~free.any(axis=1), 4, 0))
                k = free.argmax(axis=1)
            else:
                code, k = np.zeros(len(r), int), lead.slot[r, i].astype(int)
                if (st[r, k] != FREE).any():
                    raise AssertionError("묶어 둔 계좌의 자리가 비어 있지 않음")
            get = np.maximum(np.minimum(want, left[r]), 0)
            if lead is None:
                code = np.where((code == 0) & ((get < SMALLEST * want) | (get <= 0)), 5, code)
            if s.whole:
                raw, c = m.raw[d, j].astype("float64"), m.cost[d, j].astype("float64") * s.cost
                with np.errstate(divide="ignore", invalid="ignore"):
                    many_shares = np.minimum(np.floor(get / (raw * (1 + c)) + 1e-9), np.floor(.01 * m.adv[d, j].astype("float64") / raw + 1e-9))
                    code = np.where((code == 0) & ~((raw > 0) & (many_shares >= 1) & (many_shares * raw >= SMALLEST * want)), 6, code)
            out.code[r, i] = code
            ok = code == 0
            r, k, i, j, get = r[ok], k[ok], i[ok], j[ok], get[ok]
            st[r, k], sg[r, k], cl[r, k], money[r, k] = ORDER, i, j, get
            if s.whole:
                shares[r, k] = many_shares[ok]
            out.slot[r, i], out.want[r, i] = k, want[ok]
            left[r] -= get
        if (left + owed + due < -1e-9 * s.start).any():
            raise AssertionError("주문 금액이 현금보다 큼")
    r, k = np.nonzero((st != FREE) & (st != ORDER))
    out.contrib[r, sg[r, k]] = acc[r, k]
    releases = use.pop("releases")
    out.use = {k: v / (len(days) if k in ("stock", "slots", "empty", "transit", "silent") else 1) for k, v in use.items()}
    with np.errstate(all="ignore"):
        out.use["refill"] = out.use.pop("empty") * len(days) / releases                 # Little's law: mean sessions a slot stays empty
    for k in ("turnover", "costs"):
        out.use[k] = out.use[k] / (len(days) / 252)
    return out


# --------------------------------------------------------------------------- checks of a finished account

def ledger(m: Market, sig: pd.DataFrame, x: Exits, plan: np.ndarray, o: Result, s: Setup, early: bool = False) -> dict:
    """The end equity once more from the list of trades and the interest, and who sat in which slot when."""
    R, n = o.code.shape
    plan = np.broadcast_to(plan, (R, n))
    r, i = np.nonzero(o.code == 1)
    t, j, p, paid = sig["t"].to_numpy()[i], sig["col"].to_numpy()[i], plan[r, i], o.spend[r, i]
    units = paid / (1 + m.cost[t, j].astype("float64") * s.cost) / m.open[t + 1, j].astype("float64")
    at, how = x.at[i, p], x.kind[i, p]
    over = at <= m.s1
    a = np.minimum(at, m.s1)
    c = x.cost[i, p].astype("float64") * s.cost * np.where(early & (p < H), s.rule_cost, 1.0)
    price = np.where(over, np.select([how == SALE, how == EVENT], [m.open[a, j].astype("float64") * (1 - c), m.close[a, j].astype("float64")], m.close[a, j].astype("float64") * s.stale), m.close[m.s1, j].astype("float64"))
    total = s.start + o.interest + np.bincount(r, units * price - paid, R) - o.taxed
    gap = np.abs(total / o.equity[:, -1] - 1).max()
    r, i = np.nonzero(o.slot >= 0)
    t = sig["t"].to_numpy()[i]
    order = np.lexsort((t, o.slot[r, i], r))
    r, k, t, free = r[order], o.slot[r, i][order], t[order], o.release[r, i][order]
    same = (r[1:] == r[:-1]) & (k[1:] == k[:-1])
    return {"end_gap": float(gap), "slot_overlaps": int((same & (t[1:] < free[:-1])).sum()), "highest_slot": int(k.max(initial=-1)) + 1}


# --------------------------------------------------------------------------- signals

def eligibility(panel: Path, group: int, stored: Path | None = None, top: int = 3000, chunk: int = 1000, log=print) -> tuple[dict, dict]:
    """({'pool of the panel', 'known pool'} -> dates x names of the group, checks). The rules of stage_c_study.daily_eligible (raw basis)
    without the panel's rule that a series is never bought on its last two bars, which only a later day can show (G138).
    'known pool': the 20% least liquid are ranked among names that have been in the top 3,000 up to that day, not among every name
    that ever will be. With the old rule put back, the first one must equal the stored list exactly."""
    import tempfile
    from . import screens
    from .crsp import BENCHMARK
    H0 = screens.HYGIENE_DEFAULT
    names = bm.columns_of(panel / "close.parquet")
    dates = bm.read_wide(panel / "close.parquet", [BENCHMARK]).index
    mine = np.array([s != BENCHMARK and bm.group_of(s) == group for s in names])
    keep, since = np.zeros((len(dates), int(mine.sum())), bool), np.full(len(names), NEVER)
    old_rule = np.zeros_like(keep)
    late = 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        thin = np.memmap(Path(tmp) / "thin.dat", "float64", "w+", shape=(len(dates), len(names)))
        for a in range(0, len(names), chunk):
            part = names[a:a + chunk]
            get = lambda f: bm.read_wide(panel / f"{f}.parquet", part)[part]
            close, raw, volume = get("close"), get("extra_raw_close"), get("extra_raw_volume")
            listed, rank = close.notna(), get("extra_cap_rank")
            level = raw.ffill().where(listed)
            money = (raw * volume).fillna(0.0).where(listed)
            year = screens._months(H0["h_history"])
            bad = (listed.astype(float).rolling(year, min_periods=1).sum() < year * 0.9) | (level < H0["h_price"]) | (money.rolling(screens.MONTH, min_periods=screens.MONTH).mean() < H0["h_liquidity"] * 1e6)
            thin[:, a:a + chunk] = (close.pct_change(fill_method=None).abs() / money.replace(0, np.nan)).rolling(63, min_periods=31).mean().to_numpy("float64")
            member = ((rank <= top) & listed).to_numpy()
            since[a:a + chunk] = np.where(member.any(axis=0), member.argmax(axis=0), NEVER)
            m = mine[a:a + chunk]
            at = np.cumsum(mine)[a:a + chunk][m] - 1
            keep[:, at] = member[:, m] & ~bad.to_numpy()[:, m]
            was = pd.read_parquet(panel / "eligible.parquet", columns=part).reindex(index=dates, columns=part, fill_value=False).to_numpy(bool)[:, m]
            old_rule[:, at] = was
            seen, bars = member[:, m], listed.to_numpy()[:, m]
            after = bars[::-1].cumsum(axis=0)[::-1]
            if (was & ~seen).any() or (seen & ~was & (after > 2)).any():
                raise AssertionError("패널의 적격 목록이 '그날 상위 3,000 · 마지막 두 막대 제외'와 다름")
            late += int((seen & ~was).sum())
        out = {k: np.zeros_like(keep) for k in ("pool of the panel", "known pool")}
        for a in range(0, len(dates), 400):
            block = pd.DataFrame(np.array(thin[a:a + 400]))                       # a copy: Windows cannot delete a mapped file
            known = since[None, :] <= np.arange(a, a + len(block))[:, None]
            for k, z in (("pool of the panel", block), ("known pool", block.where(known))):
                worst = (z.rank(axis=1, pct=True) > 1.0 - H0["h_illiquid"] / 100.0).to_numpy()
                out[k][a:a + 400] = keep[a:a + 400] & ~worst[:, mine]
        del thin
    symbols = [s for s, m in zip(names, mine) if m]
    check = {"cells_only_the_two_bar_rule_removed": late}
    if stored is not None:
        have = set(bm.columns_of(stored))
        then = pd.read_parquet(stored, columns=[s for s in symbols if s in have]).reindex(index=dates, columns=symbols, fill_value=False).to_numpy(bool)
        check["cells_different_from_the_stored_list"] = int(((out["pool of the panel"] & old_rule) != then).sum())
        out["stored"] = then
    log(f"  적격 목록: {check}")
    return {k: pd.DataFrame(v, dates, symbols) for k, v in out.items()}, check


def board_of(p: bm.Prices) -> es.Board:
    none = np.full(p.close.shape, np.nan, "float32")
    b = es.Board(p, none, none, *bm.volatility(p))
    b.fwd, b.up, b.dn, b.mean = {}, {}, {}, {}
    return b


def rows(b: es.Board, t: np.ndarray, col: np.ndarray, r60: np.ndarray, group: str) -> pd.DataFrame:
    return pd.DataFrame({"group": group, "t": t, "col": col, "sigma": b.vol[t, col].astype(float), "fifth": b.fifth[t, col].astype(int), "r60": r60[t, col]})


def strong(b: es.Board, s0: int, s1: int) -> tuple[pd.DataFrame, dict]:
    """Signals known at the close of their day; the last one can still be bought at the open of s1."""
    mv = ss.moves(b)
    t, col = np.nonzero(ss.crossings(b, mv))
    keep = (t >= s0) & (t < s1)
    d = rows(b, t[keep], col[keep], mv["r60"], "강세")
    d["weight"] = weights(d)
    return d, mv


def weights(d: pd.DataFrame, slots: int = 20, back: int = 250, cap: float = 0.10) -> np.ndarray:
    """1/σ over its mean among the last `back` signals up to that day, times 1/slots."""
    calm, t = 1 / d["sigma"].to_numpy(), d["t"].to_numpy()
    last = np.searchsorted(t, t, side="right")
    total = np.r_[0, np.cumsum(calm)]
    first = np.maximum(last - back, 0)
    return np.minimum(calm / ((total[last] - total[first]) / (last - first)) / slots, cap)


def ordinary(b: es.Board, r60: np.ndarray, d: pd.DataFrame, per: int = 5) -> pd.DataFrame:
    """Up to `per` eligible names below +50% per strong signal, same day and volatility fifth, no name twice on a day. Drawn before
    anything about the next open is known. root = the strong signal, pos = 0.. within it, of = how many it has."""
    with np.errstate(invalid="ignore"):
        pool = b.signal & (r60 < ss.STRONG)
    rng, out = np.random.default_rng(SEED + 1), []
    for (day, f), g in d.groupby(["t", "fifth"], sort=True):
        names = np.flatnonzero(pool[day] & (b.fifth[day] == f))
        pick = rng.choice(names, min(per * len(g), len(names)), replace=False)
        out.append(pd.DataFrame({"root": g.index.to_numpy()[np.arange(len(pick)) % len(g)], "col": pick, "t": day}))
    e = pd.concat(out).sort_values("root", kind="stable").reset_index(drop=True)
    x = rows(b, e["t"].to_numpy(), e["col"].to_numpy(), r60, "일반").assign(root=e["root"].to_numpy())
    x["pos"], x["of"] = x.groupby("root").cumcount(), x.groupby("root")["root"].transform("size")
    return x


class Chance:
    """The random numbers, the same for every account: which signals a repetition sees and in which order it takes those of a day."""

    def __init__(self, n: int, reps: int = REPS, seed: int = SEED):
        rng = np.random.default_rng(seed)
        self.prio, self.eye, self.which = rng.random((reps, n)), rng.random((reps, n)), rng.random((reps, n))

    def seen(self, share: float) -> np.ndarray:
        return self.eye < share

    def ordinary(self, x: pd.DataFrame, share: float) -> tuple[np.ndarray, np.ndarray]:
        """One of the names drawn for each strong signal the repetition sees: the same number of chances on the same days."""
        root = x["root"].to_numpy()
        mine = np.floor(self.which[:, root] * x["of"].to_numpy()).astype(int) == x["pos"].to_numpy()
        return self.seen(share)[:, root] & mine, self.prio[:, root]


def unrelated(sig: pd.DataFrame, filled: np.ndarray, plan: np.ndarray, who: np.ndarray, reps: int) -> np.ndarray:
    """Planned days of another trade entered > 250 sessions apart (lab/sell_study.far_shuffles), one shuffle per repetition."""
    out = np.broadcast_to(plan, (reps, len(plan))).copy()
    f = np.flatnonzero(filled)
    out[:, f] = plan[f][who[:reps]]
    return out


# --------------------------------------------------------------------------- numbers

class Months:
    def __init__(self, m: Market):
        d = m.dates[m.s0:m.s1 + 1]
        key = np.asarray(d.year * 12 + d.month - 1)
        self.last = np.r_[np.flatnonzero(np.diff(key)), len(key) - 1]
        self.year, self.month = key[self.last] // 12, key[self.last] % 12 + 1
        self.years = len(self.last) / 12
        self.rf = np.add.reduceat(np.log1p(m.rf[m.s0:m.s1 + 1]), np.r_[0, self.last[:-1] + 1])
        self.daily_rf = m.rf[m.s0 + 1:m.s1 + 1]

    def logs(self, equity: np.ndarray, start: float) -> np.ndarray:
        """Monthly log returns, repetitions x months."""
        return np.diff(np.log(np.c_[np.full(len(equity), start), equity[:, self.last]]), axis=1)


def describe(equity: np.ndarray, mo: Months, start: float) -> dict:
    """Per repetition."""
    lr, e = mo.logs(equity, start), equity / start
    r = e[:, 1:] / e[:, :-1] - 1
    over = r - mo.daily_rf
    level = np.exp(np.c_[np.zeros(len(e)), lr.cumsum(axis=1)])
    w = level[:, WINDOW:] / level[:, :-WINDOW] if level.shape[1] > WINDOW else np.full((len(e), 1), np.nan)
    g = lr.sum(axis=1) / mo.years
    with np.errstate(all="ignore"):
        sharpe = over.mean(axis=1) / over.std(axis=1) * np.sqrt(252)
    return {"growth": g, "cagr": np.expm1(g), "multiple": e[:, -1], "mdd": (e / np.maximum.accumulate(e, axis=1) - 1).min(axis=1), "vol": r.std(axis=1) * np.sqrt(252), "sharpe": sharpe,
            "window_median": np.median(w, axis=1), "window_p10": np.quantile(w, .1, axis=1), "window_p90": np.quantile(w, .9, axis=1), "window_double": (w >= 2).mean(axis=1), "window_half": (w <= .5).mean(axis=1), "best_year": yearly(lr, mo).max(axis=1), "worst_year": yearly(lr, mo).min(axis=1)}


def yearly(lr: np.ndarray, mo: Months) -> np.ndarray:
    return np.stack([lr[:, mo.year == y].sum(axis=1) for y in np.unique(mo.year)], axis=1)


def spread(name: str, v: np.ndarray) -> dict:
    v = v[np.isfinite(v)]
    return dict(zip((f"{name}", f"{name}_p5", f"{name}_p95"), np.quantile(v, [.5, .05, .95]))) if len(v) else {}


def draws(M: int, boot: int = BOOT) -> np.ndarray:
    """boot x M: months of circular blocks of 24."""
    at = np.random.default_rng(SEED + 2).integers(0, M, (boot, -(-M // BLOCK)))
    return ((at[:, :, None] + np.arange(BLOCK)) % M).reshape(boot, -1)[:, :M]


def compared(diff: dict, mo: Months, main: tuple = ()) -> pd.DataFrame:
    """diff: name -> repetitions x months of log return differences. Interval of the period: the mean over the repetitions, months drawn
    in blocks of 24; the names in `main` also get one that covers all of them together (largest |t|)."""
    pick = draws(len(mo.last))
    mean = {k: v.mean(axis=0) * 12 for k, v in diff.items()}
    boot = {k: v[pick].mean(axis=1) for k, v in mean.items()}
    se = {k: v.std() for k, v in boot.items()}
    wide = np.quantile(np.max([np.abs(boot[k] - mean[k].mean()) / max(se[k], 1e-12) for k in main], axis=0), .95) if main else np.nan
    early, out = mo.year < 2008, []
    for k, v in mean.items():
        own = diff[k].mean(axis=1) * 12
        r = {"what": k, "diff": v.mean(), "low": np.quantile(boot[k], .025), "high": np.quantile(boot[k], .975), "first_half": mean_of(v[early]), "second_half": mean_of(v[~early]), "without_four_years": mean_of(v[~np.isin(mo.year, REBOUND)]),
             "rep_p5": np.quantile(own, .05), "rep_median": np.median(own), "rep_p95": np.quantile(own, .95), "reps_above": (own > 0).mean()}
        if k in main:
            r |= {"joint_low": v.mean() - wide * se[k], "joint_high": v.mean() + wide * se[k]}
            r["verdict"] = verdict(r)
        out.append(r)
    return pd.DataFrame(out)


def mean_of(v: np.ndarray) -> float:
    return float(v.mean()) if len(v) else np.nan


def verdict(r: dict) -> str:
    signs = [r["first_half"], r["second_half"], r["without_four_years"]]
    return "더 빨리 불어남" if r["joint_low"] > 0 and min(signs) > 0 else "더 느림" if r["joint_high"] < 0 and max(signs) < 0 else "구분 안 됨"


def without_top(o: Result, m: Market, mo: Months, start: float) -> dict:
    """CAGR when the capital of the best trades had earned the bill rate at the same weights (not a new run of the account)."""
    e = np.c_[np.full(len(o.equity), start), o.equity]
    r = e[:, 1:] / e[:, :-1] - 1
    return {top: np.expm1(np.log(np.maximum(1 + r - o.removed[:, :, z], 1e-9)).sum(axis=1) / mo.years) for z, top in enumerate(TOPS)}


def ranks(o: Result) -> np.ndarray:
    """1..10 for the trades with the largest contribution of each repetition, 0 for the others."""
    out, top = np.zeros(o.contrib.shape, "int8"), min(max(TOPS), o.contrib.shape[1])
    best = np.argsort(-np.where(o.code == 1, o.contrib, -np.inf), axis=1)[:, :top]
    np.put_along_axis(out, best, np.arange(1, top + 1, dtype="int8")[None, :].repeat(len(out), axis=0), axis=1)
    return np.where(o.code == 1, out, 0)


# --------------------------------------------------------------------------- one world: all accounts

class World:
    def __init__(self, m: Market, b: es.Board, reps: int = REPS, log=print):
        self.m, self.b, self.log, self.reps = m, b, log, reps
        self.sig, self.mv = strong(b, m.s0, m.s1)
        self.exits, self.plan = Exits(m, self.sig), plans(m, self.sig)
        self.chance, self.mo = Chance(len(self.sig), reps), Months(m)
        self.who, self.near = ss.far_shuffles(self.sig[self.exits.filled].reset_index(drop=True))
        self.other = None
        self.checks = []

    def ordinary(self):
        if self.other is None:
            x = ordinary(self.b, self.mv["r60"], self.sig)
            self.other = x, Exits(self.m, x), plans(self.m, x)
        return self.other

    def account(self, method: str, s: Setup = BASE, kind: str = "재사용", lead: Result | None = None, tops: bool = False) -> Result:
        sig, x, plan = (self.sig, self.exits, self.plan) if not s.ordinary else self.ordinary()
        seen, prio = (self.chance.seen(s.see), self.chance.prio) if not s.ordinary else self.chance.ordinary(sig, s.see)
        p, early = plan[method], METHODS[method][0] != "F"
        if kind == "무관한 날짜":
            p = unrelated(sig, x.filled, p, self.who, self.reps)
        run = lambda rank=None: simulate(self.m, sig, x, p, seen, prio, s, early, lead if kind == "묶어 둔" else None, rank)
        o = run()
        if tops:
            o = replace(o, removed=run(ranks(o)).removed)
        c = ledger(self.m, sig, x, p, o, s, early)
        self.checks.append({"method": method, "kind": kind} | c)
        if c["end_gap"] > 1e-8 or c["slot_overlaps"] or c["highest_slot"] > s.slots:
            raise AssertionError(f"장부가 맞지 않음: {method} {kind} {c}")
        return o

    def basic(self, s: Setup = BASE, tops: bool = False) -> dict:
        out = {("재사용", k): self.account(k, s, tops=tops) for k in METHODS}
        lead = out["재사용", HOLD]
        out |= {("묶어 둔", k): self.account(k, s, "묶어 둔", lead) for k in METHODS if k != HOLD}
        return out | {("무관한 날짜", k): self.account(k, s, "무관한 날짜") for k in FIRST}

    def differences(self, res: dict, start: float) -> dict:
        lr = {k: self.mo.logs(o.equity, start) for k, o in res.items()}
        out = {k: lr["재사용", k] - lr["재사용", HOLD] for k in METHODS if k != HOLD}
        for k in METHODS:
            if ("묶어 둔", k) in lr:
                out[f"① {k}"], out[f"② {k}"] = lr["묶어 둔", k] - lr["재사용", HOLD], lr["재사용", k] - lr["묶어 둔", k]
                if np.abs(out[f"① {k}"] + out[f"② {k}"] - out[k]).max() > 1e-9:
                    raise AssertionError("①+②가 전체 차이와 다름")
            if ("무관한 날짜", k) in lr:
                out[f"③ {k}"] = lr["재사용", k] - lr["무관한 날짜", k]
                out[f"{k} − F 120일"] = lr["재사용", k] - lr["재사용", "F 120일"]
        return out


# --------------------------------------------------------------------------- CRSP

def bills(dates: pd.DatetimeIndex, folder: Path) -> np.ndarray:
    """Daily return of 1-3 month Treasury bills: BIL where it exists, before that the 13-week rate / 252 (lab/data.cash_from_closes)."""
    from .data import cash_from_closes, normalize_dates
    def close(f):
        x = pd.read_csv(folder / f)
        return pd.Series(x["close"].to_numpy(float), index=normalize_dates(x["date"])).sort_index()
    bil, irx = close("BIL.csv.gz"), close("_IRX.csv.gz")
    if irx.index[0] > pd.Timestamp("1993-12-31") or bil.index[-1] < pd.Timestamp(END):
        raise AssertionError(f"국채 수익률 자료가 계좌 기간을 덮지 못함: {irx.index[0].date()} – {bil.index[-1].date()}")
    return cash_from_closes(dates, bil, irx).to_numpy()


def costs(rank: np.ndarray, year: np.ndarray) -> np.ndarray:
    """One-way cost of lab/edge_confirm.one_way by the last known market-value rank."""
    cap, out = pd.DataFrame(rank).ffill().to_numpy(), np.empty(rank.shape, "float32")
    for a in range(0, len(cap), 500):
        c = cap[a:a + 500]
        out[a:a + 500] = ec.one_way(pd.DataFrame({"cap": c.ravel(), "y": np.repeat(year[a:a + 500], c.shape[1])})).reshape(c.shape)
    return out


def events(p: bm.Prices, normal: np.ndarray, table: pd.DataFrame) -> np.ndarray:
    """Session of the corrected delisting bar per name. It must be the last close of the series and nobody can trade on it."""
    out, where = np.full(len(p.symbols), NEVER), {s: j for j, s in enumerate(p.symbols)}
    for x in table[table["how"].isin(["normal", "replace", "add"])].itertuples():
        j, at = where.get(str(x.symbol)), x.at + 1
        if j is None or at >= len(p.dates):
            continue
        if not np.isfinite(p.close[at, j]) or np.isfinite(p.close[at + 1:, j]).any() or normal[at:, j].any():
            raise AssertionError("상장폐지 막대가 마지막 값이 아니거나 거래가 있음")
        out[j] = at
    return out


def crsp_world(panel: Path, stored: Path, fix: Path, rates: Path, reps: int = REPS, log=print) -> tuple[World, pd.DataFrame, dict, np.ndarray]:
    from . import sell_fix_study as fx
    table = pd.read_parquet(fix)
    p = fx.corrected(fx.load(panel, stored), table, "standard")
    lists, check = eligibility(panel, 0, stored, log=log)
    if check["cells_different_from_the_stored_list"]:
        raise AssertionError(f"적격 목록을 다시 만든 것이 저장된 것과 다름: {check}")
    s0, s1 = int(np.searchsorted(p.dates, pd.Timestamp(bm.START))), int(np.searchsorted(p.dates, pd.Timestamp(END), side="right")) - 1
    found, T = {}, len(p.dates)
    for name in ("stored", "pool of the panel", "known pool"):
        p.eligible = lists[name][list(p.symbols)].to_numpy(bool)
        b = board_of(p)
        found[name] = np.argwhere(ss.crossings(b, ss.moves(b)))
        log(f"  신호 ({name}): {len(found[name]):,}")
    key = lambda a: set(map(tuple, a.tolist()))
    old, mid, new = (found[k] for k in ("stored", "pool of the panel", "known pool"))
    room = old[old[:, 0] + ss.NEED <= T - 1]
    c10 = room[b.normal[room[:, 0] + 1, room[:, 1]]]
    inside = new[(new[:, 0] >= s0) & (new[:, 0] < s1)]
    ok = b.normal[inside[:, 0] + 1, inside[:, 1]]
    k10, k12, all12 = key(c10), key(inside[ok]), key(inside)
    traded = b.normal[inside[:, 0], inside[:, 1]]
    funnel = pd.DataFrame([("C-10: 첫 돌파 신호", len(old)), ("C-10: 진입 뒤 270거래일이 2023년 안에 없어 뺀 것", len(old) - len(room)), ("C-10: 다음 날 정상 시가가 없어 뺀 것", len(room) - len(c10)), ("C-10: 진입", len(c10)),
                           ("마지막 두 막대 규칙을 뺀 뒤의 첫 돌파 신호", len(mid)), ("  위에서 새로 생긴 신호", len(key(mid) - key(old))), ("  위에서 없어진 신호", len(key(old) - key(mid))),
                           ("비유동성 순위도 그날까지 알려진 종목 안에서 매긴 뒤의 신호", len(new)), ("  위에서 새로 생긴 신호", len(key(new) - key(mid))), ("  위에서 없어진 신호", len(key(mid) - key(new))),
                           ("C-12: 계좌 기간 안의 매수 후보", len(inside)), ("  그중 신호일에 거래가 없던 것", int((~traded).sum())), ("C-12: 다음 날 정상 시가가 없어 실패", int((~ok).sum())), ("C-12: 살 수 있었던 신호", int(ok.sum())),
                           ("C-10의 진입과 같은 것", len(k10 & k12)), ("C-12에만 있는 것", len(k12 - k10)), ("C-10에만 있는 것", len(k10 - k12)), ("  그중 계좌 기간이 끝난 뒤의 신호", sum(t >= s1 for t, _ in k10 - k12)),
                           ("  그중 C-12에서는 실패한 것", len((k10 - k12) & all12))], columns=["what", "n"])
    if (len(old), len(old) - len(room), len(room) - len(c10), len(c10)) != (4411, 156, 3, 4252):
        raise AssertionError(f"C-10의 신호 수가 재현되지 않음: {funnel.head(4)['n'].tolist()}")
    raw, year = bm.read_wide(panel / "extra_raw_close.parquet", list(p.symbols))[list(p.symbols)].to_numpy("float32"), np.asarray(p.dates.year)
    with np.errstate(all="ignore"):
        ratio = pd.DataFrame(raw / b.c)
    ratio = ratio.where(np.isfinite(ratio) & (ratio > 0)).ffill().to_numpy("float32")
    m = Market(p.dates, p.open, b.c, p.volume, np.isfinite(p.close), b.normal, events(p, b.normal, table), bills(p.dates, rates), costs(p.cap_rank, year), s0, s1, b.c * ratio, ec.money_of(panel, p))
    log(f"  계좌 기간 {m.dates[s0].date()} – {m.dates[s1].date()}, 국채 연평균 {np.log1p(m.rf[s0:s1 + 1]).mean() * 252:.2%}")
    return World(m, b, reps, log), funnel, check, p.spy


# --------------------------------------------------------------------------- tables

def trade_net(m: Market, sig: pd.DataFrame, x: Exits, plan: np.ndarray, s: Setup = BASE, early: bool = False) -> np.ndarray:
    """Net return of one trade on its own, nan when it could not be bought."""
    n = np.arange(len(sig))
    t, j, at, how = sig["t"].to_numpy(), sig["col"].to_numpy(), x.at[n, plan], x.kind[n, plan]
    a = np.minimum(at, len(m.dates) - 1)
    c = x.cost[n, plan].astype(float) * s.cost * np.where(early & (plan < H), s.rule_cost, 1)
    close, open_ = m.close[a, j].astype(float), m.open[a, j].astype(float)
    out = np.where(at == NEVER, close, np.select([how == SALE, how == EVENT], [open_ * (1 - c), close], close * s.stale))
    with np.errstate(all="ignore"):
        return np.where(x.filled, out / (m.open[t + 1, j].astype(float) * (1 + m.cost[t, j].astype(float) * s.cost)) - 1, np.nan)


def table_ends(w: World) -> pd.DataFrame:
    """What happens to every signal that can be bought, by method; no account."""
    m, x, f, out = w.m, w.exits, np.flatnonzero(w.exits.filled), []
    for k, plan in w.plan.items():
        p = plan[f]
        at, how, wait, net = x.at[f, p], x.kind[f, p], x.waited[f, p], trade_net(m, w.sig, x, plan)[f]
        out.append({"method": k, "n": len(f), "rule_fired": int((p < H).sum()) if METHODS[k][0] != "F" else 0, "planned_day": p.mean(), "sold_next_open": int(((how == SALE) & ~wait & (at < NEVER)).sum()), "sold_later": int(wait.sum()), "delisted": int((how == EVENT).sum()),
                    "silent_no_record": int((how == SILENT).sum()), "after_the_last_day": int((at > m.s1).sum()), "sessions_held": (np.minimum(at, len(m.dates) - 1) - w.sig["t"].to_numpy()[f] - 1).mean(), "net_mean": net.mean(), "net_median": np.median(net), "net_win": (net > 0).mean()})
    return pd.DataFrame(out)


def row_of(w: World, o: Result, s: Setup, method: str, kind: str) -> dict:
    sig, x, plan = (w.sig, w.exits, w.plan) if not s.ordinary else w.ordinary()
    r = {}
    for k, v in describe(o.equity, w.mo, s.start).items():
        r |= spread(k, v)
    for k, v in o.use.items():
        r |= {k: float(np.nanmean(v))}
    r["silent_max"] = float(o.use["silent_max"].max())
    r["trades"] = (o.code == 1).sum(axis=1).mean()
    seen = (o.code > 0).sum() if kind != "묶어 둔" else np.nan
    r |= {"seen_bought": (o.code == 1).sum() / seen} | {f"code_{c}": (o.code == c).sum(axis=1).mean() for c in CODES}
    with np.errstate(all="ignore"):
        got = o.spend / o.want
    r |= {"paid_of_target": float(np.nanmean(got)), "orders_below_target": float(np.nanmean(np.where(np.isfinite(got), got < .99, np.nan))), "tax_paid": float(o.taxed.mean() / s.start)}
    if not s.ordinary:
        hold, own = (trade_net(w.m, sig, x, plan[k], s, METHODS[k][0] != "F") for k in (HOLD, method))
        f = np.flatnonzero(x.filled)
        best = np.zeros(len(sig), bool)
        best[f] = ss.extremes(hold[f], np.ones(len(f)))[0]
        got = (o.code == 1)[:, best]
        r |= {"winners": int(best.sum()), "winners_bought": got.sum(axis=1).mean(), "winners_seen_bought": got.sum() / max(w.chance.seen(s.see)[:, best].sum(), 1)}
        if kind != "무관한 날짜":
            r["winners_gain_kept"] = (got * own[best]).sum() / (got * hold[best]).sum()
    if o.removed is not None:
        r |= {f"cagr_without_top{t}": float(np.median(v)) for t, v in without_top(o, w.m, w.mo, s.start).items()}
    return r


def table_trades(w: World, res: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Net return per trade as the accounts bought them (every purchase of every repetition counts once), closed by the last day."""
    lines, bars = [], []
    for k in METHODS:
        plan = w.plan[k]
        net, n = trade_net(w.m, w.sig, w.exits, plan, BASE, METHODS[k][0] != "F"), (res["재사용", k].code == 1).sum(axis=0).astype(float)
        n[w.exits.at[np.arange(len(plan)), plan] > w.m.s1] = 0
        g = n > 0
        x, c = net[g], n[g]
        up = x > 0
        lines.append({"method": k, "purchases": c.sum() / w.reps, "mean": np.average(x, weights=c), **dict(zip(("p5", "p25", "median", "p75", "p95"), ss.quantiles(x, c))), "win": c[up].sum() / c.sum(), "payoff": np.average(x[up], weights=c[up]) / -np.average(x[~up], weights=c[~up]),
                      "le_20": c[x <= -.2].sum() / c.sum(), "ge_50": c[x >= .5].sum() / c.sum(), "ge_100": c[x >= 1].sum() / c.sum()})
        h = np.histogram(np.minimum(x, 2.05), np.r_[np.arange(-1, 2.01, .1), 2.1], weights=c)[0] / c.sum()
        bars += [{"method": k, "low": round(-1 + .1 * z, 1), "share": v} for z, v in enumerate(h)]
    return pd.DataFrame(lines), pd.DataFrame(bars)


def reference(m: Market, spy: np.ndarray) -> dict:
    s = slice(m.s0, m.s1 + 1)
    return {"SPY 보유": (spy[s] / spy[m.s0])[None, :], "단기국채": np.cumprod(np.r_[1, 1 + m.rf[m.s0 + 1:m.s1 + 1]])[None, :]}


def everything(w: World, spy: np.ndarray | None = None, variants: dict = VARIANTS, recovery: dict = RECOVERY) -> dict:
    out, acc, com = {}, [], []
    log, mo = w.log, w.mo
    res = w.basic(tops=True)
    log("  기본 12개 계좌")
    diff = w.differences(res, BASE.start)
    com.append(compared(diff, mo, FIRST).assign(setting="기본"))
    acc += [{"setting": "기본", "kind": kind, "method": k} | row_of(w, o, BASE, k, kind) for (kind, k), o in res.items()]
    lr = {f"{kind} | {k}": mo.logs(o.equity, 1.0) for (kind, k), o in res.items()}
    if spy is not None:
        for k, e in reference(w.m, spy).items():
            lr[k] = mo.logs(e, 1.0)
            acc.append({"setting": "참고선", "kind": "", "method": k} | {n: float(v[0]) for n, v in describe(e, mo, 1.0).items()})
    out["years"] = pd.DataFrame({k: yearly(v, mo).mean(axis=0) for k, v in lr.items()}, index=pd.Index(np.unique(mo.year), name="year")).reset_index()
    out["months"] = pd.DataFrame({"year": mo.year, "month": mo.month} | {k: v.mean(axis=0) for k, v in lr.items()})
    q = (.05, .25, .5, .75, .95)
    out["bands"] = pd.concat([pd.DataFrame(np.quantile(np.exp(v.cumsum(axis=1)), q, axis=0).T, columns=[f"p{int(z * 100)}" for z in q]).assign(account=k, year=mo.year, month=mo.month) for k, v in lr.items()])
    out["reps"] = pd.concat([pd.DataFrame({"kind": kind, "method": k, "rep": np.arange(w.reps)} | {n: v for n, v in describe(o.equity, mo, 1.0).items() if n in ("growth", "mdd", "sharpe", "multiple")}) for (kind, k), o in res.items()])
    level = {k: np.exp(np.c_[np.zeros(len(v)), v.cumsum(axis=1)]) for k, v in lr.items() if not k.startswith(("묶", "무"))}
    grid = np.arange(1, 100) / 100
    out["windows"] = pd.DataFrame({"q": grid} | {k: np.quantile(v[:, WINDOW:] / v[:, :-WINDOW], grid) for k, v in level.items()})
    out["trades"], out["trade_hist"] = table_trades(w, res)
    out["ends"] = table_ends(w)
    hold = {k: o for k, o in res.items() if k[0] == "재사용"}
    del res
    for part, group in (("보조", {k: v for k, v in variants.items() if k != "기본"}), ("회수 가정", recovery)):
        for name, s in group.items():
            own = {k: w.account(k, s) for k in METHODS}
            log(f"  {part}: {name}")
            acc += [{"setting": name, "kind": "재사용", "method": k} | row_of(w, o, s, k, "재사용") for k, o in own.items()]
            lr = {k: mo.logs(o.equity, s.start) for k, o in own.items()}
            com.append(compared({k: lr[k] - lr[HOLD] for k in METHODS if k != HOLD}, mo).assign(setting=name))
            if part == "회수 가정":
                com.append(compared({f"{k}: 기본 설정과의 차이": lr[k] - mo.logs(hold["재사용", k].equity, 1.0) for k in METHODS}, mo).assign(setting=name))
            if s.whole:
                out["small"] = pd.DataFrame([{"method": k} | sizes(w, o, k) for k, o in own.items()])
    out["accounts"], out["compare"], out["checks"] = pd.DataFrame(acc), pd.concat(com), pd.DataFrame(w.checks)
    return out


def sizes(w: World, o: Result, method: str) -> dict:
    """The small account: how large its orders are beside the 20-session mean dollar volume of the day of the decision."""
    r, i = np.nonzero(o.code == 1)
    m, x, p = w.m, w.exits, w.plan[method][i]
    t, j = w.sig["t"].to_numpy()[i], w.sig["col"].to_numpy()[i]
    at, sale = x.at[i, p], (x.kind[i, p] == SALE) & (x.at[i, p] <= m.s1)
    gross = o.spend[r, i] / (1 + m.cost[t, j].astype(float)) / m.open[t + 1, j].astype(float) * m.open[np.minimum(at, m.s1), j].astype(float)
    with np.errstate(all="ignore"):
        out = gross[sale] / m.adv[x.day[i, p], j][sale]
    return {"buys": len(r) / w.reps, "mean_buy_dollars": o.spend[r, i].mean(), "sales_above_1pct_of_volume": float((out > .01).mean()), "largest_sale_share_of_volume": float(np.nanmax(out)), "raw_price_median": float(np.median(m.raw[t, j]))}


# --------------------------------------------------------------------------- run

def save(tables: dict, public: Path) -> None:
    public.mkdir(parents=True, exist_ok=True)
    for k, x in tables.items():
        x.to_csv(public / f"{k}.csv", index=False, float_format="%.6g")


def run(panel: Path, eligible: Path, fix: Path, rates: Path, out: Path, code: str, check_only: bool = False, log=print) -> None:
    public, private, t0 = out / "public", out / "private", time.time()
    if (public / "DONE").exists() or (public / "accounts.csv").exists():
        raise SystemExit(f"이미 실행한 결과가 있습니다: {public}")
    say = lambda what: log(f"[{time.time() - t0:5.0f}초, {a8.peak_mb() or 0:,.0f} MB] {what}")
    say("자료 읽기")
    w, funnel, check, spy = crsp_world(panel, eligible, fix, rates, log=say)
    if check_only:
        say(f"자료와 신호만 확인하고 끝냄 (계좌는 계산하지 않음)\n{funnel.to_string(index=False)}\n상장폐지 막대가 있는 종목 {(w.m.event < NEVER).sum()}, 살 수 있는 신호 {w.exits.filled.sum()}, SPY 연평균 {(spy[w.m.s1] / spy[w.m.s0]) ** (1 / w.mo.years) - 1:.2%}")
        return
    save({"funnel": funnel}, public)
    tables = everything(w, spy)
    save(tables, public)
    private.mkdir(parents=True, exist_ok=True)
    w.sig.assign(symbol=w.b.p.symbols[w.sig["col"]], filled=w.exits.filled, **{f"plan {k}": v for k, v in w.plan.items()}).to_parquet(private / "signals.parquet")
    try:
        from .capital_figures import write_figures
        write_figures(public, public / "figures")
    except ImportError as e:                                   # the tables are complete without the pictures
        say(f"그림은 건너뜀: {e}")
    meta = {"task": "C-12", "source": "CRSP panel_daily3000, corrected delisting bars, policy 'standard'", "sample": "group 0 of 10", "from": str(w.m.dates[w.m.s0].date()), "to": str(w.m.dates[w.m.s1].date()), "code": code, "settings": "docs/research/lab/2026-12-28_capital_01_settings.md",
            "repetitions": REPS, "accounts": len(w.checks), "signals": len(w.sig), "signals_filled": int(w.exits.filled.sum()), "eligibility_check": check, "largest_ledger_gap": max(c["end_gap"] for c in w.checks), "donors_inside_250_sessions": w.near, "seed": SEED, "won_per_dollar": KRW,
            "holdout_2024_used": False, "other_groups_used": False, "seconds": round(time.time() - t0, 1), "peak_memory_mb": a8.peak_mb(), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (public / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (public / "DONE").write_text(meta["finished"] + "\n", encoding="utf-8")
    say(f"끝: {public}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="계좌 단위 자본 활용 (C-12)")
    for k in ("panel", "eligible", "fix", "rates", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--code", default="")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    run(a.panel, a.eligible, a.fix, a.rates, a.out, a.code, a.check)


if __name__ == "__main__":
    main()
