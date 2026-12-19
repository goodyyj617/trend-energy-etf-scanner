"""H-D follow-up (DECISIONS 103): the fixed-slot ledger and the 'keep the pair' matching. Pure functions on arrays.

The account of an investor who keeps L dollars in every stock of the month (docs/research/lab/2026-12-18_hd_followup_design.md):

  order      = L − holding at the trade day's open (buy or trim), everything for a stock that left the list
  shares     whole shares at the day's raw price (raw open = adjusted open × raw close ÷ adjusted close); a full
             exit sells the whole holding, fraction included
  fills      none without an open or on a day without volume; at most floor(p × ADV21 of the day before ÷ raw open)
  remainder  what is left of an exit is sold every following day under the same cap
  fees       on top of the trade, never inside the share count, so the fills do not depend on the cost level
  flows      after the month's trades the cash is set to Σ max(L − holding, 0) over the slots (a slot without a
             stock holds L); F = R + buys + fees − sells − cash before. A remainder sold inside the month is
             withdrawn net of its fee the same day. A month without slots has no flow: everything is sold and the
             cash stays (fees then come out of the cash)
  return     flow day: (1 + r) = (P ÷ value of the day before) × (close value ÷ (P + F)), P = value at the open
             before the trades; other days: close value ÷ close value of the day before. A day after a value of 0
             earns the cash return on the first leg; P + F = 0 gives 1 on the second
  cash       earns the day's cash return once, on the balance of the close before

Holdings are kept in adjusted units (value ÷ adjusted price), which a split does not change; a fill is recorded as
a share of the order it belongs to. One simulation serves every cost multiple: the values at cost 0 and the fees
(this year's and last year's table) are stored separately and `growth` puts them together.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-9
REASONS = ("exit", "catchup", "entry", "trim")  # the one cost reason of a fill, in this priority (G79)


def new_stats() -> dict:
    keys = ("W", "W0", "W1", "W_noopen", "W_novol", "W_cut", "late", "want", "whole", "ended_n", "rem_days", "rem_sum",
            "rem_max", "deposit", "withdraw", "cash_sum", "gross", "trades", "zero_months", "stuck_funded") + \
        tuple(f"fee_{r}" for r in REASONS) + tuple(f"val_{r}" for r in REASONS)
    return {k: 0.0 for k in keys}


def _n0(x, nan: float = 0.0) -> np.ndarray:
    """np.nan_to_num for a float array, value for value and in the same dtype (NaN → `nan`, ±inf → ±the dtype's
    largest number), without its overhead."""
    x = np.asarray(x)
    if x.dtype.kind != "f":
        return np.nan_to_num(x, nan=nan)
    big = np.finfo(x.dtype).max
    return np.clip(np.where(x != x, x.dtype.type(nan), x), -big, big)


def _in_sorted(x: np.ndarray, s: np.ndarray) -> np.ndarray:
    """np.isin(x, s) for an ascending `s` without repeats."""
    if len(s) == 0:
        return np.zeros(len(x), bool)
    i = np.minimum(np.searchsorted(s, x), len(s) - 1)
    return s[i] == x


def l_account(hold: list[np.ndarray], n_slots: list[int], trade: np.ndarray, end_row: int, A: dict, L: float,
              p: float | None = None, whole: bool = True) -> dict:
    """One account. hold[k]: the columns that have a slot in month k (ascending); n_slots[k]: the month's slots
    (those without a stock hold L in cash); trade: the trade rows. A: open (adjusted, NaN = none), ffc (last known
    adjusted close), traded (raw volume > 0), f (raw ÷ adjusted price, carried forward), adv (ADV21 in dollars as
    of each row's close), cost, cost_lag (one-way rates), cash (daily return), last (last bar of each column in the
    whole panel, in these rows). p None = no participation cap; whole False = fractional shares.
    Returns the daily series of `growth` and the counters."""
    opn, ffc, trd, f, adv, cost, lag, rc, last = (A[k] for k in ("open", "ffc", "traded", "f", "adv", "cost", "cost_lag", "cash", "last"))
    r0 = int(trade[0])
    n = end_row - r0
    V, P, F0, flow = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n, bool)
    Cf, Do, Dc = np.zeros((2, n)), np.zeros((2, n)), np.zeros((2, n))
    st = new_stats()
    u = np.zeros(0, int)
    sh = np.zeros(0)  # adjusted units
    rem = np.zeros(0, bool)  # left the list, still being sold
    oW = np.zeros(0)  # value of the live exit order (0 = none or past its deadline)
    oQ = np.zeros(0)  # units of that order
    cash, D = 0.0, np.zeros(2)  # D: fees owed by the cash in a month without slots (this year's / last year's table)
    slots_now = 0
    prev_slot = np.zeros(0, int)

    def ended(d: int) -> None:
        nonlocal cash, sh, rem, oQ, oW
        g = (last[u] < d) & (sh > 0)
        if g.any():
            cash += float((sh[g] * ffc[d - 1, u[g]]).sum())
            st["ended_n"] += int(g.sum())
            sh = np.where(g, 0.0, sh)
            rem = rem & ~g
            oQ, oW = np.where(g, 0.0, oQ), np.where(g, 0.0, oW)

    def cap_of(d: int, cols: np.ndarray, raw_price: np.ndarray) -> np.ndarray:
        if p is None:
            return np.full(len(cols), np.inf)
        with np.errstate(all="ignore"):
            c = np.floor(p * _n0(adv[d - 1, cols].astype(float)) / raw_price + 1e-9)
        return np.where(np.isfinite(c), c, 0.0)

    def value(d: int) -> None:
        held = sh > 0
        V[d - r0] = float((sh[held] * ffc[d, u[held]]).sum()) + cash
        Dc[:, d - r0] = D
        st["cash_sum"] += cash / V[d - r0] if V[d - r0] > EPS else 0.0
        if rem.any():
            rv = float((sh[rem] * ffc[d, u[rem]]).sum())
            if rv > 0 and V[d - r0] > EPS:
                st["rem_days"] += 1
                st["rem_sum"] += rv / V[d - r0]
                st["rem_max"] = max(st["rem_max"], rv / V[d - r0])

    for k, b in enumerate(trade):
        b = int(b)
        e = int(trade[k + 1]) if k + 1 < len(trade) else end_row
        # ---- the month's trade day
        ended(b)
        cash *= 1.0 + rc[b]
        D = D * (1.0 + rc[b])
        hk = np.asarray(hold[k], int)
        nu = np.union1d(u, hk).astype(int)
        pos = np.searchsorted(nu, u)
        z = lambda x, dt=float: (lambda o: (o.__setitem__(pos, x), o)[1])(np.zeros(len(nu), dt))  # noqa: E731
        u, sh, rem, oW, oQ = nu, z(sh), z(rem, bool), z(oW), z(oQ)
        w = _in_sorted(u, hk)
        op = opn[b, u].astype(float)
        okp = np.isfinite(op) & (op > 0)
        pv = _n0(np.where(okp, op, ffc[b - 1, u]))  # valuation and sizing price (adjusted)
        fr = _n0(np.where(okp, f[b, u], f[b - 1, u]).astype(float), nan=1.0)
        fr = np.where(fr > 0, fr, 1.0)
        rp = pv * fr  # raw price: the open, or the signal day's close when there is no open
        p0 = _n0(ffc[b - 1, u] * np.where(_n0(f[b - 1, u]) > 0, _n0(f[b - 1, u]), 1.0))
        hv = sh * pv
        ppre = float(hv.sum()) + cash
        has = okp & trd[b, u]
        want = np.where(w, L - hv, 0.0)
        buy, trim, ext = w & (want > 0), w & (want < 0), ~w & (sh > 0)
        bt = buy | trim
        with np.errstate(all="ignore"):
            n_raw = np.where(bt & (rp > 0), np.abs(want) / np.where(rp > 0, rp, 1.0), 0.0)
            if whole:
                n_raw = np.floor(n_raw + 1e-9)
            q_raw = np.where(ext & (rp > 0), hv / np.where(rp > 0, rp, 1.0), 0.0)
        order = np.where(ext, q_raw, n_raw)
        fill = np.where(has, np.minimum(order, cap_of(b, u, np.where(rp > 0, rp, 1.0))), 0.0)
        dollars = fill * rp
        units = np.where(pv > 0, dollars / np.where(pv > 0, pv, 1.0), 0.0)
        full = ext & (fill >= order) & (order > 0)
        sh_before = sh
        sh = np.where(full, 0.0, np.maximum(sh + np.where(buy, units, -units), 0.0))
        fee = np.vstack([dollars * _n0(cost[b, u].astype(float)), dollars * _n0(lag[b, u].astype(float))])
        # orders of this month-end (a remainder that was not picked again keeps its old order)
        newo = (bt & (order > 0)) | (ext & ~rem)
        W = order * p0
        with np.errstate(all="ignore"):
            phi = np.where(order > 0, fill / np.where(order > 0, order, 1.0), 0.0)
        st["W"] += float(W[newo].sum())
        st["W0"] += float((W * phi)[newo].sum())
        st["W1"] += float((W * phi)[newo].sum())
        un = W * (1.0 - phi)
        st["W_noopen"] += float(un[newo & ~okp].sum())
        st["W_novol"] += float(un[newo & okp & ~has].sum())
        st["W_cut"] += float(un[newo & has].sum())
        st["late"] += float(dollars[ext & rem].sum())
        st["want"] += float(np.abs(want)[bt].sum())
        st["whole"] += float((n_raw * rp)[bt].sum())
        oW = np.where(ext & ~rem, W, 0.0)  # every older order is past its deadline now
        oQ = np.where(ext & ~rem, sh_before, 0.0)
        was = _in_sorted(u, prev_slot)
        for name, m in (("exit", ext), ("catchup", buy & was), ("entry", buy & ~was), ("trim", trim)):
            st[f"fee_{name}"] += float(fee[0][m].sum())
            st[f"val_{name}"] += float(dollars[m].sum())
        rem = ~w & (sh > 0)
        R = float(np.maximum(L - sh[w] * pv[w], 0.0).sum()) + (int(n_slots[k]) - len(hk)) * L
        buys, sells = float(dollars[buy].sum()), float(dollars[~buy].sum())
        i = b - r0
        flow[i], P[i], Do[:, i] = True, ppre, D
        if int(n_slots[k]) == 0:  # no slots: sell, keep the cash, the fees come out of it
            cash += sells
            D = D + fee.sum(1)
            st["zero_months"] += 1
        else:
            F0[i] = R + buys - sells - cash
            Cf[:, i] = fee.sum(1) + D
            D = np.zeros(2)
            cash = R
            st["deposit" if F0[i] > 0 else "withdraw"] += abs(F0[i])
            if rem.any():
                st["stuck_funded"] += float((sh[rem] * pv[rem]).sum())
        base = ppre + F0[i]
        if base > EPS:
            st["gross"] += float(dollars.sum()) / base
        st["trades"] += 1
        slots_now, prev_slot = int(n_slots[k]), hk
        value(b)
        # ---- the days until the next trade day
        d = b + 1
        while d < e:
            held = sh > 0
            nxt = int(last[u[held]].min()) + 1 if held.any() else e
            if not rem.any() and nxt >= d + 1:  # nothing happens until the next ending or the month's end
                d1 = min(e, max(nxt, d + 1))
                g = np.cumprod(1.0 + rc[d:d1])
                cp = cash * g
                v = (ffc[d:d1, u[held]].astype(float) @ sh[held] if held.any() else 0.0) + cp
                V[d - r0:d1 - r0] = v
                Dc[:, d - r0:d1 - r0] = D[:, None] * g[None, :]
                with np.errstate(all="ignore"):
                    st["cash_sum"] += float(np.where(v > EPS, cp / np.where(v > EPS, v, 1.0), 0.0).sum())
                cash, D = float(cp[-1]), D * g[-1]
                d = d1
                continue
            ended(d)
            cash *= 1.0 + rc[d]
            D = D * (1.0 + rc[d])
            s = rem & (sh > 0)
            if s.any():
                od = opn[d, u].astype(float)
                okd = np.isfinite(od) & (od > 0)
                pd_ = _n0(np.where(okd, od, ffc[d - 1, u]))
                can = s & okd & trd[d, u]
                if can.any():
                    ppre = float((sh * pd_).sum()) + cash
                    fd = _n0(f[d, u].astype(float), nan=1.0)
                    rpd = pd_ * np.where(fd > 0, fd, 1.0)
                    with np.errstate(all="ignore"):
                        q = np.where(can, sh * pd_ / np.where(rpd > 0, rpd, 1.0), 0.0)
                    fl = np.where(can, np.minimum(q, cap_of(d, u, np.where(rpd > 0, rpd, 1.0))), 0.0)
                    dl = fl * rpd
                    un_ = np.where(pd_ > 0, dl / np.where(pd_ > 0, pd_, 1.0), 0.0)
                    done = can & (fl >= q)
                    live = oQ > 0
                    with np.errstate(all="ignore"):
                        st["W1"] += float((oW * un_ / np.where(live, oQ, 1.0))[live].sum())
                    st["late"] += float(dl[~live].sum())
                    sh = np.where(done, 0.0, np.maximum(sh - un_, 0.0))
                    fe = np.array([float((dl * _n0(cost[d, u].astype(float))).sum()),
                                   float((dl * _n0(lag[d, u].astype(float))).sum())])
                    st["fee_exit"] += fe[0]
                    st["val_exit"] += float(dl.sum())
                    S = float(dl.sum())
                    i = d - r0
                    if S > 0:
                        flow[i], P[i], Do[:, i] = True, ppre, D
                        if slots_now > 0:  # withdrawn net of the fee, the slot cash is untouched
                            F0[i] = -S
                            Cf[:, i] = fe
                            st["withdraw"] += S
                        else:
                            cash += S
                            D = D + fe
                        if ppre + F0[i] > EPS:
                            st["gross"] += S / max(ppre, EPS)
                rem = rem & (sh > 0)
            value(d)
            d += 1
        keep = sh > 0
        u, sh, rem, oW, oQ = u[keep], sh[keep], rem[keep], oW[keep], oQ[keep]
    st["days"] = float(n)
    return {"V": V, "P": P, "F0": F0, "flow": flow, "Cf": Cf, "Do": Do, "Dc": Dc, "stats": st}


def growth(S: dict, cash_ret: np.ndarray, mult: float = 1.0, lagged: bool = False) -> np.ndarray:
    """Daily (1 + r) of an `l_account` result at a cost multiple (lagged: last year's cost table).
    cash_ret: the daily cash return of the same days."""
    j = 1 if lagged else 0
    Vm = S["V"] - mult * S["Dc"][j]
    prev = np.r_[0.0, Vm[:-1]]
    live = prev > EPS
    with np.errstate(all="ignore"):
        g = np.where(live, Vm / np.where(live, prev, 1.0), 1.0 + cash_ret)
        Pm = S["P"] - mult * S["Do"][j]
        base = Pm + S["F0"] + mult * S["Cf"][j]
        a = np.where(live, Pm / np.where(live, prev, 1.0), 1.0 + cash_ret)
        b = np.where(base > EPS, Vm / np.where(base > EPS, base, 1.0), 1.0)
    return np.where(S["flow"], a * b, g)


def metrics_g(G: np.ndarray, month_end: np.ndarray, cash_m: np.ndarray, bench_m: np.ndarray, days_per_year: float = 252.0) -> dict:
    """The registered metrics (hd_core.metrics) from daily growth factors (rows = accounts). The monthly returns
    are the product of the month's daily factors, so that they exist after a total loss (G89); the index stays 0."""
    G = np.atleast_2d(G)
    idx = np.cumprod(G, axis=1)
    years = G.shape[1] / days_per_year
    cagr = idx[:, -1] ** (1.0 / years) - 1.0
    full = np.concatenate([np.ones((G.shape[0], 1)), idx], axis=1)
    peak = np.maximum.accumulate(full, axis=1)
    with np.errstate(all="ignore"):
        mdd = np.where(peak > 0, full / np.where(peak > 0, peak, 1.0) - 1.0, 0.0).min(1)
    starts = np.r_[0, month_end[:-1] + 1]
    mr = np.multiply.reduceat(G, starts, axis=1) - 1.0
    ex = mr - cash_m[None, :]
    with np.errstate(all="ignore"):
        vol = mr.std(axis=1, ddof=1) * np.sqrt(12)
        down = np.sqrt((np.minimum(ex, 0.0) ** 2).mean(1)) * np.sqrt(12)
        mean = ex.mean(1) * 12
        sharpe = np.where(vol > 0, mean / vol, np.nan)
        sortino = np.where(down > 0, mean / down, np.nan)
        bx = bench_m - bench_m.mean()
        beta = ((mr - mr.mean(1, keepdims=True)) * bx[None, :]).sum(1) / (bx * bx).sum()
    return {"cagr": cagr, "mdd": mdd, "vol": vol, "sharpe": sharpe, "sortino": sortino, "beta": beta, "monthly": mr,
            "lost": idx[:, -1] <= 0}


def unfilled(st: dict) -> tuple[float, float]:
    """(U0, U1): the share of the original month-end order value not filled on the order day / by the day before
    the next order day, pooled over the whole period. No orders → 0 (G78)."""
    if st["W"] <= 0:
        return 0.0, 0.0
    return 1.0 - st["W0"] / st["W"], 1.0 - st["W1"] / st["W"]


def assign_k(picks: np.ndarray, cands: list, prev: dict[int, int], rng: np.random.Generator, rest: set[int]):
    """'Keep the pair' matching, one path and one month: the old control stays while the pick stays and the control
    is still in the pool and not a pick (`rest` = pool − picks of the signal day); calipers only at the first match.
    The others are matched by the registered procedure (hd_core.assign) among the unused candidates.
    Returns ({pick: match}, {pick: level}); level 3 = kept outside the widest registered calipers."""
    match: dict[int, int] = {}
    level: dict[int, int] = {}
    used: set[int] = set()
    todo = []
    for h, (lists, sets) in zip(picks.tolist(), cands):
        m = prev.get(h)
        if m is not None and m not in used and m in rest:
            match[h] = m
            used.add(m)
            level[h] = 0 if m in sets[0] else (1 if m in sets[1] else (2 if m in sets[2] else 3))
        else:
            todo.append((len(lists[0]), h, lists))
    todo.sort(key=lambda z: (z[0], z[1]))
    for _, h, lv in todo:
        for li, l in enumerate(lv):
            avail = [c for c in l if c not in used]
            if avail:
                m = avail[int(rng.integers(len(avail)))]
                match[h] = m
                used.add(m)
                level[h] = li
                break
    return match, level
