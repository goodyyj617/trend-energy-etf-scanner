"""H-D: stocks that held up on their industry's weak days (redesign round 1; spec: Drive 'Claude 설계안 R5' §2·§4 and
'R6' A, approved 2026-12-16). Pure array functions: no panel loading, no files. `lab/hd_study.py` is the runner.

Arrays are (days × stocks) unless noted; NaN = no value. Column order is ascending PERMNO, so "ties → lower PERMNO"
is "lower column first" (stable sorts). Nothing here looks past the signal day t.

Signal (R5 §2.1, R6 G24): window t-251 … t-21; valid day = the stock has a return, traded (volume > 0) and its
industry return (same 2-digit SIC that day, other eligible stocks, at least 10) is defined; at least 200 valid days.
OLS with intercept of the stock's return on the market (equal weight of the day's eligible stocks) and the industry
return over the valid days; the k = floor(0.2 × valid days) valid days with the lowest industry return (ties: earlier
day) are the weak days; D = mean residual on weak days / (s / sqrt(k)), s = residual std with dof = valid − 3.
M (residual momentum): 36 months to the month of t, monthly returns on the monthly market and industry returns
(members and industry as of the previous month end), at least 30 valid months and all of the last 12;
M = sum of residuals of months t-11 … t-1 / residual std (dof = valid − 3).
"""
from __future__ import annotations

import numpy as np

WINDOW, SKIP, MIN_VALID, WEAK_SHARE, MIN_PEERS = 252, 21, 200, 0.2, 10
M_MONTHS, M_MIN, M_RECENT = 36, 30, 12
POOL_SHARE, PICK_SHARE = 0.20, 0.25
CALIPERS = {"pct": 0.20, "beta": 0.30, "ratio": 3.0}
WIDEN = 1.5
SEED = 20261216
N_PATHS = 1000
MIN_MATCH, MIN_EXCESS, VOL_RATIO_MAX, MDD_WORSE_MAX, MIN_WIN_PATHS, OVERLAP_MAX = 0.70, 0.02, 1.15, 0.05, 950, 0.70
UNDEFINED_MAX = 0.01


# --------------------------------------------------------------------------- industry and market returns
def group_stats(ret: np.ndarray, member: np.ndarray, group: np.ndarray, n_groups: int):
    """Per row: sum and count of `ret` over members by group, and the equal-weight market return of the members.
    member: bool, True where the stock counts that row (eligible, return present, group ≥ 0)."""
    T = ret.shape[0]
    gs = np.zeros((T, n_groups))
    gc = np.zeros((T, n_groups))
    mkt = np.full(T, np.nan)
    for t in range(T):
        j = np.flatnonzero(member[t])
        if j.size:
            r = ret[t, j].astype(float)
            g = group[t, j]
            gs[t] = np.bincount(g, weights=r, minlength=n_groups)
            gc[t] = np.bincount(g, minlength=n_groups)
            mkt[t] = r.mean()
    return gs, gc, mkt


def peer_return(ret: np.ndarray, member: np.ndarray, group: np.ndarray, gs: np.ndarray, gc: np.ndarray,
                min_peers: int = MIN_PEERS) -> np.ndarray:
    """Industry return of each stock-row excluding itself; NaN when fewer than `min_peers` others or no group."""
    ok = group >= 0
    g = np.where(ok, group, 0)
    rows = np.arange(ret.shape[0])[:, None]
    own = np.where(member, np.nan_to_num(ret.astype(float)), 0.0)
    s = gs[rows, g] - own
    c = gc[rows, g] - member
    out = np.full(ret.shape, np.nan)
    good = ok & (c >= min_peers)
    out[good] = s[good] / c[good]
    return out


def masked_ols(y: np.ndarray, x1: np.ndarray, x2: np.ndarray, valid: np.ndarray):
    """Column-wise OLS y = a + b·x1 + c·x2 over the rows where `valid` (L × n). Returns residuals (NaN off the valid
    rows), the count n and the residual std with dof n − 3 (NaN when n ≤ 3 or the regressors are collinear)."""
    v = valid.astype(float)
    Y = np.where(valid, y, 0.0)
    X1 = np.where(valid, x1, 0.0)
    X2 = np.where(valid, x2, 0.0)
    n = v.sum(0)
    A = np.empty((y.shape[1], 3, 3))
    A[:, 0, 0] = n
    A[:, 0, 1] = A[:, 1, 0] = X1.sum(0)
    A[:, 0, 2] = A[:, 2, 0] = X2.sum(0)
    A[:, 1, 1] = (X1 * X1).sum(0)
    A[:, 1, 2] = A[:, 2, 1] = (X1 * X2).sum(0)
    A[:, 2, 2] = (X2 * X2).sum(0)
    B = np.stack([Y.sum(0), (X1 * Y).sum(0), (X2 * Y).sum(0)], axis=1)
    good = n > 3
    with np.errstate(all="ignore"):
        det = np.linalg.det(A)
        scale = np.maximum(np.abs(A).max(axis=(1, 2)), 1e-300) ** 3
        good &= np.abs(det) > 1e-10 * scale
    coef = np.full((y.shape[1], 3), np.nan)
    if good.any():
        coef[good] = np.linalg.solve(A[good], B[good][:, :, None])[:, :, 0]
    resid = np.where(valid, y - (coef[:, 0] + coef[:, 1] * x1 + coef[:, 2] * x2), np.nan)
    with np.errstate(all="ignore"):
        s = np.sqrt(np.nansum(resid * resid, axis=0) / (n - 3))
    s = np.where(good & (s > 0), s, np.nan)
    return resid, n, s


def score_d(ret_w: np.ndarray, traded_w: np.ndarray, mkt_w: np.ndarray, peer_w: np.ndarray):
    """D for every column from the window slices (rows oldest first). Returns (D, valid days, weak days k)."""
    valid = np.isfinite(ret_w) & traded_w & np.isfinite(peer_w) & np.isfinite(mkt_w)[:, None]
    resid, n, s = masked_ols(ret_w.astype(float), np.broadcast_to(mkt_w[:, None], ret_w.shape), peer_w, valid)
    k = np.floor(WEAK_SHARE * n).astype(int)
    key = np.where(valid, peer_w, np.inf)
    order = np.argsort(key, axis=0, kind="stable")  # lowest industry return first, ties: earlier day
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(ret_w.shape[0])[:, None], axis=0)
    weak = valid & (rank < k[None, :])
    with np.errstate(all="ignore"):
        mean = np.where(weak, resid, 0.0).sum(0) / k
        d = mean / (s / np.sqrt(k))
    d = np.where((n >= MIN_VALID) & (k > 0), d, np.nan)
    return d, n, k


def score_m(mret_w: np.ndarray, mmkt_w: np.ndarray, mpeer_w: np.ndarray):
    """M for every column from the 36 monthly rows ending at the month of t."""
    valid = np.isfinite(mret_w) & np.isfinite(mpeer_w) & np.isfinite(mmkt_w)[:, None]
    resid, n, s = masked_ols(mret_w.astype(float), np.broadcast_to(mmkt_w[:, None], mret_w.shape), mpeer_w, valid)
    recent_ok = valid[-M_RECENT:].all(0)
    with np.errstate(all="ignore"):
        m = np.nansum(resid[-M_RECENT:-1], axis=0) / s
    return np.where((n >= M_MIN) & recent_ok, m, np.nan)


# --------------------------------------------------------------------------- pool, picks, candidates
def pct_rank(x: np.ndarray) -> np.ndarray:
    """Percentile (0–1] among the finite values, average ranks for ties; NaN stays NaN."""
    out = np.full(x.shape, np.nan)
    ok = np.isfinite(x)
    if ok.any():
        v = x[ok]
        order = np.argsort(v, kind="stable")
        r = np.empty(len(v))
        r[order] = np.arange(1, len(v) + 1)
        sv = v[order]
        start = np.r_[0, np.flatnonzero(sv[1:] != sv[:-1]) + 1]
        end = np.r_[start[1:], len(v)]
        for a, b in zip(start, end):
            if b - a > 1:
                r[order[a:b]] = (a + 1 + b) / 2.0
        out[ok] = r / len(v)
    return out


def top_k(score: np.ndarray, idx: np.ndarray, k: int) -> np.ndarray:
    """The k entries of idx (ascending columns) with the highest score; ties → lower column. Returns sorted columns."""
    if k <= 0:
        return idx[:0]
    order = np.argsort(-score[idx], kind="stable")[:k]
    return np.sort(idx[order])


def pool_and_picks(M: np.ndarray, D: np.ndarray, eligible: np.ndarray):
    """S = eligible with both scores; pool = top floor(20 %) by M; picks = top floor(25 % of pool) by D;
    base = top of the pool by M, same count (the plain residual-momentum account)."""
    S = np.flatnonzero(eligible & np.isfinite(M) & np.isfinite(D))
    pool = top_k(M, S, int(np.floor(POOL_SHARE * len(S))))
    n_h = int(np.floor(PICK_SHARE * len(pool)))
    return S, pool, top_k(D, pool, n_h), top_k(M, pool, n_h), n_h


def candidates(picks: np.ndarray, rest: np.ndarray, feat: dict[str, np.ndarray], sic2: np.ndarray):
    """For each pick the three nested candidate lists (ascending columns) among `rest`.
    feat: per column arrays pm, pmom, pivol (percentiles in S), beta, cap, dv. Level 0: same 2-digit SIC, calipers;
    1: same 1-digit SIC; 2: same 1-digit SIC, calipers × 1.5."""
    out = []
    s1 = sic2 // 10
    for h in picks:
        def ok(mult: float) -> np.ndarray:
            c = np.ones(len(rest), bool)
            for kf in ("pm", "pmom", "pivol"):
                c &= np.abs(feat[kf][rest] - feat[kf][h]) <= CALIPERS["pct"] * mult
            c &= np.abs(feat["beta"][rest] - feat["beta"][h]) <= CALIPERS["beta"] * mult
            for kf in ("cap", "dv"):
                with np.errstate(all="ignore"):
                    q = feat[kf][rest] / feat[kf][h]
                c &= (q <= CALIPERS["ratio"] * mult) & (q >= 1.0 / (CALIPERS["ratio"] * mult))
            return c
        base = ok(1.0)
        l0 = rest[base & (sic2[rest] == sic2[h])]
        l1 = rest[base & (s1[rest] == s1[h])]
        l2 = rest[ok(WIDEN) & (s1[rest] == s1[h])]
        out.append((l0, l1, l2))
    return out


def prepare(cands: list) -> list:
    """Candidate lists as (lists, sets) so that many paths can reuse one month's candidates."""
    return [(tuple(l.tolist() for l in lv), tuple(set(l.tolist()) for l in lv)) for lv in cands]


def assign(picks: np.ndarray, cands: list, prev: dict[int, int], rng: np.random.Generator):
    """One path, one month. prev: last month's pick → match. Returns ({pick: match}, {pick: level}).
    Keep first (the old match is still a level-2 candidate), then the rest in order of fewest level-0 candidates
    (ties: lower column), each drawing uniformly from the unused candidates of the lowest level that has one.
    cands: the output of `candidates` or of `prepare` (same result)."""
    if cands and not isinstance(cands[0][1], tuple):
        cands = prepare(cands)
    match: dict[int, int] = {}
    level: dict[int, int] = {}
    used: set[int] = set()
    todo = []
    for h, (lists, sets) in zip(picks.tolist(), cands):
        m = prev.get(h)
        if m is not None and m not in used and m in sets[2]:
            match[h] = m
            used.add(m)
            level[h] = 0 if m in sets[0] else (1 if m in sets[1] else 2)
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


# --------------------------------------------------------------------------- accounts
def simulate(sel: list[np.ndarray], cols: list[np.ndarray], n_slots: list[int], trade_rows: np.ndarray, end_row: int,
             open_: np.ndarray, close: np.ndarray, cost: np.ndarray, cash_ret: np.ndarray, cost_mult: float = 1.0):
    """Monthly equal-weight accounts for P paths at once.

    sel[k]: bool (P × len(cols[k])) = the stocks path p holds in month k; cols[k]: their global columns (ascending);
    n_slots[k]: the planned slots (each selected stock gets value / n_slots[k], the rest is cash);
    trade_rows[k]: the row where month k's trades happen at the open; the last month ends at `end_row` (exclusive).
    A selected stock without an open on the trade day is not bought (cash); a stock to be sold without an open is
    kept and sold at the first later open. A holding whose price series has ended (delisted: its last bar carries
    the delisting return) becomes cash on the next day and waits there for the next rebalance. Returns daily values (P × rows from trade_rows[0] to end_row), the gross
    traded and cost paid per path, and the count of delayed sales."""
    P = sel[0].shape[0]
    r0 = int(trade_rows[0])
    V = np.empty((P, end_row - r0))
    cash = np.ones(P)
    hc = np.zeros(0, dtype=int)  # held columns (global)
    H = np.zeros((P, 0))
    gross = np.zeros(P)
    paid = np.zeros(P)
    delayed = 0
    legacy = np.zeros((P, 0), bool)
    fin = np.isfinite(close)
    last_bar = np.where(fin.any(0), close.shape[0] - 1 - np.argmax(fin[::-1], axis=0), -1)
    for k, b in enumerate(trade_rows):
        b = int(b)
        e = int(trade_rows[k + 1]) if k + 1 < len(trade_rows) else end_row
        new_cols = np.union1d(hc, cols[k])
        Hn = np.zeros((P, len(new_cols)))
        Hn[:, np.searchsorted(new_cols, hc)] = H
        want = np.zeros((P, len(new_cols)), bool)
        want[:, np.searchsorted(new_cols, cols[k])] = sel[k]
        Ln = np.zeros((P, len(new_cols)), bool)
        Ln[:, np.searchsorted(new_cols, hc)] = legacy
        H, hc, legacy = Hn, new_cols, Ln
        for d in range(b, e):
            gone = last_bar[hc] < d
            if gone.any():
                cash = cash + H[:, gone].sum(1)
                H = np.where(gone[None, :], 0.0, H)
                legacy = legacy & ~gone[None, :]
            cash = cash * (1.0 + cash_ret[d])
            op, cl, pc = open_[d, hc].astype(float), close[d, hc].astype(float), close[d - 1, hc].astype(float)
            has_op = np.isfinite(op)
            over = np.where(has_op & np.isfinite(pc) & (pc > 0), op / pc, 1.0)
            intra = np.where(has_op & np.isfinite(cl) & (op > 0), cl / op, np.nan)
            c2c = np.where(np.isfinite(cl) & np.isfinite(pc) & (pc > 0), cl / pc, 1.0)
            cr = np.nan_to_num(cost[d, hc].astype(float)) * cost_mult
            if d == b:
                Ho = H * over
                vopen = Ho.sum(1) + cash
                frozen = ~has_op[None, :] & (H > 0)
                stuck = np.where(frozen & ~want, Ho, 0.0).sum(1)  # cannot be sold today: that money is not available
                tgt = np.where(want & has_op[None, :], ((vopen - stuck) / max(n_slots[k], 1))[:, None], 0.0)
                tgt = np.where(frozen, Ho, tgt)
                c1 = (np.abs(tgt - Ho) * cr[None, :]).sum(1)
                scale = np.where(vopen > 0, 1.0 - c1 / np.maximum(vopen, 1e-300), 1.0)
                tgt = np.where(frozen, Ho, tgt * scale[:, None])
                tr = np.abs(tgt - Ho)
                c = (tr * cr[None, :]).sum(1)
                gross += tr.sum(1) / np.maximum(vopen, 1e-300)
                paid += c / np.maximum(vopen, 1e-300)
                cash = vopen - tgt.sum(1) - c
                legacy = frozen & ~want
                delayed += int(legacy.sum())
                H = tgt * np.where(has_op, np.nan_to_num(intra, nan=1.0), c2c)[None, :]
            else:
                if legacy.any():
                    sell = legacy & has_op[None, :]
                    if sell.any():
                        val = H * over
                        v_now = np.maximum(val.sum(1) + cash, 1e-300)
                        proceeds = np.where(sell, val * (1.0 - cr[None, :]), 0.0).sum(1)
                        gross += np.where(sell, val, 0.0).sum(1) / v_now
                        paid += np.where(sell, val * cr[None, :], 0.0).sum(1) / v_now
                        cash = cash + proceeds
                        H = np.where(sell, 0.0, H)
                        legacy = legacy & ~sell
                H = H * c2c[None, :]
            V[:, d - r0] = H.sum(1) + cash
        keep = (H > 0).any(0)
        H, hc, legacy = H[:, keep], hc[keep], legacy[:, keep]
    return V, gross, paid, delayed


def metrics(V: np.ndarray, month_end: np.ndarray, cash_m: np.ndarray, bench_m: np.ndarray, days_per_year: float = 252.0):
    """Per path (rows of V, daily values starting at 1 before the first day): CAGR, MDD (daily), vol, Sharpe, Sortino
    (monthly, excess over cash) and beta to the benchmark's monthly returns. month_end: positions (in V's columns) of
    each month's last day; cash_m, bench_m: monthly returns aligned with them."""
    years = V.shape[1] / days_per_year
    cagr = V[:, -1] ** (1.0 / years) - 1.0
    peak = np.maximum.accumulate(np.concatenate([np.ones((V.shape[0], 1)), V], axis=1), axis=1)
    mdd = (np.concatenate([np.ones((V.shape[0], 1)), V], axis=1) / peak - 1.0).min(1)
    me = np.concatenate([np.ones((V.shape[0], 1)), V[:, month_end]], axis=1)
    mr = me[:, 1:] / me[:, :-1] - 1.0
    ex = mr - cash_m[None, :]
    with np.errstate(all="ignore"):
        vol = mr.std(axis=1, ddof=1) * np.sqrt(12)
        down = np.sqrt((np.minimum(ex, 0.0) ** 2).mean(1)) * np.sqrt(12)
        mean = ex.mean(1) * 12
        sharpe = np.where(vol > 0, mean / vol, np.nan)
        sortino = np.where(down > 0, mean / down, np.nan)
        bx = bench_m - bench_m.mean()
        beta = ((mr - mr.mean(1, keepdims=True)) * bx[None, :]).sum(1) / (bx * bx).sum()
    return {"cagr": cagr, "mdd": mdd, "vol": vol, "sharpe": sharpe, "sortino": sortino, "beta": beta, "monthly": mr}


def cagr_of(monthly: np.ndarray) -> np.ndarray:
    """Annualised growth of each row of monthly returns."""
    return np.prod(1.0 + monthly, axis=1) ** (12.0 / monthly.shape[1]) - 1.0


def grade(x: dict) -> tuple[str, str]:
    """The single grade (R6 A3). x: match (median path coverage), undefined (share of paths without a volatility
    ratio), vol_ratio, mdd_diff (H-D minus control, medians of the per-path values; MDD is negative), d1, d15
    (median Δ at cost × 1 and × 1.5), wins (paths with Δ > 0 at cost × 1), n_paths, h1, h2 (median Δ of each half)."""
    if x["match"] < MIN_MATCH:
        return "판정 불가", f"짝지은 비율 {x['match']:.1%} < {MIN_MATCH:.0%}"
    if x["undefined"] > UNDEFINED_MAX:
        return "판정 불가", f"위험 비율이 정의되지 않는 경로 {x['undefined']:.1%}"
    if x["vol_ratio"] > VOL_RATIO_MAX or x["mdd_diff"] < -MDD_WORSE_MAX:
        return "위험 부담 증가(판정 보류)", f"변동성 비 {x['vol_ratio']:.2f}, MDD 차이 {x['mdd_diff'] * 100:+.1f}%p"
    if x["d1"] < MIN_EXCESS:
        return "통과 아님", f"비용 차감 CAGR 차이 중앙값 {x['d1'] * 100:+.2f}%p < {MIN_EXCESS * 100:.1f}%p"
    if x["d15"] <= 0:
        return "통과 아님", f"비용 × 1.5에서 차이 중앙값 {x['d15'] * 100:+.2f}%p"
    stat = x["wins"] >= MIN_WIN_PATHS / N_PATHS * x["n_paths"]
    both = x["h1"] > 0 and x["h2"] > 0
    why = f"이긴 경로 {x['wins']}/{x['n_paths']}, 앞 절반 {x['h1'] * 100:+.2f}%p · 뒤 절반 {x['h2'] * 100:+.2f}%p"
    if stat and both:
        return "통과", why
    if stat or both:
        return "약한 증거", why
    return "통과 아님", why


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    ra, rb = pct_rank(a[ok]), pct_rank(b[ok])
    sa, sb = ra.std(), rb.std()
    return float(((ra - ra.mean()) * (rb - rb.mean())).mean() / (sa * sb)) if sa > 0 and sb > 0 else np.nan
