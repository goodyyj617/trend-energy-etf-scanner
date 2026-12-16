"""H-D core: hand-checked cases (R5 §2.6, R6 G24–G29). Synthetic arrays only."""
import numpy as np

from lab import hd_core as H


def test_peer_return_excludes_self_and_needs_ten_others():
    rng = np.random.default_rng(0)
    ret = rng.normal(0, 0.01, (2, 12)).astype("float32")
    member = np.ones((2, 12), bool)
    group = np.zeros((2, 12), int)
    member[1, 11] = False  # day 1: 11 members; the non-member still has 11 peers, a member has 10
    member[0, 10:] = False  # day 0: 10 members -> a member has only 9 others
    gs, gc, mkt = H.group_stats(ret, member, group, 3)
    peer = H.peer_return(ret, member, group, gs, gc)
    assert np.isnan(peer[0, :10]).all()  # 9 others
    assert np.isfinite(peer[0, 10:]).all()  # non-members see 10 others
    assert abs(peer[0, 10] - ret[0, :10].astype(float).mean()) < 1e-12
    assert abs(peer[1, 0] - ret[1, 1:11].astype(float).mean()) < 1e-12  # self excluded
    assert abs(peer[1, 11] - ret[1, :11].astype(float).mean()) < 1e-12
    assert abs(mkt[1] - ret[1, :11].astype(float).mean()) < 1e-12
    group[1, 3] = -1  # no SIC that day
    member[1, 3] = False
    gs, gc, _ = H.group_stats(ret, member, group, 3)
    assert np.isnan(H.peer_return(ret, member, group, gs, gc)[1, 3])


def _window(n=231, seed=1):
    rng = np.random.default_rng(seed)
    mkt = rng.normal(0, 0.01, n)
    peer = mkt[:, None] + rng.normal(0, 0.008, (n, 3))
    ret = 0.0002 + 0.9 * mkt[:, None] + 0.5 * peer + rng.normal(0, 0.01, (n, 3))
    return ret, np.ones((n, 3), bool), mkt, peer


def test_score_d_matches_a_direct_regression_and_handles_missing_days():
    ret, traded, mkt, peer = _window()
    traded[5, 0] = False  # a day without trading is not a valid day for stock 0
    ret[7, 0] = np.nan
    d, n, k = H.score_d(ret, traded, mkt, peer)
    assert n.tolist() == [229, 231, 231] and k.tolist() == [45, 46, 46]
    v = np.ones(231, bool)
    v[[5, 7]] = False
    X = np.column_stack([np.ones(v.sum()), mkt[v], peer[v, 0]])
    beta = np.linalg.lstsq(X, ret[v, 0], rcond=None)[0]
    res = ret[v, 0] - X @ beta
    s = np.sqrt((res ** 2).sum() / (v.sum() - 3))
    weak = np.argsort(peer[v, 0], kind="stable")[:45]
    assert abs(d[0] - res[weak].mean() / (s / np.sqrt(45))) < 1e-9
    short = traded.copy()
    short[:40, 1] = False  # 191 valid days < 200
    assert np.isnan(H.score_d(ret, short, mkt, peer)[0][1])


def test_weak_day_ties_take_the_earlier_day():
    ret, traded, mkt, peer = _window(seed=3)
    order = np.argsort(peer[:, 0], kind="stable")
    a, b = order[45], order[46]  # the last weak day (k = 46) and the first one out
    lo, hi = min(a, b), max(a, b)
    peer[a, 0] = peer[b, 0] = peer[order[45], 0]  # tie at the boundary
    d1, _, _ = H.score_d(ret, traded, mkt, peer)
    valid = np.ones(231, bool)
    X = np.column_stack([np.ones(231), mkt, peer[:, 0]])
    res = ret[:, 0] - X @ np.linalg.lstsq(X, ret[:, 0], rcond=None)[0]
    s = np.sqrt((res ** 2).sum() / 228)
    weak = list(order[:45]) + [lo]
    assert valid.all() and abs(d1[0] - res[weak].mean() / (s / np.sqrt(46))) < 1e-9


def test_score_m_uses_eleven_months_and_needs_the_last_twelve():
    rng = np.random.default_rng(5)
    mm = rng.normal(0.01, 0.04, 36)
    mp = mm[:, None] + rng.normal(0, 0.03, (36, 2))
    mr = 0.6 * mm[:, None] + 0.4 * mp + rng.normal(0, 0.05, (36, 2))
    m = H.score_m(mr, mm, mp)
    X = np.column_stack([np.ones(36), mm, mp[:, 0]])
    res = mr[:, 0] - X @ np.linalg.lstsq(X, mr[:, 0], rcond=None)[0]
    assert abs(m[0] - res[-12:-1].sum() / np.sqrt((res ** 2).sum() / 33)) < 1e-9
    mr2 = mr.copy()
    mr2[-3, 1] = np.nan  # one of the last 12 months missing
    assert np.isnan(H.score_m(mr2, mm, mp)[1])
    mr3 = mr.copy()
    mr3[:7, 0] = np.nan  # 29 valid months
    assert np.isnan(H.score_m(mr3, mm, mp)[0])
    mr4 = mr.copy()
    mr4[:6, 0] = np.nan  # 30 valid months, dof 27
    v = np.arange(36) >= 6
    X = np.column_stack([np.ones(30), mm[v], mp[v, 0]])
    res = mr[v, 0] - X @ np.linalg.lstsq(X, mr[v, 0], rcond=None)[0]
    assert abs(H.score_m(mr4, mm, mp)[0] - res[-12:-1].sum() / np.sqrt((res ** 2).sum() / 27)) < 1e-9


def test_pool_and_picks_round_down_and_break_ties_by_column():
    M = np.array([5, 5, 4, 3, 2, 1, 0, -1, -2, -3, 9.0])
    D = np.array([1, 1, 3, 0, 0, 0, 0, 0, 0, 0, 9.0])
    el = np.ones(11, bool)
    el[10] = False
    S, pool, picks, base, n_h = H.pool_and_picks(M, D, el)
    assert len(S) == 10 and pool.tolist() == [0, 1] and n_h == 0 and len(picks) == 0
    M2 = np.r_[np.arange(40, 0, -1.0)]
    M2[1] = M2[0]
    D2 = np.zeros(40)
    S, pool, picks, base, n_h = H.pool_and_picks(M2, D2, np.ones(40, bool))
    assert pool.tolist() == list(range(8)) and n_h == 2 and picks.tolist() == [0, 1] and base.tolist() == [0, 1]


def _feat(n):
    return {"pm": np.full(n, 0.9), "pmom": np.full(n, 0.5), "pivol": np.full(n, 0.5), "beta": np.ones(n),
            "cap": np.full(n, 100.0), "dv": np.full(n, 10.0)}


def test_candidate_levels_and_calipers():
    f = _feat(6)
    sic = np.array([10, 10, 11, 20, 10, 10])
    f["beta"][4] = 1.4  # outside 0.3, inside 0.45
    f["cap"][5] = 400.0  # ratio 4: outside 3, inside 4.5
    l0, l1, l2 = H.candidates(np.array([0]), np.array([1, 2, 3, 4, 5]), f, sic)[0]
    assert l0.tolist() == [1] and l1.tolist() == [1, 2] and l2.tolist() == [1, 2, 4, 5]


def test_assign_keeps_old_matches_resolves_competition_and_is_order_free():
    f = _feat(7)
    sic = np.array([10, 10, 10, 10, 10, 30, 30])
    picks = np.array([0, 1, 5])
    rest = np.array([2, 3, 4, 6])
    f["beta"][3] = f["beta"][4] = 1.25
    f["beta"][1] = 1.5  # pick 1 can only take 3 or 4 at level 0; pick 0 can take 2, 3, 4
    cands = H.candidates(picks, rest, f, sic)
    assert [c[0].tolist() for c in cands] == [[2, 3, 4], [3, 4], [6]]
    for seed in range(20):
        m, lv = H.assign(picks, cands, {}, np.random.default_rng(seed))
        assert m[5] == 6 and m[1] in (3, 4) and m[0] != m[1] and set(lv.values()) == {0}
    a, _ = H.assign(picks, cands, {}, np.random.default_rng(H.SEED))
    b, _ = H.assign(picks, cands, {}, np.random.default_rng(H.SEED))
    assert a == b
    kept, _ = H.assign(picks, cands, {0: 4, 1: 4, 5: 2}, np.random.default_rng(1))
    assert kept[0] == 4 and kept[1] == 3 and kept[5] == 6  # 0 keeps 4; 1's old match is taken; 5's old match is no candidate
    two = H.candidates(np.array([0, 1]), np.array([3]), f, sic)  # one candidate, two picks
    m, _ = H.assign(np.array([0, 1]), two, {}, np.random.default_rng(0))
    assert m == {0: 3}  # same number of level-0 candidates -> the lower column goes first


def test_simulate_equal_weight_cash_slot_costs_and_delayed_sale():
    T = 8
    close = np.ones((T, 3))
    open_ = np.ones((T, 3))
    close[2:, 0] = 1.1  # stock 0 jumps on day 2 (after the open)
    open_[3:, 0] = 1.1
    cost = np.zeros((T, 3))
    cash = np.zeros(T)
    sel = [np.array([[True, True, False]]), np.array([[False, True, True]])]
    cols = [np.array([0, 1, 2]), np.array([0, 1, 2])]
    V, gross, paid, delayed = H.simulate(sel, cols, [2, 2], np.array([1, 4]), T, open_, close, cost, cash)
    assert np.allclose(V[0], [1, 1.05, 1.05, 1.05, 1.05, 1.05, 1.05]) and delayed == 0
    # a planned slot that cannot be bought stays cash: 3 slots planned, 2 filled
    V3, *_ = H.simulate([sel[0]], [cols[0]], [3], np.array([1]), T, open_, close, cost, cash)
    assert abs(V3[0, -1] - (1 + 0.1 / 3)) < 1e-12
    o2 = open_.copy()
    o2[1, 1] = np.nan  # stock 1 has no open on the first trade day: not bought
    Vn, *_ = H.simulate([sel[0]], [cols[0]], [2], np.array([1]), T, o2, close, cost, cash)
    assert abs(Vn[0, -1] - 1.05) < 1e-12
    o3 = open_.copy()
    o3[4, 0] = np.nan  # stock 0 must be sold on day 4 but has no open: sold at day 5's open
    c3 = close.copy()
    c3[4:, 0] = 1.21
    o3[5:, 0] = 1.21
    c3[6:, 2] = 1.1  # stock 2 rises after the delayed sale
    Vd, _, _, dl = H.simulate(sel, cols, [2, 2], np.array([1, 4]), T, o3, c3, cost, cash)
    # day 4: 0.55 of stock 0 is stuck, so the two new slots get (1.05 - 0.55) / 2 = 0.25 each; stock 0 is sold at
    # day 5's open for 0.605 and waits in cash; stock 2's 0.25 gains 10 %
    assert dl == 1 and abs(Vd[0, -1] - (0.605 + 0.25 + 0.275)) < 1e-9
    cst = np.full((T, 3), 0.01)
    Vc, g, p, _ = H.simulate([sel[0]], [cols[0]], [2], np.array([1]), T, open_, np.ones((T, 3)), cst, cash)
    assert abs(Vc[0, -1] - (1 - p[0])) < 1e-12 and abs(p[0] - 0.01 * g[0]) < 1e-12 and 0.0098 < p[0] < 0.01
    # delisting: stock 0's last bar is day 2 (−50 % on that bar); from day 3 its 0.25 is cash earning the cash rate,
    # and at the next rebalance (day 4) the whole account is invested again
    cd = np.ones((T, 3))
    cd[2, 0] = 0.5
    cd[3:, 0] = np.nan
    od = np.ones((T, 3))
    od[3:, 0] = np.nan
    cr = np.full(T, 0.01)
    Vx, _, _, dl = H.simulate(sel, cols, [2, 2], np.array([1, 4]), T, od, cd, cost, cr)
    # day 1: cash 1.01 → 0.505 each; day 2: 0.2525 + 0.505; day 3: the 0.2525 is cash (× 1.01); day 4: cash × 1.01
    # again, then everything is put into stocks 1 and 2 (so day 5's cash rate has nothing to work on)
    assert dl == 0 and abs(Vx[0, 0] - 1.01) < 1e-12 and abs(Vx[0, 1] - 0.7575) < 1e-12
    assert abs(Vx[0, 2] - (0.505 + 0.2525 * 1.01)) < 1e-12
    assert abs(Vx[0, 3] - (0.505 + 0.2525 * 1.01 * 1.01)) < 1e-12 and abs(Vx[0, 4] - Vx[0, 3]) < 1e-12
    # a holding whose last bar is the last day of the month, while the next month brings other columns: on the
    # trade day its value is cash before the new slots are sized (and a new pick that has already ended is not bought)
    c4, o4 = np.ones((T, 4)), np.ones((T, 4))
    c4[3, 0] = 0.5
    c4[4:, 0] = np.nan
    o4[4:, 0] = np.nan
    c4[4:, 3] = np.nan
    o4[4:, 3] = np.nan
    V4, _, _, dl = H.simulate([np.array([[True, True]]), np.array([[True, True]])], [np.array([0, 1]), np.array([2, 3])], [2, 2],
                              np.array([1, 4]), T, o4, c4, np.zeros((T, 4)), np.zeros(T))
    assert dl == 0 and np.allclose(V4[0], [1, 1, 0.75, 0.75, 0.75, 0.75, 0.75])

def test_grade_gives_one_answer_in_order():
    base = dict(match=0.9, undefined=0.0, vol_ratio=1.0, mdd_diff=0.0, d1=0.03, d15=0.01, wins=960, n_paths=1000, h1=0.01, h2=0.01)
    assert H.grade(base)[0] == "통과"
    assert H.grade({**base, "match": 0.69})[0] == "판정 불가"
    assert H.grade({**base, "vol_ratio": 1.16})[0] == "위험 부담 증가(판정 보류)"
    assert H.grade({**base, "mdd_diff": -0.051})[0] == "위험 부담 증가(판정 보류)"
    assert H.grade({**base, "vol_ratio": 0.7, "mdd_diff": 0.2})[0] == "통과"  # less risk is not a failure
    assert H.grade({**base, "d1": 0.02})[0] == "통과" and H.grade({**base, "d1": 0.0199999})[0] == "통과 아님"
    assert H.grade({**base, "d15": 0.0})[0] == "통과 아님"
    assert H.grade({**base, "wins": 949})[0] == "약한 증거" and H.grade({**base, "h2": 0.0})[0] == "약한 증거"
    assert H.grade({**base, "wins": 949, "h1": -0.01})[0] == "통과 아님"
    assert H.grade({**base, "match": 0.5, "d1": -1})[0] == "판정 불가"


def test_spearman_and_percentiles():
    a = np.array([1.0, 2, 2, 4, np.nan])
    assert np.allclose(H.pct_rank(a)[:4], [0.25, 0.625, 0.625, 1.0]) and np.isnan(H.pct_rank(a)[4])
    assert abs(H.spearman(np.arange(10.0), -np.arange(10.0)) + 1) < 1e-12
