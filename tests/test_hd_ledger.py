"""Hand checks of the fixed-slot ledger (docs/research/lab/2026-12-18_hd_followup_design.md, 검산 2 … 21)."""
import numpy as np
import pytest

from lab import hd_audit, hd_core as H
from lab import hd_ledger as G


def arrays(close, open_=None, traded=None, f=None, adv=None, cost=0.0, cash=0.0, last=None):
    close = np.asarray(close, float)
    T, N = close.shape
    open_ = close.copy() if open_ is None else np.asarray(open_, float)
    fin = np.isfinite(close)
    if last is None:
        last = np.where(fin.any(0), T - 1 - np.argmax(fin[::-1], axis=0), -1)
        last = np.where(last == T - 1, T + 5, last)
    return {"open": open_, "ffc": hd_audit.ffill_close(close), "traded": np.ones((T, N), bool) if traded is None else np.asarray(traded, bool),
            "f": np.ones((T, N)) if f is None else np.asarray(f, float), "adv": np.full((T, N), 1e12) if adv is None else np.asarray(adv, float),
            "cost": np.full((T, N), cost), "cost_lag": np.full((T, N), cost / 2), "cash": np.full(T, cash), "last": np.asarray(last)}


def test_flow_day_return_and_cost_multiples():
    """검산 2 · 13: A up 10 % at the open, a third slot is funded; × 1 → +4.92 %, × 2 → +4.85 %, same fills."""
    a = 6900 / 165
    close = np.array([[a, 30, 30], [a, 30, 30], [46, 30, 30], [46, 30, 30]], float)
    A = arrays(close, cost=0.002)
    S = G.l_account([np.array([0, 1]), np.array([0, 1, 2])], [2, 3], np.array([1, 2]), 4, A, 6900.0)
    assert S["P"][1] == pytest.approx(14490.0)
    assert S["F0"][1] == pytest.approx(6900 - 690)
    assert S["Cf"][0, 1] == pytest.approx(15.18)
    assert S["V"][1] == pytest.approx(20700.0)
    g1, g2 = G.growth(S, A["cash"][1:], 1.0), G.growth(S, A["cash"][1:], 2.0)
    assert g1[1] == pytest.approx(1.05 * 20700 / 20715.18)
    assert g2[1] == pytest.approx(1.05 * 20700 / (14490 + 6240.36))
    assert g1[0] == pytest.approx(13800 / (13800 * 1.002))  # first day: only the second leg
    assert G.growth(S, A["cash"][1:], 0.0)[1] == pytest.approx(1.05)
    # the G66 example: a deposit or a withdrawal at the open does not change a 10 % day
    assert S["stats"]["fee_trim"] == pytest.approx(690 * 0.002) and S["stats"]["fee_entry"] == pytest.approx((13800 + 6900) * 0.002)


def test_whole_shares_trim_and_remainder_rate():
    """검산 3 · 20: 181 shares at $40 = $7,240 → 8 shares sold, 173 left; the whole-share remainder is D − W′."""
    close = np.array([[38.1], [38.1], [40.0], [40.0]])
    S = G.l_account([np.array([0]), np.array([0])], [1, 1], np.array([1, 2]), 4, arrays(close), 6900.0)
    assert S["V"][1] == pytest.approx(173 * 40 + 0.0)  # trimmed, nothing missing in the slot
    st = S["stats"]
    assert st["want"] == pytest.approx(6900 + 340) and st["whole"] == pytest.approx(181 * 38.1 + 320)
    assert st["val_trim"] == pytest.approx(320)
    assert S["V"][0] == pytest.approx(6900.0)  # 181 shares + $3.90 of slot cash


def test_stuck_remainder_is_funded_and_withdrawn_net():
    """검산 11 (G68 · G76): P cannot be sold on the trade day, Q is bought anyway; P sells next day 10 % lower."""
    close = np.array([[69, 30], [69, 30], [69, 30], [62.1, 30], [62.1, 30]], float)
    traded = np.ones((5, 2), bool)
    traded[2, 0] = False
    A = arrays(close, traded=traded, cost=0.002)
    S = G.l_account([np.array([0]), np.array([1])], [1, 1], np.array([1, 2]), 5, A, 6900.0)
    assert S["V"][1] == pytest.approx(13800.0) and S["F0"][1] == pytest.approx(6900.0) and S["Cf"][0, 1] == pytest.approx(13.8)
    g = G.growth(S, A["cash"][1:], 1.0)
    assert S["F0"][2] == pytest.approx(-6210.0) and S["Cf"][0, 2] == pytest.approx(12.42)
    assert g[2] == pytest.approx(0.95 * 6900 / 6912.42)
    assert S["V"][2] == pytest.approx(6900.0)
    u0, u1 = G.unfilled(S["stats"])
    assert u0 == pytest.approx(1 - (6900 + 6900) / (6900 + 6900 + 6900)) and u1 == pytest.approx(0.0)


def test_month_without_slots_keeps_the_cash():
    """검산 18 (G83 · G85): no slots → sell, no flow, no interest on the day of the sale; then the cash return."""
    rc = 0.0001
    close = np.full((8, 1), 10.0)
    A = arrays(close, cost=0.002, cash=rc)
    S = G.l_account([np.array([0]), np.zeros(0, int), np.array([0])], [1, 0, 1], np.array([1, 3, 6]), 8, A, 690.0)
    g = G.growth(S, A["cash"][1:], 1.0)
    g0 = G.growth(S, A["cash"][1:], 0.0)
    assert S["F0"][2] == 0.0 and S["V"][2] == pytest.approx(690.0)
    assert g0[2] == pytest.approx(1.0)  # the proceeds earn nothing on the day of the sale
    assert g[2] == pytest.approx((690 - 1.38) / 690)  # the fee comes out of the cash
    assert g0[3] == pytest.approx(1 + rc) and g[3] == pytest.approx(1 + rc)
    cash_before = 690 * (1 + rc) ** 3
    assert S["F0"][5] == pytest.approx(690 - cash_before)
    assert S["Cf"][0, 5] == pytest.approx(1.38 + 1.38 * (1 + rc) ** 3)  # the month's fee and the debt of the empty month
    assert S["stats"]["W"] == pytest.approx(690 * 3)


def test_unmatched_slot_holds_cash_and_no_open_order_is_unfilled():
    """검산 16 (G81 · G84): two slots, one stock without an open → W = 27 × $25, nothing filled, 2 × L of cash."""
    close = np.full((3, 1), 25.0)
    open_ = close.copy()
    open_[1, 0] = np.nan
    S = G.l_account([np.array([0])], [2], np.array([1]), 3, arrays(close, open_), 690.0)
    st = S["stats"]
    assert st["W"] == pytest.approx(675.0) and st["W0"] == 0.0 and st["W_noopen"] == pytest.approx(675.0)
    assert G.unfilled(st) == (1.0, 1.0)
    assert S["V"][0] == pytest.approx(1380.0) and S["F0"][0] == pytest.approx(1380.0)
    assert st["want"] == pytest.approx(690.0) and st["whole"] == pytest.approx(675.0)


def test_catch_up_buy_is_one_reason():
    """검산 7, first row: the pair was assigned last month but nothing was bought → 69 shares, fee $2.07 [보충]."""
    close = np.full((4, 1), 10.0)
    open_ = close.copy()
    open_[1, 0] = np.nan
    S = G.l_account([np.array([0]), np.array([0])], [1, 1], np.array([1, 2]), 4, arrays(close, open_, cost=0.003), 690.0)
    st = S["stats"]
    assert st["fee_catchup"] == pytest.approx(2.07) and st["fee_entry"] == 0.0 and st["val_catchup"] == pytest.approx(690.0)


def _exit_case(adv_after: float, split: bool = True):
    close = np.full((6, 2), 50.0)
    close[:, 1] = 20.0
    f = np.ones((6, 2))
    if split:
        f[3:, 0] = 0.5  # 2-for-1: the raw price halves, the adjusted price does not move
    adv = np.full((6, 2), 1e12)
    adv[1, 0] = 300000.0  # the day before the exit order: cap = 1 % × 300,000 ÷ $50 = 60 shares
    adv[2:, 0] = adv_after if adv_after >= 150000.0 else 0.0  # later days: nothing more (the order has no later deadline here)
    adv[2, 0] = adv_after
    open_ = close.copy()
    open_[2, 1] = np.nan  # the new stock cannot be bought
    A = arrays(close, open_, f=f, adv=adv)
    return G.l_account([np.array([0]), np.array([1])], [1, 1], np.array([1, 2]), 6, A, 4500.0, p=0.01)["stats"]


def test_unfilled_rate_with_a_split():
    """검산 4 · 5: 90 shares to sell, 60 filled, 2-for-1 split, then 60 / 40 / 0 of the 60 new shares."""
    w = 4500.0 + 4500.0 + 4500.0  # month 1 buy, exit order, the buy without an open (225 × $20)
    full, part, none = _exit_case(150000.0), _exit_case(100000.0), _exit_case(0.0)
    assert full["W"] == pytest.approx(w)
    assert G.unfilled(full)[0] == pytest.approx(1 - (4500 + 3000) / w)
    assert G.unfilled(full)[1] == pytest.approx(1 - (4500 + 4500) / w)
    assert G.unfilled(part)[1] == pytest.approx(1 - (4500 + 4000) / w)
    assert G.unfilled(none)[1] == pytest.approx(1 - (4500 + 3000) / w)
    assert full["W_cut"] == pytest.approx(1500.0) and full["W_noopen"] == pytest.approx(4500.0)


def test_fractional_full_exit():
    """검산 21: 10.5 shares, no open on the order day, then a cap of 6 shares and the last 4.5 → φ stays in 0 … 1."""
    close = np.full((6, 1), 25.0)
    open_ = close.copy()
    open_[2, 0] = np.nan
    adv = np.full((6, 1), 15000.0)  # 1 % × 15,000 ÷ $25 = 6 shares
    adv[0, 0] = 1e12
    A = arrays(close, open_, adv=adv)
    S = G.l_account([np.array([0]), np.zeros(0, int)], [1, 0], np.array([1, 2]), 6, A, 262.5, p=0.01, whole=False)
    st = S["stats"]
    assert st["W"] == pytest.approx(262.5 * 2)
    assert st["W0"] == pytest.approx(262.5) and st["W1"] == pytest.approx(262.5 * 2)
    assert S["V"][2] == pytest.approx(4.5 * 25 + 150) and S["V"][3] == pytest.approx(262.5)


def test_total_loss_and_new_deposit():
    """검산 19 (G86 · G89): −100 % on the day of the loss, the index stays 0, the monthly returns still exist."""
    close = np.array([[10, 10], [10, 10], [10, 10], [0, 10], [np.nan, 10], [np.nan, 10], [np.nan, 10], [np.nan, 10], [np.nan, 10]], float)
    open_ = close.copy()
    open_[3, 0] = np.nan
    A = arrays(close, open_, cost=0.002, last=np.array([3, 99]))
    S = G.l_account([np.array([0]), np.zeros(0, int), np.array([1])], [1, 0, 1], np.array([1, 5, 7]), 9, A, 690.0)
    g = G.growth(S, A["cash"][1:], 1.0)
    assert g[2] == 0.0 and g[3] == pytest.approx(1.0) and g[4] == pytest.approx(1.0)
    assert g[6] == pytest.approx(690 / 691.38)  # the cash return of the example is 0 %
    m = G.metrics_g(g[None, :], np.array([1, 3, 5, 7]), np.zeros(4), np.array([0.01, -0.02, 0.03, 0.0]))
    assert m["cagr"][0] == -1.0 and bool(m["lost"][0])
    assert m["monthly"][0, 1] == pytest.approx(-1.0) and m["monthly"][0, 3] == pytest.approx(690 / 691.38 - 1)
    assert np.isfinite(m["monthly"]).all()


def test_equals_the_audit_ledger_on_clean_data():
    """Fractional shares, no cap, no cost, every fill: the same daily returns as the audit's share ledger."""
    rng = np.random.default_rng(3)
    T, N = 130, 12
    close = 20 * np.cumprod(1 + rng.normal(0, 0.02, (T, N)), axis=0)
    open_ = np.vstack([close[:1], close[:-1]]) * (1 + rng.normal(0, 0.003, (T, N)))
    trade = np.array([1, 22, 43, 64, 85, 106])
    hold = [np.sort(rng.choice(N, 5, replace=False)) for _ in trade]
    A = arrays(close, open_, cash=0.0001)
    S = G.l_account(hold, [5] * len(trade), trade, T, A, 1000.0, whole=False)
    g = G.growth(S, A["cash"][1:], 0.0)
    B = {"open": open_, "ffc": A["ffc"], "fin": np.isfinite(close), "cost": np.zeros((T, N)), "cash": A["cash"], "last": A["last"],
         "alast": A["last"], "traded": A["traded"], "synth": np.zeros(N, bool)}
    V, _, _ = hd_audit.ref_account(hold, [5] * len(trade), trade, T, B, 0.0)
    ref = np.r_[V[0], V[1:] / V[:-1]]
    assert np.allclose(g, ref, rtol=0, atol=1e-10)
    m = G.metrics_g(g[None, :], np.array([20, 41, 62, 83, 104, 128]), np.zeros(6), rng.normal(0, 0.03, 6))
    m0 = H.metrics(np.cumprod(g)[None, :], np.array([20, 41, 62, 83, 104, 128]), np.zeros(6), m["beta"] * 0 + rng.normal(0, 0.03, 6))
    assert np.allclose(m["monthly"], m0["monthly"]) and np.allclose(m["cagr"], m0["cagr"]) and np.allclose(m["mdd"], m0["mdd"])


def test_keep_the_pair_matching():
    """검산 8: (가) X left A's widest registered candidates but stays in the pool; (나) X is still a candidate."""
    A_, B_, X, Y = 0, 1, 10, 11
    picks = np.array([A_, B_])
    prev = {A_: X}
    rest = {X, Y}
    ga = H.prepare([(np.array([Y]), np.array([Y]), np.array([Y])), (np.array([X]), np.array([X]), np.array([X]))])
    r, _ = H.assign(picks, ga, prev, np.random.default_rng(0))
    k, lv = G.assign_k(picks, ga, prev, np.random.default_rng(0), rest)
    assert r == {A_: Y, B_: X} and k == {A_: X} and lv[A_] == 3
    gb = H.prepare([(np.array([Y]), np.array([X, Y]), np.array([X, Y])), (np.array([X]), np.array([X]), np.array([X]))])
    r, _ = H.assign(picks, gb, prev, np.random.default_rng(0))
    k, lv = G.assign_k(picks, gb, prev, np.random.default_rng(0), rest)
    assert r == {A_: X} and k == {A_: X} and lv[A_] == 1
    # the control left the pool or became a pick → replaced in both
    k, _ = G.assign_k(picks, ga, prev, np.random.default_rng(0), {Y})
    assert k == {A_: Y, B_: X}
