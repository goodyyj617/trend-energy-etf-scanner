"""A47 two-account simulator: hand-checked cases (no network, no lab_results)."""
import numpy as np
import pandas as pd

from lab import aa_a47 as A
from lab.aa_accounts import GOLD, ISA_LOW

CODES = ["379800", "251350", "291890", "484790", "0091C0", GOLD]
W = np.array([30, 15, 10, 10, 25, 10.0])


def _dates(n=140, start="2020-01-01"):
    return pd.bdate_range(start, periods=n)


def test_flat_prices_keep_value_and_never_trade_in_band_or_none():
    d = _dates()
    r = np.zeros((len(d), 6))
    for mode in ("band", "none"):
        out = A.simulate(r, d, CODES, W, mode)
        assert out["events"] == 0 and out["cost"] == 0.0
        assert np.allclose(out["value"], A.START_KRW)
    out = A.simulate(r, d, CODES, W, "full")
    assert out["events"] == 2 and abs(out["cost"]) < 1e-6 and np.allclose(out["value"], A.START_KRW)


def test_gold_up_is_sold_to_target_and_cash_stays_in_gold_account():
    d = _dates(70)  # one quarter end (2020-03-31) inside
    r = np.zeros((len(d), 6))
    r[10, 5] = 1.0  # gold doubles: 5.0M -> 10.0M, combined 55.0M
    zero = np.zeros(6)
    out = A.simulate(r, d, CODES, W, "full", costs=zero)
    assert out["events"] == 1
    assert abs(out["gold_end"] - 5_500_000) < 1e-3  # 10 % of 55.0M
    assert abs(out["gold_cash_end"] - 4_500_000) < 1e-3
    assert abs(out["isa_end"] - 45_000_000) < 1e-3  # nothing moved into the ISA
    assert abs(out["final"] - 55_000_000) < 1e-3
    none = A.simulate(r, d, CODES, W, "none", costs=zero)
    assert none["events"] == 0 and abs(none["gold_end"] - 10_000_000) < 1e-3
    band = A.simulate(r, d, CODES, W, "band", costs=zero)  # gold share 18.2 % is 8.2 %p off -> restored
    assert band["events"] == 1 and abs(band["gold_end"] - 5_500_000) < 1e-3


def test_gold_down_cannot_be_refilled_without_cash_and_isa_rebalances_inside():
    d = _dates(70)
    r = np.zeros((len(d), 6))
    r[10, 5] = -0.5  # gold 5.0M -> 2.5M
    r[10, 0] = 0.2  # S&P500 15.0M -> 18.0M, ISA 48.0M
    out = A.simulate(r, d, CODES, W, "full", costs=np.zeros(6))
    assert abs(out["gold_end"] - 2_500_000) < 1e-3 and out["gold_cash_end"] == 0.0
    isa = out["shares_end"][:5] * out["final"]
    assert np.allclose(isa, 48_000_000 * W[:5] / 90.0)


def test_costs_are_charged_on_gross_traded_and_tax_once_at_end():
    d = _dates(70)
    r = np.zeros((len(d), 6))
    r[10, 5] = 1.0
    cv = np.full(6, 0.001)
    out = A.simulate(r, d, CODES, W, "full", costs=cv)
    assert abs(out["cost"] - 4_500_000 * 0.001) < 1e-6  # only the gold sale trades
    assert abs(out["gold_cash_end"] - 4_500_000 * 0.999) < 1e-6
    r2 = np.zeros((len(d), 6))
    r2[5, :5] = 0.2  # ISA gains 9.0M
    o2 = A.simulate(r2, d, CODES, W, "none")
    assert abs(o2["tax"] - ISA_LOW.tax(9_000_000)) < 1e-6 and abs(o2["tax"] - 0.099 * 5_000_000) < 1e-6
    assert abs(o2["final_after_tax"] - (o2["final"] - o2["tax"])) < 1e-9


def test_band_ignores_small_drift_and_reading_thresholds():
    d = _dates(70)
    r = np.zeros((len(d), 6))
    r[10, 0] = 0.1  # S&P500 share 30 % -> 32.0 %: inside 5 %p
    assert A.simulate(r, d, CODES, W, "band")["events"] == 0
    a = pd.DataFrame({"Sharpe": [1.0] * 16, "MDD": [-0.1] * 16})
    b = pd.DataFrame({"Sharpe": [0.5] * 12 + [2.0] * 4, "MDD": [-0.2] * 16})
    assert A.reading(a, b) == (12, "도움")
    b2 = pd.DataFrame({"Sharpe": [0.5] * 11 + [2.0] * 5, "MDD": [-0.2] * 16})
    assert A.reading(a, b2) == (11, "뚜렷하지 않음")
    b3 = pd.DataFrame({"Sharpe": [0.5] * 4 + [2.0] * 12, "MDD": [-0.2] * 16})
    assert A.reading(a, b3) == (4, "도움 안 됨")


def test_five_metrics_on_a_known_path():
    d = pd.bdate_range("2020-01-01", periods=253)
    v = np.linspace(100.0, 110.0, 253)
    m = A.five_metrics(v, d, np.zeros(253))
    assert abs(m["CAGR"] - 0.10) < 1e-9 and m["MDD"] == 0.0 and m["Sharpe"] > 0 and np.isnan(m["Sortino"])
