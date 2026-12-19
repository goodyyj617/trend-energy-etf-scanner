"""H-D audit (lab/hd_audit.py): the independent share ledger against the registered simulator and hand values."""
import json

import numpy as np
import pandas as pd

from lab import hd_audit as A
from lab import hd_core as H
from lab import hd_study as S


def _arrays(open_, close, cost=0.0, cash=0.0):
    close = np.asarray(close, float)
    open_ = np.asarray(open_, float)
    fin = np.isfinite(close)
    T = close.shape[0]
    last = np.where(fin.any(0), T - 1 - np.argmax(fin[::-1], axis=0), -1)
    return {"open": open_, "ffc": A.ffill_close(close), "fin": fin, "cost": np.full(close.shape, cost), "cash": np.full(T, cash),
            "last": np.where(last == T - 1, T + 5, last), "alast": last, "traded": np.isfinite(open_), "synth": np.zeros(close.shape[1], bool)}


def test_gap_return_is_carried_by_the_ledger_and_dropped_by_the_registered_simulator():
    # one stock: bought at 100 on day 1, no price on day 2, 200 on day 3
    close = np.array([[100.0], [100.0], [np.nan], [200.0]])
    open_ = np.array([[100.0], [100.0], [np.nan], [200.0]])
    hold = [np.array([0])]
    V, _, _ = A.ref_account(hold, [1], np.array([1]), 4, _arrays(open_, close))
    assert np.allclose(V, [1.0, 1.0, 2.0])
    st = A.new_stats()
    A.ref_account(hold, [1], np.array([1]), 4, _arrays(open_, close), st=st)
    assert st["gap_n"] == 1 and np.isclose(st["gap_ret"], 1.0)
    Vr, *_ = H.simulate([np.ones((1, 1), bool)], hold, [1], np.array([1]), 4, open_, close, np.zeros(close.shape), np.zeros(4))
    assert np.allclose(Vr[0], [1.0, 1.0, 1.0])  # G30: the record keeps this defect; the audit measures it


def test_ledger_never_spends_more_than_the_account_has():
    # month 1: A and B, half each. A doubles and has no open on the next trade day (still wanted); B and C are wanted too
    close = np.array([[10, 10, 10], [10, 10, 10], [20, 10, 10], [20, 10, 10], [20, 10, 10]], float)
    open_ = close.copy()
    open_[3, 0] = np.nan
    hold = [np.array([0, 1]), np.array([0, 1, 2])]
    st = A.new_stats()
    V, _, _ = A.ref_account(hold, [2, 3], np.array([1, 3]), 5, _arrays(open_, close), st=st)
    assert st["frozen_want_n"] == 1 and st["borrow_n"] == 1 and st["min_cash"] > -1e-12
    assert np.allclose(V, [1.0, 1.5, 1.5, 1.5])  # nothing is created or lost by the cap
    # the registered simulator: slots of 1.5 / 3 for B and C plus the frozen 1.0 = 2.0 > 1.5 → cash −0.5 (G32)
    sel = [np.array([[True, True]]), np.array([[True, True, True]])]
    Vr, *_ = H.simulate(sel, hold, [2, 3], np.array([1, 3]), 5, open_, close, np.zeros(close.shape), np.zeros(5))
    assert np.allclose(Vr[0], V)  # flat prices afterwards: the value is the same, only the cash went negative


def test_ledger_equals_registered_simulator_on_clean_data():
    X = S.dry_inputs(n=110, years=3, endings=False)
    rng = np.random.default_rng(3)
    T = len(X["dates"])
    close = X["close"].astype(float)
    open_ = np.where(np.isfinite(X["open"]), X["open"], close).astype(float)  # every day has an open
    trade = np.arange(300, T - 30, 21)
    hold = [np.sort(rng.choice(110, 12, replace=False)) for _ in trade]
    cost = np.full(close.shape, 0.003)
    cash = np.full(T, 0.0001)
    sel = [np.ones((1, 12), bool) for _ in trade]
    for mult in (0.0, 1.0, 2.0):
        Vr, g, p, _ = H.simulate(sel, hold, [12] * len(trade), trade, T, open_, close, cost, cash, mult)
        arr = _arrays(open_, close)
        arr.update(cost=cost, cash=cash)
        V, g2, p2 = A.ref_account(hold, [12] * len(trade), trade, T, arr, mult)
        assert np.allclose(V, Vr[0], rtol=1e-10, atol=0)
        assert np.isclose(g2, g[0]) and np.isclose(p2, p[0])


def test_dry_audit_reproduces_the_published_run(tmp_path):
    S.main(["--dry", "--out", str(tmp_path), "--paths", "6", "--chunk", "3", "--workers", "1"])
    before = (tmp_path / "publish" / "summary.json").read_bytes()
    A.main(["--dry", "--out", str(tmp_path), "--paths", "6", "--chunk", "4", "--workers", "1", "--stat-paths", "2"])
    assert (tmp_path / "publish" / "summary.json").read_bytes() == before  # the record is never touched
    acc = json.loads((tmp_path / "audit" / "accounts.json").read_text(encoding="utf-8"))
    assert acc["repro_paths_max_abs"] < 1e-12
    pub = json.loads(before)["inputs"]
    for k in ("match", "d1", "d15", "h1", "h2", "vol_ratio", "mdd_diff"):
        assert np.isclose(acc["side"]["A"][k], pub[k], atol=1e-12)
    assert set(acc["side"]) == {"A", "B", "C"} and acc["path_stats"]["H-D(p)"]["accounts"] == 2
    m = acc["matching"]
    assert np.isclose(m["kept"] + m["new"] + m["no_candidate"] + m["contention"] + m["not_buyable"], 1.0)
    ref = pd.read_csv(tmp_path / "audit" / "reference_accounts.csv")
    a0 = ref[ref["simulator"].str.startswith("A")]
    assert np.allclose(a0["cagr"], a0["published_cagr"], atol=1e-12)
    months = pd.read_csv(tmp_path / "audit" / "months.csv")
    assert (months["both"] <= months[["D_valid", "M_valid"]].min(axis=1)).all() and months["is_calendar_month_end_trading_day"].all()
    assert (tmp_path / "audit" / "side_by_side.csv").exists()
