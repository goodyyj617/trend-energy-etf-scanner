"""계좌 실험 (C-12): 빠른 엔진을 따로 짠 하루씩 걷는 계산기(tests/capital_walk.py)와 비교하고, 장부 · 자리 · 미래 정보를 점검한다."""
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from lab import capital_study as cs
from tests.capital_walk import walk

T, N = 620, 24
DATES = pd.bdate_range("2003-01-02", periods=T)
S0, S1 = 30, 340


def market(seed=1, cost=True):
    """Prices with everything that can go wrong: no trade for a day or two, quotes without trades, silence for more than 60
    sessions, delistings at -100%, -30%, +20%, a series that stops without a record, no open on the day after a signal."""
    rng = np.random.default_rng(seed)
    c = 20 * np.exp(np.cumsum(rng.normal(0, rng.uniform(.01, .06, N), (T, N)), axis=0))
    o = np.vstack([c[:1], c[:-1]]) * np.exp(rng.normal(0, .01, (T, N)))
    v = np.full((T, N), 1e5)
    off = rng.random((T, N)) < .03
    v[off] = 0                                                            # a quote, no trade
    miss = rng.random((T, N)) < .02
    c[miss], o[miss], v[miss] = np.nan, np.nan, 0
    for j, (a, z) in {3: (100, 130), 4: (120, 200), 5: (150, 215)}.items():
        c[a:z, j], o[a:z, j], v[a:z, j] = np.nan, np.nan, 0
    event = np.full(N, cs.NEVER)
    for j, (a, ret) in {6: (90, -1.0), 7: (140, -.3), 8: (200, .2), 9: (230, 0.0), 10: (60, -1.0)}.items():
        c[a, j], v[a, j], o[a, j] = 18.0, 1e5, 18.0
        c[a + 1:, j], o[a + 1:, j], v[a + 1:, j] = np.nan, np.nan, 0
        c[a + 1, j] = o[a + 1, j] = 18.0 * (1 + ret)
        event[j] = a + 1
    for j, a in {11: 110, 12: 260}.items():
        c[a:, j], o[a:, j], v[a:, j] = np.nan, np.nan, 0
    c, o = c.astype("float32"), o.astype("float32")
    split = np.where(np.arange(T)[:, None] < 200, 2.0, 1.0)
    full = pd.DataFrame(c).ffill().bfill().to_numpy("float32")
    return cs.Market(DATES, o, full.copy(), v, np.isfinite(c), np.isfinite(o) & (o > 0) & (v > 0), event, np.full(T, .0001), rng.uniform(.001, .02, (T, N)).astype("float32") * cost, S0, S1,
                     raw=(full * split).astype("float32"), adv=np.full((T, N), 4e6 if seed % 2 else 6e4, "float32"))


def signals(seed=1, n=260):
    rng = np.random.default_rng(seed + 50)
    d = pd.DataFrame({"t": rng.integers(S0, S1, n), "col": rng.integers(0, N, n)}).drop_duplicates().sort_values(["t", "col"]).reset_index(drop=True)
    d["sigma"], d["group"], d["fifth"] = rng.uniform(.01, .05, len(d)), "강세", 1
    d["weight"] = cs.weights(d)
    return d


SETUPS = {"base": cs.Setup(slots=6), "few": cs.Setup(slots=3, see=1.0), "inverse": cs.Setup(slots=6, inverse=True), "double": cs.Setup(slots=6, rule_cost=2.0), "tax": cs.Setup(slots=6, tax=True, start=15000.0, exempt=100.0),
          "whole": cs.Setup(slots=6, whole=True, start=15000.0), "later": cs.Setup(slots=6, delay=60, stale=0.0), "at once": cs.Setup(slots=6, delay=0, stale=1.0)}


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("name", SETUPS)
def test_engine_equals_the_walker(name, seed):
    m, d, s = market(seed), signals(seed), SETUPS[name]
    x, plan, ch = cs.Exits(m, d), cs.plans(m, d), cs.Chance(len(d), 5, seed)
    seen, lead = ch.seen(s.see), None
    for k, rule in cs.METHODS.items():
        early = rule[0] != "F"
        o = cs.simulate(m, d, x, plan[k], seen, ch.prio, s, early)
        lead = lead or o
        tied = cs.simulate(m, d, x, plan[k], seen, ch.prio, s, early, lead)
        moved = np.random.default_rng(seed).permuted(np.tile(plan[k], (5, 1)), axis=1)
        other = cs.simulate(m, d, x, moved, seen, ch.prio, s, early)
        for r in range(5):
            curve, done = walk(m, d, rule, seen[r], ch.prio[r], s)
            np.testing.assert_allclose(o.equity[r], curve, rtol=1e-9)
            follow = [(i, o_slot, free) for i, (o_slot, free) in enumerate(zip(lead.slot[r], lead.release[r])) if o_slot >= 0]
            np.testing.assert_allclose(tied.equity[r], walk(m, d, rule, seen[r], ch.prio[r], s, leader=follow)[0], rtol=1e-9)
            np.testing.assert_allclose(other.equity[r], walk(m, d, rule, seen[r], ch.prio[r], s, plan=moved[r])[0], rtol=1e-9)
        for p, a, l in ((plan[k], o, None), (plan[k], tied, lead), (moved, other, None)):
            c = cs.ledger(m, d, x, p, a, s, early)
            assert c["end_gap"] < 1e-9 and c["slot_overlaps"] == 0 and c["highest_slot"] <= s.slots
    if name == "base":
        assert {1, 2, 3, 4} <= set(np.unique(o.code)) and {cs.SALE, cs.EVENT, cs.SILENT} <= set(np.unique(x.kind[x.at <= S1]))


def test_later_prices_change_nothing_before_them():
    m, d, s = market(3), signals(3), SETUPS["base"]
    ch, cut = cs.Chance(len(d), 5, 3), 180
    n = replace(m, **{k: getattr(m, k).copy() for k in ("open", "close", "volume", "has", "normal", "event", "raw", "adv", "cost")})
    rng = np.random.default_rng(9)
    n.open[cut + 1:] *= np.exp(rng.normal(0, .5, n.open[cut + 1:].shape)).astype("float32")
    n.close[cut + 1:] *= np.exp(rng.normal(0, .5, n.close[cut + 1:].shape)).astype("float32")
    off = rng.random(n.normal[cut + 1:].shape) < .5
    n.normal[cut + 1:] &= ~off
    n.volume[cut + 1:][off] = 0
    n.event[(n.event > cut + 1) & (n.event < cs.NEVER)] += 7
    n.cost[cut + 1:] *= 3
    a, b = (cs.simulate(w, d, cs.Exits(w, d), cs.plans(w, d)["T 8σ"], ch.seen(.5), ch.prio, s, True) for w in (m, n))
    np.testing.assert_array_equal(a.equity[:, :cut - S0 + 1], b.equity[:, :cut - S0 + 1])
    assert (a.equity[:, -1] != b.equity[:, -1]).all()
    same = d["t"].to_numpy() <= cut
    np.testing.assert_array_equal(a.slot[:, same], b.slot[:, same])                  # orders of the last common close too


def test_a_failed_order_is_not_replaced():
    m, s = market(4), cs.Setup(slots=1, see=1.0)
    for f in ("open", "close"):
        getattr(m, f)[:] = 10
    m.has[:], m.normal[:], m.volume[:], m.event[:] = True, True, 1e5, cs.NEVER
    m.normal[51, 0] = False
    d = pd.DataFrame({"t": [50, 50, 51], "col": [0, 1, 2], "sigma": .02, "group": "강세", "fifth": 1})
    o = cs.simulate(m, d, cs.Exits(m, d), np.full(3, 250), np.ones((1, 3), bool), np.array([[.1, .2, .3]]), s)
    assert o.code[0].tolist() == [2, 4, 1]                                           # the slot is free again at the close of the failed day
    assert o.release[0, 0] == 51 and np.isnan(o.spend[0, 0])


def test_delisting_money_comes_later_and_silence_is_not_a_sale():
    m = market(4, cost=False)
    m.rf[:], m.open[:], m.close[:], m.has[:], m.normal[:], m.volume[:], m.event[:] = 0, 10, 10, True, True, 1e5, cs.NEVER
    m.event[0], m.close[80:, 0], m.has[81:, 0], m.normal[80:, 0] = 80, 6, False, False              # delisted at -40%
    m.has[90:, 1], m.normal[90:, 1] = False, False                                                  # silent from session 90
    d = pd.DataFrame({"t": [50, 50, 100, 101, 149, 150], "col": [0, 1, 2, 3, 4, 5], "sigma": .02, "group": "강세", "fifth": 1})
    s = cs.Setup(slots=2, see=1.0)
    o = cs.simulate(m, d, cs.Exits(m, d), np.full(6, 20), np.ones((1, 6), bool), np.zeros((1, 6)), s)
    assert o.code[0].tolist() == [1, 1, 1, 1, 1, 1]                                  # planned sale on day 20 finds an open: both sold before
    o = cs.simulate(m, d, cs.Exits(m, d), np.full(6, 250), np.ones((1, 6), bool), np.zeros((1, 6)), s)
    assert o.release[0, :2].tolist() == [100, 149]                                   # 80 + 20 sessions; the 60th session without a close
    assert o.code[0].tolist() == [1, 1, 1, 4, 1, 4]                                  # usable at the close of these days, not before
    e = o.equity[0]
    assert e[79 - S0] == pytest.approx(1) and e[80 - S0] == pytest.approx(.8) and e[148 - S0] == pytest.approx(.8) and e[149 - S0] == pytest.approx(.8 - .5 * .3)


def test_weights_use_no_later_signal():
    d = signals(5)
    w = cs.weights(d)
    k = 120
    last = d["t"].to_numpy() <= d["t"].iloc[k]
    np.testing.assert_allclose(w[last], cs.weights(d[last]))
    assert w.max() <= .10 and .03 < w.mean() < .07


def test_ordinary_names_give_the_same_number_of_chances():
    class B:
        pass
    b, rng = B(), np.random.default_rng(1)
    shape = (T, N)
    b.signal, b.fifth, b.vol = rng.random(shape) < .8, rng.integers(1, 3, shape), rng.uniform(.01, .03, shape)
    r60 = rng.uniform(-.5, .9, shape)
    d = signals(1).assign(fifth=lambda z: b.fifth[z["t"], z["col"]])
    x = cs.ordinary(b, r60, d)
    t, col = x["t"].to_numpy(), x["col"].to_numpy()
    assert (r60[t, col] < .5).all() and b.signal[t, col].all() and not x.duplicated(["t", "col"]).any()
    assert (x["t"].to_numpy() == d["t"].to_numpy()[x["root"]]).all() and (np.diff(t) >= 0).all() and (x["fifth"].to_numpy() == d["fifth"].to_numpy()[x["root"]]).all()
    ch = cs.Chance(len(d), 7, 1)
    seen, prio = ch.ordinary(x, .5)
    has = np.isin(np.arange(len(d)), x["root"])
    for r in range(7):
        np.testing.assert_array_equal(np.bincount(x["root"][seen[r]], minlength=len(d)), ch.seen(.5)[r] & has)


def test_the_two_steps_add_up_and_the_intervals():
    m, d = market(6), signals(6)
    x, plan, ch, s, mo = cs.Exits(m, d), cs.plans(m, d), cs.Chance(len(d), 6, 6), SETUPS["base"], cs.Months(m)
    hold = cs.simulate(m, d, x, plan[cs.HOLD], ch.seen(.5), ch.prio, s)
    again = cs.simulate(m, d, x, plan["L 5σ"], ch.seen(.5), ch.prio, s, True)
    tied = cs.simulate(m, d, x, plan["L 5σ"], ch.seen(.5), ch.prio, s, True, hold)
    assert (tied.release[tied.slot >= 0] == hold.release[hold.slot >= 0]).all() and (tied.slot == hold.slot).all()
    assert cs.simulate(m, d, x, plan[cs.HOLD], ch.seen(.5), ch.prio, s, False, hold).equity == pytest.approx(hold.equity, rel=1e-12)
    lr = [mo.logs(o.equity, 1.0) for o in (hold, tied, again)]
    np.testing.assert_allclose(lr[0].sum(axis=1), np.log(hold.equity[:, -1]))
    w = cs.compared({"L 5σ": lr[2] - lr[0], "① L 5σ": lr[1] - lr[0], "② L 5σ": lr[2] - lr[1]}, mo, ("L 5σ",)).set_index("what")
    assert w.loc["① L 5σ", "diff"] + w.loc["② L 5σ", "diff"] == pytest.approx(w.loc["L 5σ", "diff"])
    assert w.loc["L 5σ", "joint_low"] <= w.loc["L 5σ", "diff"] <= w.loc["L 5σ", "joint_high"]


def test_best_trades_replaced_by_bills():
    m, d = market(7), signals(7)
    x, plan, ch, s, mo = cs.Exits(m, d), cs.plans(m, d), cs.Chance(len(d), 4, 7), SETUPS["base"], cs.Months(m)
    run = lambda rank=None: cs.simulate(m, d, x, plan[cs.HOLD], ch.seen(.5), ch.prio, s, rank=rank)
    o = run()
    rank = cs.ranks(o)
    assert [sorted(v[v > 0]) for v in rank] == [list(range(1, 11))] * 4
    p = run(rank)
    np.testing.assert_array_equal(o.equity, p.equity)
    best = np.where((rank > 0) & (rank <= 5), o.contrib, 0).sum(axis=1)
    np.testing.assert_allclose(p.removed[:, :, 1].sum(axis=1), best)
    e = np.c_[np.ones(4), o.equity]
    np.testing.assert_allclose((e[:, 1:] / e[:, :-1] - 1 - m.rf[S0:S1 + 1] * (np.arange(S1 - S0 + 1) > 0)).sum(axis=1), o.contrib.sum(axis=1), atol=.02)     # all trades together = the excess return, up to bill interest on the way in and out
    one = 1 + e[:, 1:] / e[:, :-1] - 1 - p.removed[:, :, 0]
    np.testing.assert_allclose(cs.without_top(p, m, mo, 1.0)[1], one.prod(axis=1) ** (1 / mo.years) - 1)


# --------------------------------------------------------------------------- who may be bought (G138)

def source(folder, days, last=None):
    """A small CRSP file: 24 names of different size and liquidity, some listed late, some growing into the top 8, some delisted."""
    from lab import crsp
    rng, out = np.random.default_rng(3), []
    for j in range(24):
        a, z = (0 if j % 4 else 150), len(days) - (0 if j % 5 else 100 + 10 * j)
        p = np.round(12 * np.exp(np.cumsum(rng.normal(0, .02, len(days)))), 2)
        size = 1000 * (1 + j) * np.where(np.arange(len(days)) > 300 + 5 * j, 1 + 30 * (j % 3 == 0), 1)
        code = np.full(len(days), np.nan)
        code[z - 1] = 233 if z < len(days) else np.nan
        x = pd.DataFrame({"PERMNO": str(10001 + j), "date": days, "SHRCD": "11", "EXCHCD": "1", "TICKER": f"N{j}", "SICCD": "1", "SHROUT": size.astype(float), "CFACPR": 1.0, "PRC": p, "OPENPRC": p, "BIDLO": p, "ASKHI": p, "VOL": rng.uniform(.5, 1.5, len(days)) * 2e4 * (1 + j) ** 1.5,
                          "RET": pd.Series(p).pct_change().fillna(0), "RETX": pd.Series(p).pct_change().fillna(0), "DLSTCD": code, "DLRET": np.where(np.isfinite(code), .1, 0.0)}).iloc[a:z]
        out.append(x)
    out.append(out[1].assign(PERMNO=crsp.SPY_PERMNO, TICKER="SPY"))
    d = pd.concat(out)
    d = d[d["date"] <= (last or days[-1])]
    folder.mkdir()
    d.to_parquet(folder / "CRSP_20010101_20031231.parquet")
    p, info, meta = crsp.build_panel(folder, top_n=8, daily=True, log=lambda m: None)
    crsp.save_panel(p, info, meta, folder / "panel")
    raw = crsp.raw_series([folder / "CRSP_20010101_20031231.parquet"], list(p.close.columns), p.close.index, log=lambda m: None)
    for k in ("raw_close", "raw_volume"):
        raw[k].astype("float32").to_parquet(folder / "panel" / f"extra_{k}.parquet")
    return crsp.load_panel(folder / "panel", "raw")


def test_the_list_of_names_is_the_old_one_without_what_only_later_days_show(tmp_path, monkeypatch):
    from lab import stage_c_study
    monkeypatch.setattr(cs.bm, "group_of", lambda s: 0)
    days = pd.bdate_range("2001-01-02", "2003-06-30")
    p = source(tmp_path / "all", days)
    then = stage_c_study.daily_eligible(p)
    then.to_parquet(tmp_path / "then.parquet")
    got, check = cs.eligibility(tmp_path / "all" / "panel", 0, tmp_path / "then.parquet", top=8, chunk=7, log=lambda m: None)
    assert check["cells_different_from_the_stored_list"] == 0 and check["cells_only_the_two_bar_rule_removed"] > 0
    assert then.to_numpy().any() and (got["known pool"] != got["pool of the panel"]).to_numpy().any()
    cut = days[299]                                                                 # the source as it stood that evening
    source(tmp_path / "early", days, cut)
    early, _ = cs.eligibility(tmp_path / "early" / "panel", 0, None, top=8, chunk=7, log=lambda m: None)
    def same(k):
        a, b = early[k].loc[:cut], got[k].loc[:cut]
        names = a.columns.union(b.columns)
        return (a.reindex(columns=names, fill_value=False).to_numpy() == b.reindex(columns=names, fill_value=False).to_numpy()).all()
    assert same("known pool")
    assert not same("pool of the panel")                                            # the old ranking knew who would grow into the list later
