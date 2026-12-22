"""lab/path_study.py: one clock, legs, shuffled order, what is visible on the day."""
import json

import numpy as np
import pandas as pd
import pytest

from lab import bigmove_study as bm
from lab import path_study as ps
from tests.test_bigmove_study import one, prices


def test_entry_skips_no_trade_midpoints_and_the_delisting_bar():
    c = one(np.full(100, 100.0))
    p = prices(c)
    p.volume[11, 0] = 0                                       # day 11 is a midpoint
    p.open[12, 0] = np.nan                                    # day 12 traded but has no open
    assert ps.entries(p, np.array([10, 20]), np.array([0, 0])).tolist() == [13, 21]
    q = prices(one(np.full(30, 100.0), 70, np.full(80, np.nan)))
    q.volume[30, 0] = 0                                       # last bar = delisting bar
    assert ps.entries(q, np.array([29]), np.array([0])).tolist() == [-1]
    f = ps.follow(q, np.array([27]), np.array([0])).iloc[0]   # entry on day 28, the end value holds the delisting return
    assert f["ok"] and f["ret5"] == pytest.approx(-0.3) and f["ret60"] == pytest.approx(-0.3)
    assert f["ended5"] and f["ended60"] and not f["hole60"]


def test_follow_windows_from_the_entry_session():
    c = one(np.full(10, 100.0), 110, 120, 90, 130, 100, 105, np.full(80, 95.0))
    o = c.copy()
    o[10, 0] = 100.0
    f = ps.follow(prices(c, o), np.array([9]), np.array([0]), np.array([80.0])).iloc[0]
    assert f["ret5"] == pytest.approx(0.0) and f["up5"] == pytest.approx(0.3) and f["down5"] == pytest.approx(-0.1)
    assert f["against5"] == pytest.approx(-0.1) and f["ret20"] == pytest.approx(-0.05) and f["result"] == "큰 상승"
    c2 = c.copy()
    c2[14, 0] = np.nan                                        # the fifth close is missing: the fourth is used
    g = ps.follow(prices(c2, o), np.array([9]), np.array([0])).iloc[0]
    assert g["ret5"] == pytest.approx(0.3) and g["hole5"] and not g["ended5"]


def test_legs_alternate_and_need_a_tenth():
    path = np.array([100, 120, 112, 130, 115, 118, 131, 160.0])
    assert ps.legs(path) == [(0, 3, 1), (3, 4, -1), (4, 7, 1)]
    assert ps.legs(np.array([100, 105, 99, 120.0])) == [(0, 3, 1)]


def test_half_days_counts_the_largest_gains():
    assert ps.half_days(np.array([0.5, 0.1, 0.4]), 1.0) == 1
    assert ps.half_days(np.array([0.1] * 10), 1.0) == 5


def test_shuffled_orders_keep_the_ends():
    rng = np.random.default_rng(1)
    g = np.r_[np.full(30, 0.03), np.full(10, -0.02)]
    s = ps.shuffled(rng.permutation(g), rng)
    assert 0 < s["shuffle_kept"] < 1 and s["shuffle_dd"] < 0


def test_anatomy_of_one_wave():
    c = one(np.full(90, 100.0), 110, 121, 130, 116, 125, 131, 160, np.full(80, 150.0))
    p = prices(c)
    w = pd.DataFrame({"col": [0], "start": [89], "peak": [96], "rise": [0.6]})
    a, leg = ps.anatomy(p, w, np.random.default_rng(0))
    assert leg["side"].tolist() == ["상승", "조정", "상승"] and leg["sessions"].tolist() == [3, 1, 3]
    assert leg.loc[1, "size"] == pytest.approx(116 / 130 - 1, abs=1e-5) and leg.loc[1, "back_days"] == 2
    assert leg.loc[1, "retrace"] == pytest.approx(np.log(130 / 116) / np.log(1.3), abs=1e-5)
    assert a.loc[0, "up_legs"] == 2 and a.loc[0, "any_dd"]


def test_description_reads_nothing_after_the_day():
    rng = np.random.default_rng(1)
    c = 50 * np.exp(np.cumsum(rng.normal(0, 0.035, (700, 12)), axis=0))
    o = np.vstack([c[:1], c[:-1]]) * np.exp(rng.normal(0, 0.005, c.shape))
    full, short = prices(c, o), prices(c[:450], o[:450])
    ev = bm.states(short)
    assert set(ev["state"]) == set(bm.STATES)
    pd.testing.assert_frame_equal(ps.describe(full, ev), ps.describe(short, ev))
    d = ps.describe(full, ev)[ev["state"] == "초기"]
    assert (d["rise"] >= 0.2 - 1e-6).all() and (d["speed"] >= 1).all()


def test_recovery_with_a_tie_at_the_old_high():
    c = one(np.full(80, 100.0), 110, 121, 130, 110, 120, 130, 131, np.full(80, 131.0))   # back at 130 the day before 131
    p = prices(c)
    ev = bm.states(p)
    d = ps.describe(p, ev)[ev["state"] == "회복"].iloc[0]
    assert d["drop_days"] == 1 and d["back_days"] == 3 and d["depth"] == pytest.approx(110 / 130 - 1, abs=1e-5)


def test_run_survives_ties_holes_and_untraded_days(tmp_path):
    pytest.importorskip("pyarrow")
    rng = np.random.default_rng(4)
    p = bm.dry_prices(80, 900)
    p.close, p.open = np.maximum(np.round(p.close * 2) / 2, 0.5).astype("float32"), np.maximum(np.round(p.open * 2) / 2, 0.5).astype("float32")
    p.volume[rng.random(p.volume.shape) < 0.05] = 0
    hole = rng.random(p.close.shape) < 0.01
    p.close[hole] = p.open[hole] = p.volume[hole] = np.nan
    p.open[rng.random(p.open.shape) < 0.01] = np.nan
    p.volume[:, 3] = np.nan
    p.eligible = p.eligible & np.isfinite(p.close)
    ps.run(p, tmp_path, {"source": "synthetic"}, log=lambda *_: None, cases=0)
    check = pd.read_csv(tmp_path / "public" / "check.csv").set_index("item")["n"]
    assert check["초기: 다음 날이 정상 거래일이 아니어서 시가를 기다림"] > 0


def test_compare_uses_only_complete_pairs():
    m = pd.DataFrame({"ret20": [0.1, np.nan, 0.3, 0.2], "ret20_b": [0.0, 0.5, 0.1, np.nan]})
    r = ps.compare(m, np.array([1, 1, 2, 2]), ("ret20",))
    assert r["n"] == 4 and r["ret20_pairs"] == 2 and r["ret20"] == pytest.approx(0.2) and r["ret20_random"] == pytest.approx(0.05)


def test_dry_run_writes_symbol_free_public_tables(tmp_path):
    pytest.importorskip("pyarrow")
    ps.run(bm.dry_prices(60, 900), tmp_path, {"source": "synthetic"}, log=lambda *_: None, cases=0)
    names = {f.name for f in (tmp_path / "public").glob("*.csv")}
    assert {"waves.csv", "legs.csv", "progress.csv", "clock.csv", "versus_random.csv", "pullbacks.csv", "auc.csv", "check.csv", "profile.csv"} <= names
    for f in (tmp_path / "public").glob("*.csv"):
        assert not {"symbol", "col", "name", "date"} & set(pd.read_csv(f).columns)
    assert json.loads((tmp_path / "public" / "meta.json").read_text(encoding="utf-8"))["end"] == bm.END
