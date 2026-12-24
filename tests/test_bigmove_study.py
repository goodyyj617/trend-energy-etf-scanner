"""lab/bigmove_study.py: extraction of big rises, visible states, matched random names, forward measures."""
import json

import numpy as np
import pandas as pd
import pytest

from lab import bigmove_study as bm


def prices(close: np.ndarray, open_: np.ndarray | None = None, eligible: np.ndarray | None = None) -> bm.Prices:
    close = np.asarray(close, dtype="float32")
    T, n = close.shape
    el = np.isfinite(close) if eligible is None else eligible
    line = {h: np.zeros(T) for h in bm.FLOORS}
    return bm.Prices(pd.bdate_range("2000-01-03", periods=T), np.array([f"S{i}" for i in range(n)]),
                     close.copy() if open_ is None else np.asarray(open_, "float32"), close,
                     np.full((T, n), 1e6, "float32"), el, line, 100 * 1.0004 ** np.arange(T))


def one(*parts) -> np.ndarray:
    return np.concatenate([np.atleast_1d(np.asarray(x, float)) for x in parts])[:, None]


def test_overlapping_windows_become_one_wave():
    assert bm.merge_windows(np.array([10, 11, 14, 40]), 5) == [(10, 19), (40, 45)]


def test_wave_runs_from_low_to_peak_and_is_counted_once():
    c = one(np.full(100, 100.0), np.geomspace(100, 160, 20), np.full(100, 150.0))
    p = prices(c)
    vol, fifth = bm.volatility(p)
    w = bm.waves(p, vol, 20)
    assert len(w) == 1
    r = w.iloc[0]
    assert c[r["start"], 0] == 100 and r["peak"] == 119 and r["rise"] == pytest.approx(0.6, abs=1e-5)
    f = bm.formation(p, w, fifth).iloc[0]
    d = r["start"] + int(f["seen20"])                       # first close 20% above the low, entered at the next open
    assert c[d, 0] >= 120 > c[d - 1, 0]
    assert f["left20"] == pytest.approx(160 / c[d + 1, 0] - 1, abs=1e-5)
    assert f["max_dd"] == 0 and f["pullbacks"] == 0


def test_wave_formation_counts_one_pullback_per_high():
    c = one(np.full(80, 100.0), np.geomspace(100, 150, 15), 130, 140, 131, np.geomspace(135, 200, 10), np.full(80, 180.0))
    p = prices(c)
    vol, fifth = bm.volatility(p)
    w = bm.waves(p, vol, 60)
    f = bm.formation(p, w, fifth).iloc[0]
    assert f["pullbacks"] == 1 and f["max_dd"] == pytest.approx(130 / 150 - 1, abs=1e-5)


def test_top_line_uses_all_eligible_names():
    T, n = 30, 200
    c = np.full((T, n), 100.0)
    c[5:] = 100 + np.arange(n)
    line = bm.top_lines(lambda a, b: c[:, a:b], np.ones((T, n), bool), n, (5,), chunk=64)[5]
    assert line[0] == pytest.approx(np.quantile(np.arange(n) / 100, 0.99), abs=1e-5)
    assert np.isnan(line[-1])


def test_states_in_order():
    c = one(np.full(80, 100.0), 110, 121, 130, 116, 125, 131, np.full(80, 131.0))
    ev = bm.states(prices(c))
    assert ev["state"].tolist() == ["초기", "조정", "회복"]
    assert ev["t"].tolist() == [81, 83, 85]
    assert ev["root"].nunique() == 1 and (ev["base"] == 100).all()


def test_states_and_features_do_not_read_the_future():
    rng = np.random.default_rng(1)
    c = 50 * np.exp(np.cumsum(rng.normal(0, 0.035, (700, 12)), axis=0))
    cut = 450
    full, short = prices(c), prices(c[:cut])
    ev, ev_s = bm.states(full), bm.states(short)
    early = ev[ev["t"] < cut].reset_index(drop=True)
    key = ["state", "col", "t", "base", "high"]
    assert len(ev_s) > 20
    pd.testing.assert_frame_equal(early[key].sort_values(["col", "t", "state"]).reset_index(drop=True),
                                  ev_s[key].sort_values(["col", "t", "state"]).reset_index(drop=True))
    a = bm.features(full, early, bm.volatility(full)[0])
    b = bm.features(short, ev_s, bm.volatility(short)[0])
    pd.testing.assert_frame_equal(a, b)


def test_matched_random_same_day_same_fifth_other_name():
    rng = np.random.default_rng(2)
    p = prices(50 * np.exp(np.cumsum(rng.normal(0, rng.uniform(0.01, 0.05, 40), (500, 40)), axis=0)))
    ev, (_, fifth) = bm.states(p), bm.volatility(p)
    b = bm.matched_random(p, ev, fifth)
    m = ev.merge(b, on=["root", "state"], suffixes=("", "_b"))
    assert len(m) > 50 and (m["t"] == m["t_b"]).all() and (m["col"] != m["col_b"]).all()
    assert (fifth[m["t"], m["col"]] == fifth[m["t"], m["col_b"]]).all()


def test_forward_starts_at_next_open_and_reads_order():
    c = one(np.full(5, 100.0), 90, 80, 140, np.full(70, 120.0))
    o = c.copy()
    o[5, 0] = 105.0
    f = bm.forward(prices(c, o), np.array([4]), np.array([0]), np.array([85.0])).iloc[0]
    assert f["ok"] and f["gap"] == pytest.approx(0.05)
    assert f["down"] == pytest.approx(80 / 105 - 1) and f["up"] == pytest.approx(140 / 105 - 1)
    assert f["big"] and f["fall"] and f["down_first"] and not f["up_first"]
    assert f["result"] == "출발점 복귀" and f["ret60"] == pytest.approx(120 / 105 - 1)


def test_forward_keeps_names_that_end():
    c = one(np.full(5, 100.0), 95, 60, np.full(80, np.nan))
    f = bm.forward(prices(c), np.array([4]), np.array([0]), np.array([80.0])).iloc[0]
    assert f["ok"] and f["ret60"] == pytest.approx(60 / 95 - 1) and f["result"] == "출발점 복귀"


def test_auc_is_within_strata():
    x = pd.Series([1, 2, 3, 11, 12, 13.0])
    y = pd.Series([False, False, True, False, False, True])
    s = pd.Series(["a"] * 3 + ["b"] * 3)
    assert bm.auc(x, y, s) == 1.0
    assert bm.auc(x, y, pd.Series("all", index=x.index)) == pytest.approx(6 / 8)
    assert bm.auc_interval(x, y, s, pd.Series([1, 1, 1, 2, 2, 2])) == (1.0, 1.0)


def test_nothing_after_the_end_is_read(tmp_path):
    pytest.importorskip("pyarrow")
    d = pd.bdate_range("2023-12-20", "2024-01-20")
    pd.DataFrame({"A": np.arange(len(d), dtype=float)}, index=d).to_parquet(tmp_path / "close.parquet")
    assert bm.read_wide(tmp_path / "close.parquet", ["A"]).index.max() <= pd.Timestamp(bm.END)


def test_crsp_loader_reads_one_group_but_the_line_of_all(tmp_path):
    pytest.importorskip("pyarrow")
    d = pd.bdate_range("2022-06-01", "2024-02-01")
    rng = np.random.default_rng(3)
    names = [str(10000 + i) for i in range(40)]
    c = pd.DataFrame(50 * np.exp(np.cumsum(rng.normal(0, 0.02, (len(d), 41)), axis=0)), index=d, columns=names + [bm.BENCHMARK])
    for f in ("open", "close", "volume"):
        c.to_parquet(tmp_path / f"{f}.parquet")
    pd.DataFrame({"symbol": names, "name": names, "delist_code": np.nan}).to_csv(tmp_path / "info.csv", index=False)
    (c[names] > 0).to_parquet(tmp_path / "el.parquet")
    p = bm.load_crsp(tmp_path, tmp_path / "el.parquet", 0, log=lambda *_: None)
    everyone = bm.load_crsp(tmp_path, tmp_path / "el.parquet", None, log=lambda *_: None)
    assert set(p.symbols) == {s for s in names if bm.group_of(s) == 0} and 0 < len(p.symbols) < 40
    assert p.dates[-1] <= pd.Timestamp(bm.END) and len(everyone.symbols) == 40
    np.testing.assert_array_equal(p.line[20], everyone.line[20])


def test_dry_run_writes_symbol_free_public_tables(tmp_path):
    pytest.importorskip("pyarrow")
    bm.run(bm.dry_prices(80, 900), tmp_path, {"source": "synthetic"}, log=lambda *_: None, cases=False)
    names = {f.name for f in (tmp_path / "public").glob("*.csv")}
    assert {"lenses.csv", "formation.csv", "remaining.csv", "flow.csv", "states.csv", "vs_random.csv", "auc.csv"} <= names
    for f in (tmp_path / "public").glob("*.csv"):
        assert "symbol" not in pd.read_csv(f).columns
    assert json.loads((tmp_path / "public" / "meta.json").read_text(encoding="utf-8"))["end"] == bm.END


def test_auc_table_is_flat_on_a_random_walk_with_a_market():
    """Two events of one month share the market move between them: the market's past return then looks informative
    although nothing is. Same-day strata do not have that bias, so the table uses them."""
    rng = np.random.default_rng(5)
    T, n = 2500, 200
    m = rng.normal(0, 0.012, T)
    c = 50 * np.exp(np.cumsum(m[:, None] + rng.normal(0, 0.028, (T, n)), axis=0))
    p = prices(c, np.vstack([c[:1], c[:-1]]))
    p.spy = 100 * np.exp(np.cumsum(m))
    vol, fifth = bm.volatility(p)
    ev = bm.states(p)
    e = pd.concat([ev, bm.forward(p, ev["t"].to_numpy(), ev["col"].to_numpy(), ev["base"].to_numpy()), bm.features(p, ev, vol)], axis=1)
    e["fifth"] = fifth[e["t"], e["col"]]
    e = e[e["ok"]].reset_index(drop=True)
    e["year"], e["month"] = p.dates[e["t"]].year, p.dates[e["t"]].month
    x = e[(e["state"] == "초기") & (e["up_first"] | e["down_first"])]
    month = x["year"].astype(str) + "/" + x["month"].astype(str) + "/" + x["fifth"].astype(str)
    assert bm.auc(x["spy20"], x["up_first"], month) < 0.46                      # the trap
    a = bm.table_auc(e, by_era=False).set_index(["state", "feature"])
    assert a.loc[("초기", "r20"), "direction_same"] == pytest.approx(0.5, abs=0.04)
    assert np.isnan(a.loc[("초기", "spy20"), "direction_same"])
