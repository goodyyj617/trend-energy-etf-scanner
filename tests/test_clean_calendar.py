"""휴장일 줄과 거래대금 조건 (G140): 휴장일을 끼워 넣은 자료를 고치면 처음부터 없던 자료와 같아지는지 본다."""
import numpy as np
import pandas as pd
import pytest

from lab import bigmove_study as bm
from lab import capital_study as cs
from lab import clean_calendar as cc
from tests.test_capital_study import source

GHOSTS = pd.to_datetime(["2001-09-11", "2002-07-04", "2003-05-26"])


def real_sessions(a, b):
    d = pd.bdate_range(a, b)
    return d[cc.sessions_of(d)]


def test_the_calendar_of_the_exchange():
    d = pd.to_datetime(["1992-10-24", "1996-02-16", "1996-02-19", "2001-09-10", "2001-09-11", "2001-09-17", "2012-10-26", "2012-10-29", "2012-10-31", "2018-12-05"])
    assert cc.sessions_of(d).tolist() == [False, True, False, True, False, True, True, False, True, False]
    every = pd.bdate_range("1991-01-02", "2023-12-29").difference(cc.closed_weekdays())
    assert len(every) == 8312
    rows = every.union(pd.to_datetime(["1992-10-24", "1996-02-19"])).drop(pd.Timestamp("2005-03-01"))
    x = cc.compare(rows)
    assert x["closed_days_in_the_data"] == ["1992-10-24", "1996-02-19"] and x["sessions_missing_in_the_data"] == ["2005-03-01"] and x["duplicates"] == 0


@pytest.fixture
def panels(tmp_path, monkeypatch):
    """(folder of a panel on real sessions, the same with three closed days put in)."""
    monkeypatch.setattr(bm, "group_of", lambda s: 0)
    days = real_sessions("2001-01-02", "2003-06-30")
    source(tmp_path / "right", days)
    right, wrong = tmp_path / "right" / "panel", tmp_path / "wrong"
    wrong.mkdir()
    price, volume = (pd.read_parquet(right / f"extra_raw_{k}.parquet") for k in ("close", "volume"))
    volume.iloc[:, 10:] *= (8e5 / (price * volume).mean()).iloc[10:].to_numpy(volume.dtypes.iloc[0])       # large names below $1M a day
    volume.to_parquet(right / "extra_raw_volume.parquet")
    for f in right.glob("*.parquet"):
        x = pd.read_parquet(f)
        rows = x.index.union(GHOSTS)
        y = x.reindex(rows, fill_value=False) if f.stem == "eligible" else x.reindex(rows)
        if f.stem in ("open", "high", "low", "close"):                # a few repeated quotes, as in the real panel
            y.loc[GHOSTS[0], y.columns[:3]] = x["10004" if "10004" in x else x.columns[0]].iloc[0]
        if f.stem == "volume":
            y.loc[GHOSTS] = 0.0
        y.to_parquet(wrong / f.name)
    (wrong / "info.csv").write_bytes((right / "info.csv").read_bytes())
    return right, wrong


def test_repaired_list_equals_the_list_without_the_closed_days(panels):
    right, wrong = panels
    both = {"old": (False, False), "new": (True, True)}
    a, b = cc.eligibility(right, 0, both, top=8, chunk=7), cc.eligibility(wrong, 0, both, top=8, chunk=5)
    assert a["new"][1].to_numpy().any()
    pd.testing.assert_frame_equal(a["new"][1], b["new"][1], check_freq=False, check_names=False)
    np.testing.assert_array_equal(a["new"][2], b["new"][2])
    old, now = b["old"][1].drop(GHOSTS), b["new"][1]
    assert (old.to_numpy() & ~now.to_numpy()).sum() > 0                # the old rule let names pass after a closed day
    after = np.zeros(len(now), bool)
    for g in GHOSTS:
        k = now.index.searchsorted(g)
        after[k:k + 20] = True
    money = pd.DataFrame(b["new"][2])
    assert ((old.to_numpy() & (money < 1e6).to_numpy()).any(axis=1) <= after).all()     # and only in the 20 sessions after one


def test_the_old_rule_is_the_one_of_c12(panels):
    right, _ = panels
    then = pd.DataFrame(False, bm.read_wide(right / "close.parquet", [bm.BENCHMARK]).index, [s for s in bm.columns_of(right / "close.parquet") if s != bm.BENCHMARK])
    then.to_parquet(right.parent / "none.parquet")
    got, _ = cs.eligibility(right, 0, None, top=8, chunk=7, log=lambda m: None)
    mine = cc.eligibility(right, 0, {"old": (False, False)}, top=8, chunk=6)["old"][1]
    pd.testing.assert_frame_equal(got["known pool"], mine, check_freq=False)


def small(rows=12, names=6):
    d = real_sessions("2001-08-30", "2001-10-30")[:rows].union(GHOSTS[:1])
    c = np.full((len(d), names), 10.0, "float32") + np.arange(len(d), dtype="float32")[:, None]
    v = np.full(c.shape, 100.0, "float32")
    g = int(np.flatnonzero(~cc.sessions_of(d))[0])
    c[g], v[g] = np.nan, 0
    return d, c, v, g


def test_a_delisting_bar_on_a_closed_day_moves_to_the_next_session():
    d, c, v, g = small()
    event = np.full(6, cc.NEVER)
    c[g:, 0], v[g:, 0] = np.nan, 0
    c[g, 0], event[0] = 0.0, g                                          # -100% on the closed day itself
    c[g + 3:, 1], v[g + 3:, 1] = np.nan, 0
    c[g + 3, 1], event[1] = 7.0, g + 3                                  # an ordinary one later
    c[g, 2] = c[g - 1, 2]                                               # a repeated quote of a name that goes on
    before = {0: 0.0, 1: 7.0}
    dates, p, vol, other, e, done = cc.without_closed_days(d, {"open": c.copy(), "close": c}, v, {"rank": np.arange(len(d))}, event)
    assert done["moved"] == 1 and done["repeats_dropped"] == 1 and done["events_on_closed_days"] == 1
    assert cc.sessions_of(dates).all() and len(dates) == len(d) - 1 and (other["rank"] == np.delete(np.arange(len(d)), g)).all()
    assert p["close"][g, 0] == 0 and vol[g, 0] == 0 and np.isnan(p["close"][g + 1:, 0]).all() and e.tolist()[:3] == [g, g + 2, cc.NEVER]
    np.testing.assert_array_equal(p["close"][:, 2:], np.delete(c, g, axis=0)[:, 2:])
    x = bm.Prices(dates, np.arange(6).astype(str), p["open"], p["close"], vol, None, {}, np.ones(len(dates)))
    cc.check_events(x, e, before)
    with pytest.raises(AssertionError):
        cc.check_events(x, e, {0: 5.0})


def test_trading_on_a_closed_day_stops_the_repair():
    d, c, v, g = small()
    c[g, 1], v[g, 1] = 5, 10
    with pytest.raises(AssertionError):
        cc.without_closed_days(d, {"close": c}, v)


def test_board_reads_the_same_as_the_board_of_c12():
    p = bm.dry_prices(60, 900)
    a, b = cc.Board(p), cs.board_of(p)
    for k in ("vol", "fifth", "c", "normal", "signal", "year"):
        np.testing.assert_array_equal(getattr(a, k), getattr(b, k))
    x, y = (cs.strong(z, 100, 800)[0] for z in (a, b))
    pd.testing.assert_frame_equal(x, y)


def test_counts_of_what_was_touched():
    d, c, v, g = small(38)
    n = len(d) - 1
    old = pd.DataFrame({"t": [g - 3, g - 1, g + 2, g + 4, g + 25], "col": [0, 1, 2, 3, 4]})
    new = pd.DataFrame({"t": [g - 3, g - 1, g + 3, g + 9], "col": [0, 1, 3, 5]})
    money = np.full((n, 6), 5e6)
    money[g + 1, 2], money[g + 24, 4] = 2e5, np.nan
    counts, cross, per = cc.classify(old, new, d, d[cc.sessions_of(d)], money, np.ones((n, 6), bool), reps=50)
    x = counts.set_index("what")["candidates"]
    assert x["기존 후보 (C-12)"] == 5 and x["거래대금 조건을 잘못 통과"] == 2 and x["  휴장일 줄 때문"] == 1 and x["  그 종목의 가격이 빈 날 때문"] == 1
    assert x["휴장일 전날의 신호라 잘못 취소됨"] == 1 and x["고치면 없어지는 후보"] == 2 and x["고치면 새로 생기는 후보"] == 1 and x["고친 뒤의 후보"] == 4
    assert per["candidates_in_the_20_days"].tolist() == [2] and per["cancelled"].tolist() == [1] and cross["candidates"].sum() == 5
    top = counts.set_index("what").loc["거래대금 조건을 잘못 통과"]
    assert 0 <= top["orders_at_most_min"] <= top["orders_at_most_mean"] <= top["orders_at_most_max"] <= 2


def test_the_whole_count_on_a_small_panel(panels, monkeypatch):
    from lab import sell_fix_study as fx
    from lab import sell_study as ss
    monkeypatch.setattr(ss, "STRONG", .10)
    _, wrong = panels
    dates = pd.read_parquet(wrong / "close.parquet").index
    g = dates.get_loc(GHOSTS[1])
    table = pd.DataFrame({"symbol": ["10015"], "how": ["replace"], "at": [g - 1], "standard": [np.float32(3.0)], "assumed": [False], "bad": [False], "code": [574.0], "clear": [0]})
    for f in ("open", "high", "low", "close", "volume"):             # one name dies the evening before a closed day: the corrected bar stands on it
        x = pd.read_parquet(wrong / f"{f}.parquet")
        x.loc[x.index >= GHOSTS[1], "10015"] = 0.0 if f == "volume" else np.nan
        x.to_parquet(wrong / f"{f}.parquet")
    fix, stored, c12 = (wrong.parent / f"{k}.parquet" for k in ("fix", "stored", "signals"))
    table.to_parquet(fix)
    lists, _ = cs.eligibility(wrong, 0, None, top=8, chunk=7, log=lambda m: None)
    lists["known pool"].to_parquet(stored)
    p = fx.corrected(fx.load(wrong, stored), table, "standard")
    sig = cs.strong(cs.board_of(p), 0, len(dates) - 2)[0]
    assert len(sig) > 5
    sig.assign(symbol=p.symbols[sig["col"]]).to_parquet(c12)
    whole = cc.eligibility
    monkeypatch.setattr(cc, "eligibility", lambda *a: whole(*a, top=8))
    cc.count(wrong, stored, fix, c12, wrong.parent / "out", "test", log=lambda m: None)
    out = wrong.parent / "out" / "public" / "g140"
    x = pd.read_csv(out / "counts.csv").set_index("what")["candidates"]
    steps = pd.read_csv(out / "steps.csv").set_index("what")
    assert x["기존 후보 (C-12)"] == len(sig) == steps["candidates"].iloc[0] and x["고친 뒤의 후보"] == steps["candidates"].iloc[2]
    assert x["고친 뒤의 후보"] == len(sig) - x["고치면 없어지는 후보"] + x["고치면 새로 생기는 후보"]
    assert steps["eligible_cells_1994_on"].is_monotonic_decreasing and (out / "DONE").exists()
    import json
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["delisting_bars"]["events_on_closed_days"] == 1 and meta["delisting_bars"]["moved"] >= 1 and len(meta["calendar"]["closed_days_in_the_data"]) == 3
    signals = pd.read_parquet(c12)
    signals.iloc[1:].to_parquet(c12)
    with pytest.raises(SystemExit):
        cc.count(wrong, stored, fix, c12, wrong.parent / "out2", "test", log=lambda m: None)
