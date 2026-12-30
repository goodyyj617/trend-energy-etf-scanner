import numpy as np
import pandas as pd
import pytest

from lab import experience_study as ex
from lab import opportunity_study as op
from lab import wave_index as wi
from lab import wave_study as wv


def brute(x, t):
    """The definition word by word: from each extreme look for the first close one ruler back from the best close so far."""
    n, out = len(x), []
    s = next((i for i in range(n) if x[i] >= min(x[:i + 1]) + t or x[i] <= max(x[:i + 1]) - t), None)
    if s is None:
        return out
    up = x[s] >= min(x[:s + 1]) + t
    a = int(np.argmin(x[:s + 1]) if up else np.argmax(x[:s + 1]))
    while True:
        z = x[a:] if up else -x[a:]
        q = int(np.argmax(z >= z[0] + t))
        r = next((i for i in range(q + 1, len(z)) if z[i] <= z[q:i + 1].max() - t), None)
        b = q + int(np.argmax(z[q:r]))
        out.append((up, a, a + q, a + b, -1 if r is None else a + r))
        if r is None:
            return out
        up, a = not up, a + b


@pytest.mark.parametrize("seed", range(6))
def test_waves_are_those_of_the_definition(seed):
    x, t = np.cumsum(np.random.default_rng(seed).normal(0, .03, 700)), np.log1p(.1)
    got = wv.zigzag(x.tolist(), [t] * len(x))
    assert got == brute(x, t) and len(got) > 10
    assert all(p[3] == n[1] and p[4] == n[2] and p[0] != n[0] for p, n in zip(got, got[1:]))            # one ends where the next begins


def test_rise_and_fall_are_treated_alike():
    x = np.cumsum(np.random.default_rng(1).normal(0, .03, 500))
    a, b = (wv.zigzag(y.tolist(), [np.log1p(.05)] * 500) for y in (x, -x))
    assert [w[1:] for w in a] == [w[1:] for w in b] and [w[0] for w in a] == [not w[0] for w in b]


def test_a_wave_does_not_go_on_below_its_own_start():
    ruler = [.05, .05, .05, .30, .30, .30, .30, .30]                                       # the stock became wild on the way
    z = wv.zigzag([.10, 0, .02, .06, .03, -.01, -.02, -.03], ruler)
    assert z[1][:5] == (True, 1, 3, 3, 5)


def one(closes, volume=None, eligible=None, names=1):
    c = np.asarray(closes, "float32")[:, None]
    T = len(c)
    o = np.vstack([c[:1], c[:-1]]).astype("float32")
    v = np.full((T, 1), 1e6, "float32") if volume is None else np.asarray(volume, "float32")[:, None]
    el = np.ones((T, 1), bool) if eligible is None else eligible[:, None]
    return op.Market(pd.bdate_range("2001-01-01", periods=T), np.array(["A"]), o, c, c, c, v, el, np.ones((T, 1), int), np.empty(0), np.ones((T, 1), "float32"))


def test_left_is_counted_from_the_evening_and_from_the_next_open():
    c = np.r_[np.full(70, 100.0), 90, 80, 84, 88.5, 95, 100, 104, 90, 80, 100]
    m = one(c)
    m.open[74, 0] = 92                                                                      # the open after the confirmation at 88.5
    d = wv.waves(m, "10%", np.array([False]))
    w = d[(d["a"] == 71) & d["up"]].iloc[0]
    assert (w["q"], w["b"], w["r"]) == (73, 76, 77)
    assert np.isclose(np.expm1(w["left"]), 104 / 88.5 - 1) and np.isclose(np.expm1(w["left_open"]), 104 / 92 - 1) and np.isclose(np.expm1(w["size"]), .3)


def test_a_quote_is_no_price_and_a_long_stop_cuts_the_wave():
    c = np.r_[np.full(70, 100.0), 80, 90, 100, np.full(12, 100.0), 150, 120, 160]
    v = np.full(len(c), 1e6)
    v[73:85] = 0
    d = wv.waves(one(c, v), "10%", np.array([False]))
    assert (d["seg"].tolist().count(0), d[d["seg"] == 0]["state"].iloc[-1]) == (2, 1)       # up and unfinished when trading stopped
    assert d[d["seg"] == 1]["a"].min() == 85 and d[d["seg"] == 1]["first"].iloc[0]
    v[73:85] = 1e6
    v[75] = 0
    c[75] = 500                                                                             # a quote far away
    assert wv.waves(one(c, v), "10%", np.array([False]))["size"].max() < np.log(3)


def test_running_waves_are_counted_and_left_out():
    c = np.r_[np.full(70, 100.0), 80, 100, 130]
    d = wv.waves(one(c), "10%", np.array([False]))
    assert d["state"].iloc[-1] == 3 and not len(wv.counted(d))
    assert wv.waves(one(c), "10%", np.array([True]))["state"].iloc[-1] == 2


def test_only_the_price_up_to_the_evening_decides_a_confirmation():
    m = op.dry_market(names=8, sessions=800)
    full = [wv.waves(m, r, np.zeros(8, bool)) for r in wv.RULERS]
    cut = op.Market(m.dates[:500], m.symbols, *(getattr(m, k)[:500] for k in ("open", "high", "low", "close", "volume", "eligible", "fifth", "vol", "rank")))
    for a, r in zip(full, wv.RULERS):
        b = wv.waves(cut, r, np.zeros(8, bool))
        key = ["col", "up", "a", "q", "done"]
        assert a.loc[a["q"] < 500, key].reset_index(drop=True).equals(b[key].reset_index(drop=True))


def test_what_stood_before_is_counted_by_hand():
    #   high 100, low 80, rise to 90 undone by 70, rise to 80 not undone (75 holds), then the big one
    c = np.r_[np.full(130, 100.0), 80, 90, 70, 80, 72, 110, 90]
    m = one(c)
    x = wv.earlier(wv.waves(m, "10%", np.array([False])), m).set_index("a")
    big = x.loc[134]
    assert (big["ups"], big["undone"], big["downs"]) == (2, 1, 3)                           # falls to 80, 70 and 72
    assert np.isclose(big["fall"], -.28)


def test_a_run_of_small_rises_ends_with_the_big_one():
    d = pd.DataFrame({"col": 0, "seg": 0, "up": True, "first": False, "known": True, "state": 0, "size": np.log1p([.12, .11, .4, .13, .6, .12]), "swing": .1, "a": [10, 20, 30, 40, 50, 60], "b": [12, 22, 35, 42, 58, 62], "fifth": 1, "year": 2000})
    x = wv.runs(d, .3, "10%")
    assert x["k"].tolist() == [0, 1, 2, 0, 1, 0] and x["hit"].tolist() == [False, False, True, False, True, False]
    assert x["gap"].iloc[4] == 15


def test_the_reason_comes_from_the_code_only():
    assert [wv.reason_of(c) for c in (231, 331, 470, 500, 501, 520, 552, 570, 573, 574, 580, np.nan, 100)] == ["합병", "기타", "기타", "미확인", "기타", *["부실 · 요건 미달"] * 2, "기타", "기타", *["부실 · 요건 미달"] * 2, "미확인", "미확인"]
    m = op.dry_market(names=20, sessions=1100)
    m.close[800:, 1:5] = np.nan
    f = pd.DataFrame({"symbol": m.symbols[[1, 2, 3]], "how": "normal", "code": [233, 574, 231], "at": [799, 799, 600], "status": ["zero", "missing S", "zero"], "dlret": [0.0, 0.0, 0.0]})
    e = wv.endings(m, f, m.dates)
    assert e["reason"].tolist()[1:5] == ["합병", "부실 · 요건 미달", "미확인", "미확인"] and e["ended"].iloc[1:5].all()
    assert e["why_unknown"].iloc[3] == "코드의 날짜가 마지막 거래와 어긋남" and np.isnan(e["paid"].iloc[2]) and e["paid"].iloc[1] == 0


def test_kinds_and_subjects_overlap_and_old_charts_are_found_again():
    m = op.dry_market(names=200, sessions=1100)
    x, _, _ = op.every_day(m, lambda _: None)
    d = ex.rows(m, lambda _: None)
    t = 400
    key = pd.DataFrame({"number": [1, 2], "winner_side": ["B", "A"], "winner_symbol": m.symbols[[9, 11]], "winner_date": [m.dates[t].date()] * 2, "failure_symbol": m.symbols[[10, 12]], "failure_date": [m.dates[t].date()] * 2})
    c = wi.cards(m, d, x, key, wv.endings(m, pd.DataFrame({"symbol": [], "at": []}), m.dates))
    assert (c["file"] == "블라인드").sum() == 4 and c[c["file"] == "블라인드"]["place"].tolist() == ["A", "B", "A", "B"]
    idx, _ = ex.charts60(d, x)
    old = c[c["file"] == "60장"]
    assert old["page"].tolist() == idx["쪽"].tolist() and ex.describe(old)["유형"].tolist() == idx["유형"].tolist()
    assert c[c["file"] == "사례집"]["page"].min() == 5                                      # two index tables of two pages stand before the charts
    s = np.stack(list(wi.subjects(c).values()))
    assert (s.sum(axis=0) > 1).any()
