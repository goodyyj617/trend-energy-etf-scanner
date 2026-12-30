"""복기용 차트북 (U-01): 번호 · 배치 · 판정을 바꾸지 않고, 없는 가격을 만들지 않으며, 2024년 뒤를 그리지 않는지."""
import numpy as np
import pandas as pd
import pytest

from lab import capital_study as cs
from lab import winner_charts as wc
from lab import winner_review as wr
from lab import winner_study as ws
from scripts.winner_null import world


@pytest.fixture(scope="module")
def made():
    w = world(4, n=150, first="2010-06-01")
    w.s0 = int(np.searchsorted(w.p.dates, pd.Timestamp("2012-01-01")))
    return w, ws.outcomes(w, ws.place(ws.rows_of(w, ws.signals(w))))


def ended(w):
    col = int(np.flatnonzero(w.event < w.T - 1)[0])
    return col, int(w.event[col])


def test_the_line_continues_the_question_and_returns_are_closes(made):
    w, _ = made
    col, t = int(np.flatnonzero(w.event == cs.NEVER)[0]), 900
    a = wr.after(w, t, col)
    assert a["path"]["price"].iloc[0] == pytest.approx(wc.before(w, t, col)["price"].iloc[-1]) and a["sessions"] == 504 and not a["ended"] and not a["cut"]
    n = wr.numbers(a)
    c = w.p.close[:, col].astype(float)
    for h in wr.STEPS:
        assert n[h] == pytest.approx(c[t + h] / c[t] - 1)
    x = c[t:t + 505]
    assert n["rise"] == pytest.approx(x.max() / x[0] - 1) and n["drawdown"] == pytest.approx((x / np.maximum.accumulate(x) - 1).min())


def test_no_price_is_made_up_after_the_end_or_in_a_gap(made, monkeypatch):
    w, _ = made
    col, e = ended(w)
    t = e - 100
    seen, guess = {"code": 580, "dlret": -.6, "status": "nonzero"}, {"code": 580, "dlret": np.nan, "status": "missing S"}
    a, b = wr.after(w, t, col, seen), wr.after(w, t, col, guess)
    assert a["ended"] and a["last"] == 99 and a["path"]["price"][100:].isna().all() and a["closing"]["session"] == 100
    assert a["closing"]["observed"] and not b["closing"]["observed"]
    n, m = wr.numbers(a), wr.numbers(b)
    assert n[63] == m[63] and n[126] == n[504] == "종료"
    low = w.p.close.copy()
    low[e, col] = low[t, col] * .001
    has = w.has.copy()
    has[t + 63, col] = False
    monkeypatch.setattr(w.p, "close", low)
    monkeypatch.setattr(w, "has", has)
    assert wr.numbers(wr.after(w, t, col, seen))["low"] == pytest.approx(-.999) and wr.numbers(wr.after(w, t, col, guess))["low"] > -.99
    assert wr.numbers(wr.after(w, t, col, seen))[63] == "가격 없음"


def test_2024_is_named_and_not_drawn(made):
    w, _ = made
    col = int(np.flatnonzero(w.event == cs.NEVER)[0])
    a = wr.after(w, w.T - 1 - 260, col)
    n = wr.numbers(a)
    assert a["cut"] and a["sessions"] == 260 and not a["ended"] and len(a["path"]) == 261 and n[504] == "2024년" and isinstance(n[250], float)


def test_a_name_that_falls_silent_is_said_to_be_silent(made, monkeypatch):
    w, _ = made
    col, t = int(np.flatnonzero(w.event == cs.NEVER)[0]), 900
    has = w.has.copy()
    has[t + 150:t + 600, col] = False
    monkeypatch.setattr(w, "has", has)
    a = wr.after(w, t, col)
    n = wr.numbers(a)
    assert a["silent"] and a["last"] == 149 and not a["ended"] and not a["cut"] and n[250] == n[504] == "가격 없음"
    assert not wr.after(w, t + 700, col)["silent"]


def test_adjustments():
    close = np.full(10, 50.0)
    raw = np.r_[np.full(4, 100.0), np.nan, np.full(5, 50.0)]
    assert wr.adjustments(raw, close) == [(5, pytest.approx(2.0))]
    assert wr.adjustments(close * 1.01 ** np.arange(10), close) == []


def test_book_keeps_numbers_sides_and_verdicts(made, tmp_path):
    pytest.importorskip("matplotlib")
    w, d = made
    p = wc.make(w, d, {}, tmp_path)
    key = pd.read_csv(next(tmp_path.glob("*/blind_key.csv")), dtype=str).astype({"number": int, "winner_net250": float, "failure_net250": float})
    answers = pd.DataFrame({"number": key["number"], "choice": "A", "unsure": 1, "reason": "가상의 이유", "right": (key["winner_side"] == "A").astype(int)})
    wr.check_key(w, d, key, answers)
    for broken in (key.assign(winner_side=key["winner_side"].map({"A": "B", "B": "A"})), key.assign(winner_net250=key["winner_net250"] + .01), key.assign(winner_symbol=key["failure_symbol"])):
        with pytest.raises(SystemExit):
            wr.check_key(w, d, broken, None)
    with pytest.raises(SystemExit):
        wr.check_key(w, d, key, answers.assign(right=1 - answers["right"]))
    few = key.head(3)
    raw = pd.DataFrame(w.p.close, w.p.dates, w.p.symbols)
    out = wr.book(w, few, answers, {}, None, raw, tmp_path / "x.pdf")
    assert out["pages"] == out["answers"] == 3 and out["right"] == int((few["winner_side"] == "A").sum()) and (tmp_path / "x.pdf").stat().st_size > 10000
    assert len(p)
