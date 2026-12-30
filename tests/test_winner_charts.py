"""차트 50쌍 (C-13): 겹치는 사건 · 종목이 없는지, 가린 차트에 신호일 뒤의 자료나 이름이 들어가지 않는지, 채점이 합계만 내는지."""
import inspect

import numpy as np
import pandas as pd
import pytest

from lab import winner_charts as wc
from lab import winner_study as ws
from scripts.winner_null import world


@pytest.fixture(scope="module")
def made():
    w = world(4, n=150, first="2010-06-01")
    w.s0 = int(np.searchsorted(w.p.dates, pd.Timestamp("2012-01-01")))
    return w, ws.outcomes(w, ws.place(ws.rows_of(w, ws.signals(w))))


def test_pairs_share_no_event_and_no_name(made):
    w, d = made
    p = wc.choose(d, many=30)
    assert len(p) >= 20 and set(p["use"]) == {"open", "blind"} and p.equals(wc.choose(d, many=30))
    a, b = d.loc[p["winner"]], d.loc[p["failure"]]
    names = pd.concat([a["col"], b["col"]])
    assert not names.duplicated().any()
    assert (a["net250"] >= 1).all() and (b["net250"] <= -.3).all() and (a["fifth"].to_numpy() == b["fifth"].to_numpy()).all()
    assert (np.abs(a["t"].to_numpy() - b["t"].to_numpy()) <= wc.APART).all() and a["year"].value_counts().max() <= wc.PER_YEAR
    for _, g in p.groupby("use"):
        assert g["number"].tolist() == list(range(1, len(g) + 1))
    assert p["winner_side"].nunique() == 2


def test_a_blind_page_holds_nothing_after_the_signal(made, monkeypatch):
    w, d = made
    i = d.index[d["signal"] & (d["net250"] >= 1)][0]
    t, col = int(d.at[i, "t"]), int(d.at[i, "col"])
    x = wc.before(w, t, col)
    assert x["session"].tolist() == list(range(-251, 1)) and x["price"].iloc[-1] == pytest.approx(100) and set(x) == {"session", "price", "volume"}
    later = w.b.c.copy()
    later[t + 1:, col] = 1e9
    monkeypatch.setattr(w.b, "c", later)
    pd.testing.assert_frame_equal(x, wc.before(w, t, col))
    text = inspect.getsource(wc.draw_blind)
    assert "after(" not in text and "symbols" not in text and "dates" not in text and "net" not in text


def test_files_and_score(made, tmp_path):
    pytest.importorskip("matplotlib")
    w, d = made
    wc.make(w, d, {}, tmp_path / "c")
    files = sorted(f.relative_to(tmp_path / "c").as_posix() for f in (tmp_path / "c").rglob("*") if f.is_file())
    assert len(files) == 4 and sum("정답" in f for f in files) == 1
    key = pd.read_csv(next((tmp_path / "c").rglob("blind_key.csv")))
    raw = (tmp_path / "c" / "2_블라인드_30쌍.pdf").read_bytes()
    assert b"CreationDate" not in raw and not any(str(s).encode() in raw for s in key["winner_symbol"])
    sheet = pd.read_csv(tmp_path / "c" / "3_답안지.csv")
    assert len(sheet) == len(key) and sheet["choice"].isna().all()
    sheet["choice"] = key["winner_side"].str.lower()
    out = wc.score(key, sheet)
    assert out["right"] == out["answered"] == len(key) and set(out) == {"answered", "right", "chance_of_this_many_or_more"}
    half = pd.DataFrame({"number": range(1, 31), "winner_side": "A"})
    assert wc.score(half, pd.DataFrame({"number": range(1, 31), "choice": ["A"] * 20 + ["B"] * 10}))["chance_of_this_many_or_more"] == pytest.approx(.0493686, abs=1e-6)
