"""lab/edge_confirm.py: the three questions against a slow, separate reading of the same prices."""
import json

import numpy as np
import pandas as pd
import pytest

from lab import bigmove_study as bm
from lab import edge_confirm as ec
from lab import edge_study as es


def jumpy(n=160, sessions=1300, seed=11):
    """Daily bars with fat tails, a delisted name, and sessions without a trade."""
    rng = np.random.default_rng(seed)
    vol = rng.uniform(0.01, 0.035, n)
    r = rng.standard_t(3, (sessions, n)) * vol / np.sqrt(3) + 0.0003
    c = 20 * np.exp(np.cumsum(r, axis=0))
    o = np.vstack([c[:1], c[:-1]]) * np.exp(rng.normal(0, 0.004, c.shape))
    v = rng.lognormal(12, 0.4, c.shape)
    quiet = rng.random(c.shape) < 0.002
    v[quiet] = 0
    o[quiet] = np.nan
    end = 900
    c[end:, 0] = o[end:, 0] = v[end:, 0] = np.nan
    dates = pd.bdate_range("1993-06-01", periods=sessions)
    el = np.isfinite(c) & (np.arange(sessions)[:, None] > 130)
    rank = np.broadcast_to(np.arange(1, n + 1) * 18.0, c.shape).astype("float32")
    return bm.Prices(dates, np.array([f"S{i:03d}" for i in range(n)]), o.astype("float32"), c.astype("float32"), v.astype("float32"), el, {},
                     100 * np.exp(np.cumsum(rng.normal(0, 0.01, sessions))), rank)


def board(p, **k):
    none = np.full(p.close.shape, np.nan, "float32")
    return es.Board(p, none, none, *bm.volatility(p), **k)


@pytest.fixture(scope="module")
def made():
    p = jumpy()
    b = board(p)
    return p, b, *ec.collect(b, 0)


def slow_outcome(p, t, j, h=20):
    c = pd.Series(p.close[:, j].astype(float)).ffill().to_numpy()
    return c[t + h] / float(p.open[t + 1, j]) - 1


def slow_mean(p, b, t, names, h=20):
    x = [slow_outcome(p, t, j, h) for j in names if np.isfinite(p.open[t + 1, j]) and p.volume[t + 1, j] > 0]
    return np.mean(x)


def test_each_event_and_its_numbers_match_a_slow_reading(made):
    p, b, d, _, _ = made
    rng = np.random.default_rng(1)
    for q in ec.QUESTIONS:
        e = d[(d["question"] == q) & ((q != "Q3") | (d["high"] >= ec.NEAR))]
        assert len(e) > 30, q
        for r in e.iloc[rng.integers(0, len(e), 25)].itertuples():
            c = pd.Series(p.close[:, r.col].astype(float)).ffill().to_numpy()
            t = r.t
            if q == "Q1":
                w = c[t - 59:t + 1]
                low = t - 59 + int(w.argmin())
                assert c[t] >= 1.2 * c[low] * (1 - 1e-6) and c[t - 1] < 1.2 * c[t - 60:t].min() * (1 + 1e-6)
                g = np.diff(np.log(c[low:t + 1]))
                assert r.one == (g.max() / g.sum() >= 0.5) and r.speed == t - low
            elif q == "Q2":
                w = c[t - 59:t + 1]
                top = t - 59 + int(w.argmax())
                low = top - 60 + int(c[top - 60:top + 1].argmin())
                assert c[t] <= 0.9 * c[top] * (1 + 1e-6) and c[top] >= 1.3 * c[low] * (1 - 1e-6)
                g = np.diff(np.log(c[low:top + 1]))
                assert r.one == (g.max() / g.sum() >= 0.25) and r.length == top - low
            else:
                assert c[t] >= 1.1 * c[t - 1] * (1 - 1e-6) and c[t] >= 0.98 * c[max(0, t - 251):t + 1].max() * (1 - 1e-6)
            assert r.ret20 == pytest.approx(slow_outcome(p, t, r.col), abs=1e-5)
            mates = np.flatnonzero(p.eligible[t] & (b.fifth[t] == b.fifth[t, r.col]))
            assert r.rel20 == pytest.approx(r.ret20 - slow_mean(p, b, t, mates), abs=1e-5)
            if q == "Q3":
                far = np.array([(lambda z: z[-1] / np.nanmax(z) - 1)(pd.Series(p.close[max(0, t - 251):t + 1, j].astype(float)).ffill().to_numpy()) for j in mates])
                third = np.ceil(pd.Series(far).rank(pct=True).to_numpy() * 3)
                same = mates[third == third[mates == r.col][0]]
                assert r.beside20 == pytest.approx(r.ret20 - slow_mean(p, b, t, same), abs=1e-4)
                assert r.cell_n == sum(p.volume[t + 1, j] > 0 and np.isfinite(p.open[t + 1, j]) for j in same)


def test_question_one_is_the_weighted_difference_inside_cells(made):
    d = made[2]
    e = d[d["question"] == "Q1"]
    num = den = 0.0
    for _, g in e.groupby([pd.cut(e["rise"], [-1, .225, .25, .3, .4, 99], right=False), "fifth", pd.cut(e["speed"], [-1, 5, 10, 20, 40, 99])], observed=True):
        a, z = g.loc[g["one"], "rel20"], g.loc[~g["one"], "rel20"]
        if len(a) and len(z):
            w = len(a) * len(z) / (len(a) + len(z))
            num, den = num + w * (a.mean() - z.mean()), den + w
    assert ec.questions(d).set_index("question").loc["Q1", "difference"] == pytest.approx(num / den, abs=1e-9)


def test_a_closed_market_tomorrow_removes_no_signal_and_moves_none(made):
    """G134: whether a stock trades on the next session is not known at the close."""
    p, b, d, _, funnel = made
    for q in ("Q1", "Q2", "Q3"):
        e = d[d["question"] == q].iloc[0]
        o, v = p.open.copy(), p.volume.copy()
        o[e["t"] + 1, e["col"]], v[e["t"] + 1, e["col"]] = np.nan, 0
        p2 = bm.Prices(p.dates, p.symbols, o, p.close, v, p.eligible, {}, p.spy, p.cap_rank)
        d2, _, f2 = ec.collect(board(p2), 0)
        a, z = (set(map(tuple, x.loc[x["question"] == q, ["t", "col"]].to_numpy())) for x in (d, d2))
        assert a - z == {(e["t"], e["col"])} and not z - a
        count = lambda f: f[f["question"] == ("+10% 날 전체" if q == "Q3" else q)]["n"].sum()
        assert count(funnel) == count(f2)
    late = funnel[funnel["what"].str.contains("2023년")]
    assert late["n"].sum() > 0


def test_a_delisted_name_keeps_its_last_close(made):
    p, b, d, _, _ = made
    t = 899 - 10
    assert b.live[t, 0] and b.fwd[20][t, 0] == pytest.approx(p.close[899, 0] / p.open[t + 1, 0] - 1, abs=1e-5)
    assert not b.live[899, 0] and b.why_not(np.array([899]), np.array([0]))[0].startswith("다음 거래일 전에")


def test_a_planted_answer_is_read_with_its_sign():
    rng = np.random.default_rng(4)
    n = 6000
    base = {"t": np.arange(n), "col": 0, "q": rng.integers(0, 120, n), "y": 1994 + rng.integers(0, 30, n), "cell": rng.integers(0, 40, n), "one": rng.random(n) < 0.4}
    x = rng.normal(0, 0.1, n)
    d = pd.concat([pd.DataFrame(base | {"question": "Q1", "rel20": x - 0.02 * base["one"]}), pd.DataFrame(base | {"question": "Q2", "rel20": x}),
                   pd.DataFrame(base | {"question": "Q3", "rel20": x, "beside20": x - 0.02, "high": -0.01})], ignore_index=True)
    a = ec.questions(d).set_index("question")["answer"]
    assert a["Q1"].startswith("예상 방향") and a["Q2"] == "구간이 0을 포함" and a["Q3"].endswith("예상과 반대")


def test_it_reads_the_groups_it_is_given_and_runs_once(made, tmp_path, monkeypatch):
    asked = []
    monkeypatch.setattr(es, "load_group", lambda panel, eligible, k: asked.append(k) or made[0])
    monkeypatch.setattr(ec, "find_spec", lambda name: None)     # CI has no matplotlib
    call = lambda how, out: ec.main([how, "--panel", str(tmp_path), "--eligible", "y", "--out", str(tmp_path / out)])
    call("--rehearse", "a")
    assert asked == [0]
    public = tmp_path / "a" / "public"
    q = pd.read_csv(public / "questions.csv")
    assert len(q) == 3 and (q["low"] < q["high"]).all()
    assert {"changed_by_g134.csv", "funnel.csv", "sides.csv", "effects.csv", "exclusion.csv", "years.csv", "days.csv", "spread.csv", "coverage.csv"} <= {f.name for f in public.glob("*.csv")}
    for f in public.glob("*.csv"):
        assert "S00" not in f.read_text(encoding="utf-8")
    monkeypatch.setattr(ec, "table_effects", lambda d: pd.DataFrame({"a": []}))
    asked.clear()
    call("--confirm", "b")
    assert asked == list(range(1, 10))
    assert json.loads((tmp_path / "b" / "public" / "meta.json").read_text(encoding="utf-8"))["sample"] == "groups 1-9 of 10"
    with pytest.raises(SystemExit):
        call("--confirm", "b")
    # an interrupted run reads only what is missing and gives the same numbers
    first = (tmp_path / "b" / "public" / "questions.csv").read_text(encoding="utf-8")
    (tmp_path / "b" / "public" / "questions.csv").unlink()
    (tmp_path / "b" / "private" / "group_7.json").unlink()
    asked.clear()
    call("--confirm", "b")
    assert asked == [7] and (tmp_path / "b" / "public" / "questions.csv").read_text(encoding="utf-8") == first
