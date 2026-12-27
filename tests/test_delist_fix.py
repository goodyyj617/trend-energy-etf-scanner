"""상장폐지 보정 (G137): 가상 원본으로 결함이 있는 패널을 만들고 보정표가 고친 패널과 같은지 본다."""
import numpy as np
import pandas as pd
import pytest

from lab import crsp, delist_fix as df

DAYS = pd.bdate_range("2001-01-02", "2001-12-31")


def rows(s, n, code=np.nan, dlret=0.0, empty=(), again=0, shrcd="11", p0=20.0):
    """n trading rows (the last one coded), empty rows `empty` sessions after it, then `again` rows with a price."""
    base = {"PERMNO": s, "SHRCD": "11", "EXCHCD": "1", "TICKER": s, "SICCD": "1", "SHROUT": 1000.0, "CFACPR": 1.0, "DLSTCD": np.nan, "DLRET": 0.0}
    out = []
    for i in range(n):
        p = p0 * 1.001 ** i
        out.append(base | {"date": DAYS[i], "PRC": p, "VOL": 100.0, "RET": .001, "RETX": .001, "OPENPRC": p * .99, "BIDLO": p * .98, "ASKHI": p * 1.02})
    out[-1] |= {"DLSTCD": code, "DLRET": dlret, "SHRCD": shrcd}
    for k in empty:
        out.append(base | {"date": DAYS[n - 1 + k], "PRC": np.nan, "VOL": np.nan, "RET": 0.0, "RETX": np.nan, "SHROUT": np.nan, "CFACPR": np.nan, "OPENPRC": np.nan, "BIDLO": np.nan, "ASKHI": np.nan})
    for k in range(again):
        out.append(base | {"date": DAYS[n + 9 + k], "PRC": p, "VOL": 100.0, "RET": 0.0, "RETX": 0.0, "OPENPRC": p, "BIDLO": p, "ASKHI": p})
    return out


CASES = {"1": dict(n=60, code=574., dlret=-.5), "2": dict(n=60, code=574., dlret=-.5, empty=(1,)), "3": dict(n=70, code=233., dlret=.25, empty=(1, 2, 30)),
         "4": dict(n=80, code=560., dlret=-1., empty=(1,)), "5": dict(n=80, code=580., dlret=0., empty=(3,)), "6": dict(n=60, code=574., dlret=-.5, empty=(1,), again=20),
         "7": dict(n=90, code=574., dlret=-.4, empty=(1,), shrcd="31"), "8": dict(n=len(DAYS)), "9": dict(n=60, code=584., dlret=0.), "10": dict(n=len(DAYS), code=574., dlret=-.4)}


@pytest.fixture
def made(tmp_path, monkeypatch):
    raw = pd.DataFrame(sum((rows(s, **c) for s, c in CASES.items()), []) + rows(crsp.SPY_PERMNO, len(DAYS)))
    raw.to_parquet(tmp_path / "CRSP_20010101_20051231.parquet")
    build = lambda: crsp.build_panel(tmp_path, top_n=50, daily=True, log=lambda m: None)
    right = build()
    with monkeypatch.context() as m:
        m.setattr(crsp, "drop_empty_tail", lambda x: x)       # the reader before the fix
        wrong = build()
    codes = wrong[1].set_index("symbol")["delist_code"].drop("10")   # its empty row lies in 2024: no code in the panel
    return raw, wrong[0], right[0], codes, right[1].set_index("symbol")["delist_code"], df.make_table(raw[raw["PERMNO"].isin(CASES) & raw["PERMNO"].ne("8")], wrong[0].close, wrong[0].open, wrong[0].volume, codes)


def test_kinds_and_prices(made):
    raw, wrong, right, codes, fixed_codes, t = made
    t = t.set_index("symbol")
    assert t["how"].to_dict() == {"1": "normal", "2": "replace", "3": "replace", "4": "replace", "5": "add", "6": "none", "7": "none", "9": "normal", "10": "none"}
    assert t.loc["3", "clear"] == 2 and t.loc["5", "clear"] == 1 and t.loc["4", "main"] == 0
    assert t.loc["2", "main"] == pytest.approx(20 * 1.001 ** 59 * .5, rel=1e-6)
    assert t.loc["5", "main"] == pytest.approx(t.loc["5", "base"]) and t.loc["5", "low"] == pytest.approx(t.loc["5", "base"] * .7)
    assert "가격이 다시" in t.loc["6", "why"] and "조건 밖" in t.loc["7", "why"] and "2024" in t.loc["10", "why"]
    assert codes[["2", "3", "4", "5"]].isna().all() and fixed_codes[["1", "2", "3", "4", "5"]].tolist() == [574, 574, 233, 560, 580]


def test_patch_equals_the_repaired_reader(made):
    raw, wrong, right, codes, _, t = made
    sym = list(wrong.close.columns)
    now = {f: getattr(wrong, f).to_numpy("float32") for f in ("open", "high", "low", "close")}
    new, done = df.patch(now, sym, t, "main")
    assert len(done) == 4
    for f, x in new.items():
        want = getattr(right, f).reindex(index=wrong.close.index, columns=sym).to_numpy("float32")
        np.testing.assert_allclose(x, want, rtol=1e-6)
        moved = ~((x == now[f]) | (np.isnan(x) & np.isnan(now[f])))
        assert set(np.array(sym)[moved.any(axis=0)]) <= {"2", "3", "4", "5"}
    twice, _ = df.patch(new, sym, t, "main")
    for f in new:
        np.testing.assert_array_equal(twice[f], new[f])
    last = {s: new["close"][np.isfinite(new["close"][:, j]), j][-1] for j, s in enumerate(sym)}
    assert last["3"] == pytest.approx(t.set_index("symbol").loc["3", "main"], rel=1e-6)      # nothing stands after the corrected bar


def test_low_scenario_touches_only_performance_zeros(made):
    _, wrong, _, _, _, t = made
    sym = list(wrong.close.columns)
    now = {"close": wrong.close.to_numpy("float32")}
    a, b = df.patch(now, sym, t, "main")[0]["close"], df.patch(now, sym, t, "low")[0]["close"]
    moved = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    assert set(np.array(sym)[moved.any(axis=0)]) == {"5", "9"} and moved.sum() == 2


def test_trades_read_the_corrected_end(made):
    """A trade held into the delisting is paid the corrected price once and is called 'delisted'; a trade sold before is unchanged."""
    from lab import bigmove_study as bm, edge_study as es, sell_study as ss
    _, wrong, _, _, _, t = made
    sym = [s for s in wrong.close.columns if s != "SPY"]
    get = lambda f: getattr(wrong, f)[sym].to_numpy("float32")
    def trades(close, open_, codes):
        pad = lambda x, v: np.vstack([x, np.full((300, x.shape[1]), v, "float32")])
        c, o, v = pad(close, np.nan), pad(open_, np.nan), pad(get("volume"), 0)
        dates = pd.bdate_range(DAYS[0], periods=len(c))
        p = bm.Prices(dates, np.array(sym), o, c, v, np.zeros(c.shape, bool), {}, np.ones(len(c)))
        b = object.__new__(es.Board)
        b.p, b.T, b.c = p, len(c), pd.DataFrame(c).ffill().to_numpy("float32")
        b.normal, b.last = np.isfinite(o) & (o > 0) & (v > 0), es.ps.last_rows(p)
        d = pd.DataFrame({"t": 40, "col": [sym.index(s) for s in ("2", "3", "4", "5")], "cost": .01, "sigma": .02})
        return ss.Trades(b, d, codes)
    old = trades(get("close"), get("open"), {})
    new_p = df.patch({"close": get("close"), "open": get("open")}, sym, t, "main")[0]
    new = trades(new_p["close"], new_p["open"], {s: 1 for s in ("2", "3", "4", "5")})
    base = t.set_index("symbol").loc[["2", "3", "4", "5"]]
    want = base["base"].to_numpy() * (1 + base["dlret"].to_numpy()) / new.entry - 1 - .01
    np.testing.assert_allclose(new.net[:, 60], want, rtol=1e-5)
    assert (new.end[:, 60] == ss.DELISTED).all() and (old.end[:, 60] == ss.UNFILLED).all()
    sold = old.end <= ss.WAITED
    np.testing.assert_array_equal(old.net[sold], new.net[sold])
    np.testing.assert_array_equal(old.path, new.path)
    assert new.net[2, 60] == pytest.approx(-1.01)
