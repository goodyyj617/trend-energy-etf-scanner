"""52주 고가까지의 거리와 저장된 거래표 (C-15): 네 표를 가상 가격으로 점검한다. 비교값은 모두 한 줄씩 따로 계산한다."""
import json
from collections import defaultdict

import numpy as np
import pandas as pd
import pytest

from lab import high52_study as hs
from lab import winner_study as ws
from scripts.winner_null import world


@pytest.fixture(scope="module")
def w():
    x = world(4, n=120, first="2012-06-01")
    x.s0 = int(np.searchsorted(x.p.dates, pd.Timestamp("2014-06-02")))
    return x


@pytest.fixture(scope="module")
def rows(w):
    d = ws.outcomes(w, ws.place(ws.rows_of(w, ws.signals(w))))
    return d.assign(date=w.p.dates[d["t"]], symbol=w.p.symbols[d["col"]])


@pytest.fixture(scope="module")
def d(rows):
    return rows[hs.KEPT]


@pytest.fixture(scope="module")
def out(d):
    return hs.analyse(d)


def plain(d, name, h):
    """The evaluated rows as a list of dicts, chosen without the module."""
    flag, e, third = {"강세 신호": ("signal", "e_", "s_high"), "전체 적격": ("grid", "g_", "g_high")}[name]
    keep = []
    for r in d.to_dict("records"):
        if r[flag] and r["valid"] and r[f"net{h}"] == r[f"net{h}"] and r[f"{e}net{h}"] == r[f"{e}net{h}"]:
            keep.append({"t": r["t"], "col": r["col"], "year": r["year"], "month": r["month"], "D": round(float(r["high"]), 6), "third": r[third], "net": r[f"net{h}"], "rel": r[f"net{h}"] - r[f"{e}net{h}"], "fail": r[f"net{h}"] <= {60: -.2, 250: -.3}[h], "win": r[f"net{h}"] >= {60: .5, 250: 1}[h], "sigma": r["sigma"]})
    return keep


def test_the_input_has_no_names_and_no_other_feature():
    assert not {"symbol", "low", "before", "calm", "market", "r63", "er63", "te63", "jump"} & set(hs.KEPT)


def test_the_four_distances_and_their_edges():
    x = pd.Series([0.0, -4e-7, -1e-6, -.1, .9 - 1, -.100001, -.3, .7 - 1, -.300001, -.95])
    assert hs.band(x).tolist() == [hs.NEW, hs.NEW, hs.NEAR, hs.NEAR, hs.NEAR, hs.MIDDLE, hs.MIDDLE, hs.MIDDLE, hs.FAR, hs.FAR]
    assert hs.band(pd.Series([np.nan])).isna().all()


@pytest.mark.parametrize("name", list(hs.SAMPLES))
@pytest.mark.parametrize("h", hs.HORIZONS)
def test_the_ledger_by_hand(d, out, name, h):
    x = plain(d, name, h)
    for rule, gone in (("먼 1/3 제외", lambda r: r["third"] == -1), ("−10% 미만 제외", lambda r: r["D"] < -.1), ("−30% 미만 제외", lambda r: r["D"] < -.3)):
        a, b = [r for r in x if gone(r)], [r for r in x if not gone(r)]
        row = out["ledger"].query("sample == @name and horizon == @h and rule == @rule").iloc[0]
        assert (row["n"], row["n_removed"], row["n_kept"]) == (len(x), len(a), len(b))
        assert (row["fail_all"], row["fail_removed"], row["win_all"], row["win_removed"]) == (sum(r["fail"] for r in x), sum(r["fail"] for r in a), sum(r["win"] for r in x), sum(r["win"] for r in a))
        assert row["share_of_fail_removed"] == pytest.approx(sum(r["fail"] for r in a) / sum(r["fail"] for r in x))
        assert row["loss_avoided"] == pytest.approx(-sum(r["net"] for r in a if r["net"] < 0)) and row["gain_forgone"] == pytest.approx(sum(r["net"] for r in a if r["net"] > 0))
        mean = lambda z, k="net": sum(r[k] for r in z) / len(z)
        assert row["mean_all"] == pytest.approx(mean(x)) and row["mean_removed"] == pytest.approx(mean(a)) and row["mean_kept"] == pytest.approx(mean(b))
        assert row["rel_all"] == pytest.approx(mean(x, "rel")) and row["rel_kept"] == pytest.approx(mean(b, "rel"))
        assert row["with_cash"] == pytest.approx(sum(r["net"] for r in b) / len(x))
        month = defaultdict(list)
        for r in b:
            month[r["month"]].append(r["net"])
        filled = [sum(month[r["month"]]) / len(month[r["month"]]) if month[r["month"]] else 0.0 for r in a]
        assert row["with_others"] == pytest.approx((sum(r["net"] for r in b) + sum(filled)) / len(x)) and row["no_other_that_month"] == sum(not month[r["month"]] for r in a)
        assert row["loss_avoided"] - row["gain_forgone"] == pytest.approx(len(x) * (row["with_cash"] - row["mean_all"]))


def test_failures_that_later_became_winners(d, out):
    for name in hs.SAMPLES:
        a, b = ({(r["t"], r["col"]): r for r in plain(d, name, h)} for h in (60, 250))
        both = [(a[k], b[k]) for k in a if k in b]
        t = out["turned"].query("sample == @name")
        for rule, inside in (("모두", lambda r: True), ("−10% 미만 제외", lambda r: r["D"] < -.1)):
            z = t[(t["rule"] == rule) & (t["part"] == ("모두" if rule == "모두" else "제외한 거래"))].set_index(["at60", "at250"])["n"]
            assert z.sum() == sum(inside(p) for p, _ in both)
            assert z[("실패", "큰 승자")] == sum(inside(p) and p["fail"] and q["win"] for p, q in both)
            assert z[("그 사이", "실패")] == sum(inside(p) and not p["fail"] and not p["win"] and q["fail"] for p, q in both)


@pytest.mark.parametrize("name", list(hs.SAMPLES))
@pytest.mark.parametrize("h", hs.HORIZONS)
def test_the_choice_of_a_day_by_hand(d, out, name, h):
    days = defaultdict(list)
    for r in plain(d, name, h):
        days[r["t"]].append(r)
    for least in (2, 3):
        tops, rests, alls, n, tied = [], [], [], 0, 0
        for z in days.values():
            if len(z) < least:
                continue
            n += 1
            best = max(r["D"] for r in z)
            top, rest = [r["net"] for r in z if r["D"] == best], [r["net"] for r in z if r["D"] != best]
            alls.append(np.mean(top) - np.mean([r["net"] for r in z]))
            if rest:
                tops.append(np.mean(top)), rests.append(np.mean(rest))
            else:
                tied += 1
        row = out["choice"].query("sample == @name and horizon == @h and look == '전체' and at_least == @least").iloc[0]
        assert (row["days"], row["days_all_tied"], row["days_compared"]) == (n, tied, n - tied)
        assert row["top_net"] == pytest.approx(np.mean(tops)) and row["rest_net"] == pytest.approx(np.mean(rests))
        assert row["gap_net"] == pytest.approx(np.mean(tops) - np.mean(rests)) and row["over_random_net"] == pytest.approx(np.mean(alls))
    assert out["choice"].query("sample == @name and horizon == @h and look == '전체'")["one_candidate_days"].iloc[0] == sum(len(z) == 1 for z in days.values())


def test_periods_and_bands_add_up(d, out):
    for name in hs.SAMPLES:
        for h in hs.HORIZONS:
            x = plain(d, name, h)
            b = out["bands"].query("sample == @name and horizon == @h").set_index("band")
            assert b.loc[list(hs.BANDS), "n"].sum() == len(x) == b.loc["모두", "n"] and b.loc[list(hs.BANDS), "part_net"].sum() == pytest.approx(b.loc["모두", "mean"])
            far = [r for r in x if r["D"] < -.3]
            assert b.loc[hs.FAR, "n"] == len(far) and b.loc[hs.FAR, "fail"] == pytest.approx(np.mean([r["fail"] for r in far])) and b.loc[hs.FAR, "median"] == pytest.approx(np.median([r["net"] for r in far]))
            for look, inside in (("전체", lambda y: True), ("2014–2022", lambda y: 2014 <= y <= 2022), ("1998·1999·2020 제외", lambda y: y not in (1998, 1999, 2020))):
                z = [r for r in x if inside(r["year"])]
                near, away = [r for r in z if r["D"] >= -.1], [r for r in z if r["D"] < -.1]
                p = out["periods"].query("sample == @name and horizon == @h and look == @look").set_index("group")
                assert (p.loc["고가 10% 안", "n"], p.loc["10%보다 먼 곳", "n"]) == (len(near), len(away))
                g = out["gaps"].query("sample == @name and horizon == @h and look == @look and gap == '고가 10% 안 − 10%보다 먼 곳'").iloc[0]
                for k in ("net", "rel", "fail", "win"):
                    assert g[k] == pytest.approx(np.mean([r[k] for r in near]) - np.mean([r[k] for r in away]))
                    assert g[f"{k}_lo"] <= g[f"{k}_hi"]


def test_small_cells_are_only_counted():
    t = pd.DataFrame({"band": ["a", "b"], "n": [4, 5], "days": [3, 4], "mean": [.1, .2]})
    assert hs.hide(t)["mean"].isna().tolist() == [True, False] and hs.hide(t)["days"].tolist() == [3, 4]


def test_a_result_of_a_few_trades_has_no_mean(d, out):
    t = out["turned"]
    few = t[t["n"] < hs.SMALL]
    assert len(few[few["n"] > 0]) and few[["net60", "net250"]].isna().all().all()
    assert t[t["n"] >= hs.SMALL][["net60", "net250"]].notna().all().all() and t[t["n"] > 0]["of_at60"].notna().all()


def test_the_run_stops_when_c13_does_not_come_out_again(rows, d, out, tmp_path, monkeypatch):
    stored = tmp_path / "stored"
    stored.mkdir()
    ws.table_thirds(rows).to_csv(stored / "thirds.csv", index=False, float_format="%.6g")
    ws.table_features(rows, ws.Boot()).query("feature == 'high'").to_csv(stored / "features.csv", index=False, float_format="%.6g")
    rows.to_parquet(tmp_path / "rows.parquet")
    d.to_parquet(tmp_path / "in.parquet")
    monkeypatch.setattr(hs, "EXPECTED", {"rows": len(rows), **{name: len(plain(d, name, 250)) for name in hs.SAMPLES}})
    monkeypatch.setattr(hs, "LAST", 2100)
    key = hs.sha(tmp_path / "in.parquet")
    go = lambda k, to, rows_="rows.parquet", in_="in.parquet": hs.run(tmp_path / in_, k, tmp_path / rows_, stored, tmp_path / to, "test", log=lambda *_: None)
    with pytest.raises(SystemExit):
        go("0" * 64, "x")
    other = rows.copy()
    other.loc[other.index[5], "net60"] = .123
    other.to_parquet(tmp_path / "other.parquet")
    with pytest.raises(SystemExit):
        go(key, "x", "other.parquet")
    go(key, "o")
    public = tmp_path / "o" / "public"
    meta = json.loads((public / "meta.json").read_text(encoding="utf-8"))
    assert meta["equal"] == meta["compared_with_c13"] > 200 and not meta["trades_calculated"] and not meta["prices_read"]
    assert np.allclose(pd.read_csv(public / "ledger.csv")["with_others"], out["ledger"]["with_others"], rtol=1e-6)
    for f in public.glob("*.csv"):
        assert not {"col", "symbol", "t", "date"} & set(pd.read_csv(f).columns)
    with pytest.raises(SystemExit):
        go(key, "o")
    bad = pd.read_csv(stored / "thirds.csv")
    i = bad.index[(bad["feature"] == "high") & (bad["horizon"] == 60)][0]
    bad.loc[i, "mean"] += 1e-4
    bad.to_csv(stored / "thirds.csv", index=False)
    with pytest.raises(SystemExit):
        go(key, "y")
    assert not (tmp_path / "y").exists()


def test_the_figures_come_from_the_tables(out, tmp_path):
    pytest.importorskip("matplotlib")
    from lab import high52_figures as hf
    for k, t in out.items():
        t.to_csv(tmp_path / f"{k}.csv", index=False)
    hf.write_figures(tmp_path, tmp_path / "f", "가상 가격")
    assert len(list((tmp_path / "f").glob("*.png"))) == 5
