"""사건 차트북 1호 (lab/chartbook_study.py, DECISIONS 106): 가짜 자료로만 확인한다."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from lab import chartbook_study as cb
from src.features import compute_symbol_features


def test_registered_values():
    assert cb.EVENTS == {"V2": ("g_ret_z5", 2.5, "5일 급등"), "V6": ("g_contraction_break", 20, "수축 뒤 돌파")}
    assert (cb.START, cb.END) == ("1994-01-01", "2023-12-31")  # 2024년은 읽지 않는다
    assert cb.TOUCH == {"t60": (60, 0.20, -0.10), "t20": (20, 0.10, -0.05)}
    assert cb.HORIZONS == (5, 20, 60) and cb.EPISODE_GAP == 20 and cb.SEED == 20261221
    assert "same_day" in cb.CLASSES and "same_day" in cb.CLASS_KO


def test_trend_energy_matches_scanner_formula():
    rng = np.random.default_rng(0)
    close = pd.Series(50 * np.exp(np.cumsum(rng.normal(0.001, 0.02, 300))))
    g = pd.DataFrame({"date": pd.bdate_range("2020-01-01", periods=300), "close": close, "high": close * 1.01,
                      "low": close * 0.99, "volume": 1e6})
    ref = compute_symbol_features(g)
    for n in (20, 63):
        r, er, te = cb.trend_energy(close.to_frame("x"), n)
        np.testing.assert_allclose(r["x"].to_numpy(), ref[f"r{n}"].to_numpy(), equal_nan=True)
        np.testing.assert_allclose(er["x"].to_numpy(), ref[f"er{n}"].to_numpy(), equal_nan=True)
        np.testing.assert_allclose(te["x"].to_numpy(), ref[f"te{n}"].to_numpy(), equal_nan=True)
    flat = pd.DataFrame({"x": [10.0] * 30})
    assert cb.trend_energy(flat, 20)[1]["x"].isna().all()  # 움직임이 없으면 ER은 비어 있다


def _touch(o, hi, lo, up=0.20, down=-0.10):
    return cb.first_touch(np.array([o], float), np.array([hi], float), np.array([lo], float), np.array([100.0]), up, down)[0]


def test_first_touch_classes():
    assert _touch([100, 101, 105], [103, 121, 106], [99, 100, 104]) == "up_first"
    assert _touch([100, 99, 95], [101, 100, 125], [98, 89, 94]) == "down_first"
    assert _touch([100, 101, 102], [105, 106, 107], [95, 96, 97]) == "neither"
    # 같은 날 두 기준에 모두 닿았고 시가는 둘 사이: 일봉으로는 순서를 알 수 없다
    assert _touch([100, 100, 100], [101, 125, 101], [99, 85, 99]) == "same_day"
    # 같은 날 모두 닿았지만 시가가 이미 한쪽을 넘었으면 그쪽이 먼저다
    assert _touch([100, 122, 100], [101, 125, 101], [99, 85, 99]) == "up_first"
    assert _touch([100, 88, 100], [101, 125, 101], [99, 85, 99]) == "down_first"
    # 먼저 닿은 날이 다르면 같은 날 규칙은 쓰이지 않는다
    assert _touch([100, 100, 100], [121, 125, 101], [99, 85, 99]) == "up_first"


def _tables(n=140, seed=1):
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-01", periods=n)
    close = 40 * np.exp(np.cumsum(rng.normal(0.0005, 0.02, size=(n, 2)), axis=0))
    open_ = np.vstack([close[:1], close[:-1]])
    high, low = np.maximum(open_, close) * 1.01, np.minimum(open_, close) * 0.99
    mk = lambda a: pd.DataFrame(a.copy(), index=dates, columns=["A", "B"])
    return {"open": mk(open_), "high": mk(high), "low": mk(low), "close": mk(close), "volume": mk(np.full((n, 2), 1e6))}


def test_measure_reference_is_next_open_and_same_day_is_marked():
    tb = _tables()
    t = 60
    for f in ("open", "high", "low", "close"):
        tb[f].iloc[t + 1:, 0] = 100.0
    tb["close"].iloc[t, 0] = 96.0               # 갭 = 100 / 96 - 1
    tb["high"].iloc[t + 3, 0], tb["low"].iloc[t + 3, 0] = 125.0, 85.0   # 셋째 날에 +20%, -10% 모두 닿음
    tb["close"].iloc[t + 20, 0] = 110.0
    m = cb.measure(tb, np.array([t]), np.array([0])).iloc[0]
    assert m["entry_ok"] and m["gap"] == pytest.approx(100 / 96 - 1)
    assert m["t60"] == "same_day" and m["t20"] == "same_day"
    assert m["ret20"] == pytest.approx(0.10) and m["up60"] == pytest.approx(0.25) and m["down60"] == pytest.approx(-0.15)
    assert m["peak_day60"] == 3 and not m["ended60"]


def test_measure_no_entry_and_ended_series():
    tb = _tables()
    t = 60
    for f in ("open", "high", "low", "close"):
        tb[f].iloc[t + 1:, 0] = np.nan           # 다음 날 시가가 없다
        tb[f].iloc[t + 31:, 1] = np.nan          # 30거래일 뒤 시계열이 끝난다
    m = cb.measure(tb, np.array([t, t]), np.array([0, 1]))
    assert not m["entry_ok"].iloc[0] and m["t60"].iloc[0] == "no_entry" and np.isnan(m["ret60"].iloc[0])
    assert m["entry_ok"].iloc[1] and m["ended60"].iloc[1] and not m["ended20"].iloc[1]
    last = tb["close"].iloc[t + 30, 1] / tb["open"].iloc[t + 1, 1] - 1
    assert m["ret60"].iloc[1] == pytest.approx(last)   # 끝난 시계열은 마지막 종가까지


def test_episodes_merge_repeats_within_gap():
    raw = pd.DataFrame({"kind": ["V2"] * 5 + ["V6"], "symbol": ["A", "A", "A", "A", "B", "A"], "t": [10, 25, 31, 52, 12, 15]})
    eps = cb.episodes(raw)
    got = sorted(zip(eps["kind"], eps["symbol"], eps["t"]))
    # A: 10 유지, 25(15일 뒤) 묶임, 31(유지된 10에서 21일 뒤) 유지, 52(31에서 21일 뒤) 유지
    assert got == [("V2", "A", 10), ("V2", "A", 31), ("V2", "A", 52), ("V2", "B", 12), ("V6", "A", 15)]


def test_card_window_keeps_past_and_future_apart():
    tb = _tables()
    t = 125
    win = cb.card_window(tb, "A", t)
    assert win["past"]["x"].max() == 0 and win["future"]["x"].min() == 1
    assert win["past"]["close"][-1] == pytest.approx(100.0)   # 사건일 종가 = 100: 절대 가격 수준이 드러나지 않는다
    changed = {k: v.copy() for k, v in tb.items()}
    for f in ("open", "high", "low", "close", "volume"):
        changed[f].iloc[t + 1:] = changed[f].iloc[t + 1:] * 3.0
    again = cb.card_window(changed, "A", t)
    for k, v in win["past"].items():
        np.testing.assert_array_equal(v, again["past"][k])


def test_blind_card_does_not_change_with_the_future():
    pytest.importorskip("matplotlib")
    import io
    plt = cb._plt()
    tb = _tables()
    t = 125
    row = {"card": 1, "kind": "V2", "symbol": "A", "date": tb["close"].index[t], "group": "top", "pair": 1, "name": "ALPHA",
           "r20": 0.2, "r63": 0.3, "er20": 0.5, "er63": 0.4, "te20": 0.1, "te63": 0.12, "dist_high252": -0.02,
           "rel_volume": 2.0, "cap_rank": 700.0, "spy_above_200": True, "gap": 0.01, "ret60": 0.4, "up60": 0.5,
           "peak_day60": 9, "down60": -0.05, "t60": "up_first", "ended60": False}

    def image(tables, blind):
        fig, axes = plt.subplots(4, 1, figsize=(8, 9))
        cb.draw_card(axes, cb.card_window(tables, "A", t), row, blind)
        texts = " ".join([ax.get_title(loc=loc) for ax in axes for loc in ("left", "center", "right")]
                         + [tx.get_text() for ax in axes for tx in ax.texts])
        xlim = axes[0].get_xlim()
        buf = io.BytesIO()
        fig.savefig(buf, format="raw", dpi=50)
        plt.close(fig)
        return buf.getvalue(), texts, xlim

    changed = {k: v.copy() for k, v in tb.items()}
    for f in ("open", "high", "low", "close"):
        changed[f].iloc[t + 1:] = changed[f].iloc[t + 1:] * 5.0
    blind_a, text, xlim = image(tb, True)
    blind_b, _, _ = image(changed, True)
    assert blind_a == blind_b                      # 미래를 바꿔도 가린 카드는 픽셀까지 같다
    assert xlim[1] <= 2                            # 가로축이 사건일에서 끝난다
    assert "카드 01" in text and "r20" in text     # 머리말은 사건일까지의 값만
    for leak in ("ALPHA", str(tb["close"].index[t].date()), "상위", "하위", "60일 뒤", "갭"):
        assert leak not in text
    shown_a, shown_text, shown_xlim = image(tb, False)
    assert shown_a != image(changed, False)[0] and shown_xlim[1] > cb.POST and "ALPHA" in shown_text


def test_dry_pipeline_public_outputs_have_no_stock_rows(tmp_path):
    pytest.importorskip("pyarrow")
    out = tmp_path / "run"
    stages = "detect,measure,report"
    cb.main(["--dry", "--out", str(out), "--stage", stages])
    counts = pd.read_csv(out / "public" / "counts.csv", encoding="utf-8-sig")
    assert set(counts["event"]) == {"V2", "V6"} and (counts["episodes"] <= counts["raw_first_day_signals"]).all()
    touch = pd.read_csv(out / "public" / "touch.csv", encoding="utf-8-sig")
    assert {"up_first", "down_first", "same_day", "neither"} <= set(touch.columns)   # 순서 불명은 따로 센다
    np.testing.assert_allclose(touch[["up_first", "down_first", "same_day", "neither"]].sum(axis=1), 1.0)
    for f in (out / "public").glob("*.csv"):       # 공개 폴더에는 종목·날짜 단위 행이 없다
        cols = set(pd.read_csv(f, nrows=1, encoding="utf-8-sig").columns)
        assert not cols & {"symbol", "permno", "date", "t"}, f.name
    ev = pd.read_parquet(out / "private" / "events.parquet")
    assert {"symbol", "t", "gap", "ret60", "t60", "te20", "er20"} <= set(ev.columns)
    assert pd.DatetimeIndex(ev["date"]).max() <= pd.Timestamp(cb.END)
    # 60일을 다 관찰한 사건과 중간에 끝난 사건을 나눈 표: 두 구분의 건수 합 = 전체, 비율 합 = 1
    win = pd.read_csv(out / "public" / "paths_by_window.csv", encoding="utf-8-sig")
    assert set(win["window"]) <= {cb.WINDOW_FULL, cb.WINDOW_ENDED}
    whole = touch[touch["rule"].str.contains("60일")].set_index("kind")["n"]
    pd.testing.assert_series_equal(win.groupby("kind")["n"].sum(), whole, check_names=False)
    tw = pd.read_csv(out / "public" / "touch_by_window.csv", encoding="utf-8-sig")
    np.testing.assert_allclose(tw[["up_first", "down_first", "same_day", "neither"]].sum(axis=1), 1.0)
    assert (out / "public" / "summary_window.md").exists()
    # 집계만 다시 돌릴 때는 패널이 필요 없고(저장된 사건 표만 읽음) 같은 표가 나온다
    before = (out / "public" / "touch.csv").read_bytes()
    cb.main(["--out", str(out), "--stage", "report"])
    assert (out / "public" / "touch.csv").read_bytes() == before


def test_committed_public_tables_hold_aggregates_only():
    """The repository is public: the committed copy of the real-data run holds aggregate tables only, and the
    direction figure can be redrawn from them."""
    folder = Path(__file__).resolve().parents[1] / "docs" / "research" / "lab" / "2026-12-21_chartbook_01"
    files = sorted(folder.glob("*.csv"))
    assert {f.name for f in files} >= {"counts.csv", "paths.csv", "touch.csv", "deciles.csv", "rer_grid.csv"}
    for f in files:
        cols = set(pd.read_csv(f, nrows=1, encoding="utf-8-sig").columns)
        assert not cols & {"symbol", "permno", "date", "t", "name_at_event", "card"}, f.name
    touch = pd.read_csv(folder / "touch.csv", encoding="utf-8-sig")
    np.testing.assert_allclose(touch[["up_first", "down_first", "same_day", "neither"]].sum(axis=1), 1.0)
    assert touch["same_day"].max() < 0.01          # 순서 불명은 따로 세고, 전체의 1% 미만이다


def test_direction_figure_from_public_tables(tmp_path):
    pytest.importorskip("matplotlib")
    folder = Path(__file__).resolve().parents[1] / "docs" / "research" / "lab" / "2026-12-21_chartbook_01"
    cb.direction_figure(folder, tmp_path)
    assert (tmp_path / "direction.png").stat().st_size > 10_000

