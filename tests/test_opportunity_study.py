"""lab/opportunity_study.py against a day-by-day walk that shares no code with it. Made-up prices only."""
import numpy as np
import pytest

from lab import opportunity_study as op


def prices(T=420, seed=0, gaps=True):
    r = np.random.default_rng(seed)
    c = 20 * np.exp(np.cumsum(r.standard_t(4, T) * .03))
    o = np.r_[c[0], c[:-1]] * np.exp(r.normal(0, .01, T))
    h, l = np.maximum(o, c) * np.exp(abs(r.normal(0, .01, T))), np.minimum(o, c) * np.exp(-abs(r.normal(0, .01, T)))
    if gaps:
        for k in r.choice(np.arange(5, T - 5), 6, replace=False):
            o[k] = h[k] = l[k] = c[k] = np.nan
    return (x.astype("float32") for x in (o, h, l, c))


def walk(o, h, l, c, t, span):
    """Everything the scan reports for one base day, one session at a time."""
    entry, out = float(o[t + 1]), {}
    for kind, U, D in (("close", c, c), ("day", h, l)):
        best, worst, bd, wd = -np.inf, np.inf, 0, 0
        first, before, count, run, longest, cross, was = {}, {}, dict.fromkeys(op.UPS, 0), dict.fromkeys(op.UPS, 0), dict.fromkeys(op.UPS, 0), dict.fromkeys(op.UPS, 0), dict.fromkeys(op.UPS, False)
        fell = {}
        for k in range(1, span + 1):
            s = t + k
            up, dn = (float(U[s]) / entry - 1, float(D[s]) / entry - 1) if s < len(c) else (np.nan, np.nan)
            for x in op.UPS:
                if up >= x and x not in first:
                    first[x], before[x] = k, min(worst, 0.0)
            if up > best:
                best, bd = up, k
            if dn < worst:
                worst, wd = dn, k
            for x in op.DOWNS:
                if dn <= -x and x not in fell:
                    fell[x] = k
            if kind == "close":
                for x in op.UPS:
                    a = up >= x
                    count[x] += a
                    run[x] = run[x] + 1 if a else 0
                    longest[x] = max(longest[x], run[x])
                    if not np.isnan(up):
                        cross[x] += a and not was[x]
                        was[x] = a
            if k in op.MARKS:
                out |= {f"{kind}_max{k}": best, f"{kind}_max{k}_day": bd, f"{kind}_min{k}": worst, f"{kind}_min{k}_day": wd}
        for x in op.UPS:
            out |= {f"{kind}_up{x:g}": first.get(x, 0), f"{kind}_before{x:g}": before.get(x, np.nan)}
            if kind == "close":
                out |= {f"above{x:g}": count[x], f"longest{x:g}": longest[x], f"visits{x:g}": cross[x]}
        for x in op.DOWNS:
            out[f"{kind}_dn{x:g}"] = fell.get(x, 0)
        if kind == "close":
            top = bd
            after = [(k, float(c[t + k]) / entry - 1) for k in range(top + 1, span + 1) if t + k < len(c) and np.isfinite(c[t + k])]
            out["after_low"] = min((v for _, v in after), default=np.nan)
            out["half_day"] = next((k for k, v in after if v <= best / 2), 0) if best > 0 else 0
            peak, dip = 1.0, 0.0
            for k in range(1, top + 1):
                v = float(c[t + k]) / entry
                if np.isfinite(v):
                    peak = max(peak, v)
                    dip = min(dip, v / peak - 1)
            out["dip_to_top"] = dip
            for m in op.MARKS:
                out[f"end{m}"] = [float(c[t + k]) / entry - 1 for k in range(1, m + 1) if t + k < len(c) and np.isfinite(c[t + k])][-1]
            for x in op.SHAPE_UPS:
                r = first.get(x, 0)
                later = [(k, float(c[t + k]) / entry) for k in range(1, span + 1) if t + k < len(c) and np.isfinite(c[t + k])]
                tail = [v for k, v in later if r and k > r]
                out[f"after{x:g}"] = min(tail) - 1 if tail else np.nan
                hi, floor, again = 0.0, None, False
                for k, v in later:
                    hi = max(hi, v)
                    if r and k > r and floor is None and v <= .8 * hi:
                        floor = v
                    elif floor is not None:
                        floor = min(floor, v)
                        again |= v >= (1 + x) * floor
                out[f"again{x:g}"] = again
            out["seen"] = int(np.isfinite(c[t + 1:t + 1 + span]).sum())
    return out


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_scan_equals_a_daily_walk(seed):
    o, h, l, c = prices(seed=seed)
    base = np.array([t for t in range(0, 415) if np.isfinite(o[t + 1])])
    got = op.scan(o, h, l, c, base, chunk=37)
    for i in range(0, len(base), 7):
        want = walk(o, h, l, c, base[i], op.SPAN)
        for k, v in want.items():
            assert got[k][i] == pytest.approx(v, abs=2e-5, nan_ok=True), (k, base[i])


def test_chunks_do_not_matter_and_daily_curves_count_every_session():
    o, h, l, c = prices(seed=5, gaps=False)
    base = np.arange(0, 100)
    a, b = op.scan(o, h, l, c, base, chunk=9), op.scan(o, h, l, c, base, chunk=1000)
    for k in a:
        assert np.array_equal(a[k], b[k], equal_nan=True), k
    curve = a["curve_above"]
    assert curve.shape == (op.ERAS, len(op.UPS), op.SPAN) and curve[0, 2].sum() == a[f"above{op.UPS[2]:g}"].sum()


def test_a_spike_inside_the_day_is_not_a_close():
    c = np.full(300, 10, "float32")
    o, h, l = c.copy(), c.copy(), c.copy()
    h[7] = 16
    got = op.scan(o, h, l, c, np.array([2]))
    assert got["day_up0.5"][0] == 5 and got["close_up0.5"][0] == 0 and got["above0.5"][0] == 0


def test_rises_are_counted_once():
    c = np.array([10, 15, 20, 17, 15, 12, 15, 18, 17], "float32")
    assert op.rises(c, drop=.2, least=.3) == [(0, 2, True), (5, 7, False)]


def test_a_small_bounce_does_not_hide_the_real_low():
    c = np.array([10, 11, 9.5, 13, 14, np.nan, 11], "float32")
    assert op.rises(c, drop=.2, least=.3) == [(2, 4, True)]


@pytest.fixture(scope="module")
def world():
    m = op.dry_market(names=14, sessions=900)
    return m, op.tables(m, lambda _: None)


def test_every_eligible_day_is_a_buying_day_and_a_daily_walk_agrees(world):
    m, (t, r, _) = world
    n = t["counts"].set_index("what")["n"]
    assert n["적격 거래일"] == n["마지막 거래일이라 다음 날이 없음"] + n["다음 거래일에 정상 시가나 거래가 없음"] + n["매수일"] == m.eligible.sum()
    assert op.recheck(m, r, 100) == 0


def test_shares_agree_between_tables(world):
    _, (t, r, _) = world
    reach = t["reach"].query("look == '전체' and mark == 250 and kind == 'close' and level == 0.5").iloc[0]
    path = t["paths"].query("look == '전체' and level == 0.5").iloc[0]
    curve = t["curves"].query("look == '전체' and session == 250").iloc[0]
    assert reach["reached"] == path["reached"] and reach["share"] == pytest.approx(curve["close_up0.5"])
    s = t["shapes"].query("look == '전체' and level == 0.5").set_index("shape")["n"]
    assert s["네 모양 중 하나 이상"] + s["어느 모양도 아님"] == s["도달"] == reach["reached"]


def test_days_too_close_to_the_end_only_count_for_marks_they_can_fill(world):
    m, (t, r, _) = world
    n = t["reach"].query("look == '전체' and kind == 'close' and level == 0.5").set_index("mark")["n"]
    assert all(n[k] == (len(m.dates) - 1 - r["t"] >= k).sum() for k in op.MARKS)


def test_the_window_counts_the_days_with_thirty_percent_left(world):
    m, (_, _, books) = world
    d = books[.2]
    d = d[d["eligible"] > 0]
    for x in d.head(40).itertuples():
        left = [m.close[x.top, x.col] / m.open[t + 1, x.col] - 1 for t in range(x.low, x.top) if m.eligible[t, x.col] and m.normal[t + 1, x.col]]
        assert x.window == sum(v >= .3 - 1e-6 for v in left)


def test_reordering_keeps_the_moves_and_the_last_price(world):
    m, _ = world
    q = op.reorder(m)
    for j in (0, 1, 3):
        a, b = (np.diff(np.log(x[np.isfinite(x[:, j]), j].astype(float))) for x in (m.close, q.close))
        assert np.allclose(np.sort(a), np.sort(b), atol=1e-5) and not np.allclose(a, b, atol=1e-3)
        ok = np.isfinite(q.close[:, j])
        assert (q.high[ok, j] >= q.close[ok, j] * (1 - 1e-6)).all() and (q.low[ok, j] <= q.close[ok, j] * (1 + 1e-6)).all()


def test_quotes_and_spikes():
    f = lambda *x: np.array(x, "float32")
    h, l = op.tidy(f(12, 12, np.nan), f(9, 9, 9), f(10, 10, 10), f(1, 0, 1))
    assert list(h) == [12, 10, 10] and list(l) == [9, 10, 10]
    h, l = op.spikes(f(10, 10), f(16, 11), f(9, 5), f(11, 10), f(1, 1))
    assert list(h) == [11, 11] and list(l) == [9, 10]


def test_dips_are_counted_once_per_new_high():
    assert op.dips(np.array([10, 11, 9.8, 9.5, 10.5, 9.4, 12, 10.7]), .10) == 2


def test_the_second_reference_keeps_eligible_moves_on_eligible_days(world, tmp_path):
    m, _ = world
    op.share_input(m, tmp_path)
    back = op.read_input(tmp_path)
    q = op.reorder(back, apart=True)
    for j in (0, 1, 3):
        at = np.flatnonzero(np.isfinite(m.close[:, j]))
        state = m.eligible[at[:-1], j]
        a, b = (np.diff(np.log(x[at, j].astype(float))) for x in (m.close, q.close))
        for s in (state, ~state):
            assert np.allclose(np.sort(a[s]), np.sort(b[s]), atol=1e-5)


def test_the_figures_come_from_the_tables_only(tmp_path):
    pytest.importorskip("matplotlib")
    from lab import opportunity_figures as of
    t, _, _ = op.tables(op.dry_market(names=60, sessions=900), lambda _: None)
    op.save(tmp_path, t)
    op.save(tmp_path, t, "ref2_")
    of.write_figures(tmp_path, tmp_path / "f", "가상 가격")
    assert sorted(p.stem for p in (tmp_path / "f").glob("*.png")) == ["1_reach", "2_ends", "3_before", "4_book", "5_where"]
