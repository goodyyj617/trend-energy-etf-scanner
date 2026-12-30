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
    assert curve.shape == (len(op.UPS), op.SPAN) and curve[2].sum() == a[f"above{op.UPS[2]:g}"].sum()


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
