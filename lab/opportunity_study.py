"""Every buying day, every session after it (C-16, proposed; NOT run on real prices).

scan() takes the daily prices of one stock and any set of base days t (the evening the name was known to be eligible). Entry is
the open of t+1, session k = 1..250 is day t+k, so session 1 is the day of the purchase. Nothing between two report marks is
skipped: highest and lowest return, the session they fell on, first reach of every level, sessions above it, and what was given
back are taken from all 250 sessions. "close" uses closes only; "day" uses the day's high and low. The order of the high and the
low inside one day is unknown, so `before` holds the lowest value of the EARLIER sessions only (0 when none was below the entry).

The paths themselves are never stored: they overlap, and any of them can be rebuilt from the price panel. rises() lists the
separate rises of a stock, each once, whatever the base days are.
"""
from __future__ import annotations

import numpy as np

SPAN = 250
MARKS = (5, 10, 20, 60, 120, 250)                                  # report marks only
UPS = (.1, .2, .3, .5, 1.0, 2.0)
DOWNS = (.1, .2, .3, .5)
EDGE = 1e-6                                                        # float32 prices: a level counts as reached within this


def _first(mask_not_yet: np.ndarray) -> np.ndarray:
    """Session of the first True of ~mask along a monotone row; 0 = never."""
    n = mask_not_yet.sum(axis=1)
    return np.where(n == mask_not_yet.shape[1], 0, n + 1).astype("int16")


def _pick(a: np.ndarray, session: np.ndarray, missing: float) -> np.ndarray:
    """a at the given session (1-based) of each row; missing where the session is 0."""
    return np.where(session > 0, a[np.arange(len(a)), np.maximum(session, 1) - 1], missing)


def _block(o, H, L, C, base) -> dict:
    n, out = len(base), {}
    at = base[:, None] + np.arange(1, SPAN + 1)
    entry = o[base + 1][:, None]
    c = C[at] / entry - 1
    seen = np.isfinite(c)
    out["seen"] = seen.sum(axis=1).astype("int16")
    for kind in ("close", "day"):
        u, d = (c, c) if kind == "close" else (H[at] / entry - 1, L[at] / entry - 1)
        u, d = np.where(np.isfinite(u), u, -np.inf), np.where(np.isfinite(d), d, np.inf)
        top, low = np.maximum.accumulate(u, axis=1), np.minimum.accumulate(d, axis=1)
        for m in MARKS:
            out[f"{kind}_max{m}"], out[f"{kind}_min{m}"] = top[:, m - 1], low[:, m - 1]
            out[f"{kind}_max{m}_day"], out[f"{kind}_min{m}_day"] = (u[:, :m].argmax(axis=1) + 1).astype("int16"), (d[:, :m].argmin(axis=1) + 1).astype("int16")
        for x in UPS:
            k = _first(top < x - EDGE)
            out[f"{kind}_up{x:g}"] = k
            out[f"{kind}_before{x:g}"] = np.where(k == 1, 0, np.minimum(_pick(low, np.maximum(k - 1, 0), 0), 0)).astype("float32")
            out[f"{kind}_before{x:g}"][k == 0] = np.nan
        for x in DOWNS:
            out[f"{kind}_dn{x:g}"] = _first(low > -x + EDGE)
        if kind == "close":
            close_u, close_d, close_top = u, d, top
    steps, curve = np.arange(1, SPAN + 1, dtype="int16"), []
    for x in UPS:
        above = close_u >= x - EDGE
        out[f"above{x:g}"] = above.sum(axis=1).astype("int16")
        curve.append(above.sum(axis=0))
        out[f"longest{x:g}"] = (steps - np.maximum.accumulate(np.where(above, 0, steps), axis=1)).max(axis=1)
        # a visit starts where the last real close was below the level
        last = np.maximum.accumulate(np.where(seen, steps, 0), axis=1)
        prior = np.concatenate([np.zeros((n, 1), "int16"), last[:, :-1]], axis=1)
        was = np.where(prior > 0, np.take_along_axis(above, np.maximum(prior, 1).astype(int) - 1, axis=1), False)
        out[f"visits{x:g}"] = (above & ~was).sum(axis=1).astype("int16")
    peak = out[f"close_max{SPAN}_day"].astype(int)
    later = steps[None, :] > peak[:, None]
    best = close_top[:, -1]
    fall = np.where(later, close_d, np.inf).min(axis=1)
    out["after_low"] = np.where(np.isfinite(fall), fall, np.nan).astype("float32")
    half = later & (close_d <= (best / 2)[:, None])
    out["half_day"] = np.where((best > 0) & half.any(axis=1), half.argmax(axis=1) + 1, 0).astype("int16")
    dip = np.where(later | ~seen, 0, (1 + close_d) / (1 + np.maximum(close_top, 0)) - 1)
    out["dip_to_top"] = np.minimum(dip.min(axis=1), 0).astype("float32")
    out["curve_above"] = np.array(curve)
    return out


def scan(o: np.ndarray, h: np.ndarray, l: np.ndarray, c: np.ndarray, base: np.ndarray, chunk: int = 512) -> dict:
    """{measure: one value per base day} and curve_above = base days above each level on every session 1..250."""
    pad = np.full(SPAN + 1, np.nan, "float32")
    H, L, C = (np.concatenate([x, pad]) for x in (h, l, c))
    with np.errstate(all="ignore"):
        parts = [_block(o, H, L, C, base[a:a + chunk]) for a in range(0, len(base), chunk)]
    return {k: sum(p[k] for p in parts) if k == "curve_above" else np.concatenate([p[k] for p in parts]) for k in parts[0]}


def rises(c: np.ndarray, drop: float, least: float) -> list[tuple[int, int, bool]]:
    """[(session of the low, session of the highest close, ended)]: a rise ends once a close is `drop` below its highest close,
    or below the low it started from.
    Seen afterwards only: the low and the top are not known on their own day."""
    out, low, top = [], None, None
    for s in np.flatnonzero(np.isfinite(c)):
        v = float(c[s])
        if low is None:
            low = top = s
        elif v < c[low]:                                           # under its own start: whatever it was, it is over
            if c[top] / c[low] - 1 >= least:
                out.append((int(low), int(top), True))
            low = top = s
        elif v > c[top]:
            top = s
        elif v <= c[top] * (1 - drop):
            if c[top] / c[low] - 1 >= least:
                out.append((int(low), int(top), True))
            low = top = s
    if low is not None and c[top] / c[low] - 1 >= least:
        out.append((int(low), int(top), False))
    return out
