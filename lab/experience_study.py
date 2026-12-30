"""Small and fast gains, and what failure looked like: a second look at the stored buying days of C-16 step 1
(definition: docs/research/lab/2026-12-30_experience_01_definition.md).

    python -m lab.experience_study run --days FILE --rises FILE --share DIR --out DIR [--info FILE] [--key FILE] [--code HASH]
    python -m lab.experience_study dry --out DIR            # made-up prices

C-16 is not run again: its rows (days.parquet), its list of rises and its repaired daily prices are read as they were stored. What
the rows do not hold (the day that made most of a gain, what a price did after its first +10%, the first 20 sessions) is read from
the stored closes, and everything both have in common must agree before a table is written. All of it is hindsight: a highest close
is not a sale, and a buying day without a gain is not a failed trade. Entry = open of t+1, session k = close of t+k, k = 1..250.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import asym_study as a8
from . import bigmove_study as bm
from . import opportunity_study as op

SPAN, EDGE, EARLY = op.SPAN, op.EDGE, 20
BANDS = (0, .05, .10, .20, .30, .50)                               # lower ends; below 0 = never closed above the entry
BAND_NAMES = ("오른 적 없음", "0–5%", "5–10%", "10–20%", "20–30%", "30–50%", "50% 이상")
WINDOWS = (20, 60, 250)
STRONG = .5                                                        # the 60-session return the earlier studies started from
KINDS = ("지속 하락", "거짓 상승", "장기 정체", "급락 뒤 회복", "급락 뒤 미회복", "상승 뒤 반납", "반복 헛신호", "가격이 끝남", "크게 오르고 유지")
BEFORE = {"r20": "최근 20일 수익률", "r60": "최근 60일 수익률", "high": "52주 고가까지 거리", "calm": "최근 20일 ÷ 60일 변동성", "volume": "5일 ÷ 60일 거래량"}
FIRST = {"end20": "20일째 수익률", "min20": "20일 안 최저 종가", "min20_day": "최저 종가가 나온 날", "back20": "최저에서 20일째까지 되돌린 폭", "worst20": "가장 나쁜 하루", "sd20": "20일 변동성 ÷ 산 날의 60일 변동성", "volume20": "20일 거래량 ÷ 앞 60일",
         "r60": "산 날의 60일 수익률", "high": "산 날의 52주 고가까지 거리"}
SEED = 20261230
# the user's blind answers (U-01) that were scored wrong, from the shared record
WRONG = (2, 4, 5, 9, 10, 11, 12, 13, 19, 22, 23, 26, 27)


# --------------------------------------------------------------------------- one name

def _first(hit: np.ndarray) -> np.ndarray:
    return np.where(hit.any(axis=1), hit.argmax(axis=1) + 1, 0).astype("int16")


def follow(o: np.ndarray, c: np.ndarray, v: np.ndarray, sigma: np.ndarray, base: np.ndarray, chunk: int = 512) -> dict:
    """{measure: one value per base day} from the closes of sessions 1..250."""
    T = len(c)
    pad = np.full(SPAN + 1, np.nan)
    C, V = np.concatenate([c, pad]).astype("float32"), np.concatenate([np.nan_to_num(v.astype(float)), pad * 0])
    has = np.flatnonzero(np.isfinite(c))
    stops = has[-1] if len(has) else -1
    mean60 = pd.Series(np.nan_to_num(v.astype(float))).rolling(60, min_periods=40).mean().to_numpy()
    step, parts = np.arange(1, SPAN + 1), []
    for a in range(0, len(base), chunk):
        t = base[a:a + chunk]
        n, row = len(t), np.arange(len(t))
        x = C[t[:, None] + step] / o[t + 1].astype("float32")[:, None] - 1                          # float32 like C-16: a level touched to the last digit falls on the same day
        seen = np.isfinite(x)
        u, d = np.where(seen, x, -np.inf), np.where(seen, x, np.inf)
        f = pd.DataFrame(np.c_[np.zeros(n), x]).ffill(axis=1).to_numpy()          # the entry in front, gaps filled with the last close
        g = np.diff(np.log1p(f), axis=1)
        top = np.maximum.accumulate(f, axis=1)
        r = {}
        for m in WINDOWS:
            hi, at = u[:, :m].max(axis=1), u[:, :m].argmax(axis=1) + 1
            r[f"max{m}"], r[f"max{m}_day"], r[f"min{m}"], r[f"min{m}_day"] = hi, at, d[:, :m].min(axis=1), d[:, :m].argmin(axis=1) + 1
            r[f"end{m}"] = f[:, m]
            on_way = step[None, :m] <= at[:, None]
            r[f"dip{m}"] = np.where(on_way, (1 + f[:, 1:m + 1]) / (1 + top[:, 1:m + 1]) - 1, 0).min(axis=1)
            r[f"first_low{m}"] = np.minimum(np.where(on_way, f[:, 1:m + 1], 0).min(axis=1), 0)
            r[f"big{m}"] = np.where(hi > 0, np.where(on_way, g[:, :m], -np.inf).max(axis=1) / np.log1p(np.maximum(hi, 1e-9)), np.nan)
        for k in (.05, .1, .2, .3, .5):
            r[f"up{k:g}"] = _first(u >= k - EDGE)
        for k in (.1, .2, .3):
            r[f"dn{k:g}"] = _first(d <= -k + EDGE)
        later = lambda k: (k[:, None] > 0) & (step[None, :] > k[:, None])
        r["low_after_up0.1"], r["low_after_up0.2"] = (np.where(later(r[f"up{k:g}"]), d, np.inf).min(axis=1) for k in (.1, .2))
        r["high_after_dn0.2"] = np.where(later(r["dn0.2"]), u, -np.inf).max(axis=1)
        over = f.astype("float32") >= .1 - EDGE
        r["visits"] = (over[:, 1:] & ~over[:, :-1] & seen).sum(axis=1)
        r["ends"] = (stops < T - 1) & (t + SPAN > stops)
        e = EARLY
        r["late_max"], r["late_min"] = u[:, e:].max(axis=1), d[:, e:].min(axis=1)
        r["back20"] = (1 + f[:, e]) / (1 + np.minimum(f[:, :e + 1].min(axis=1), 0)) - 1
        r["worst20"] = g[:, :e].min(axis=1)
        with np.errstate(all="ignore"):
            r["sd20"] = g[:, 1:e].std(axis=1, ddof=1) / sigma[t]
            r["volume20"] = V[t[:, None] + step[:e]].mean(axis=1) / mean60[t]
        parts.append(r)
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def before(c: np.ndarray, v: np.ndarray) -> dict:
    """What was known at each close: the measures of the earlier studies, the last close carried over empty days."""
    s = pd.Series(c.astype(float))
    f, w = s.ffill(), pd.Series(np.nan_to_num(v.astype(float)))
    g = np.log(f).diff()
    sd = g.rolling(60, min_periods=40).std()
    with np.errstate(all="ignore"):
        return {k: x.to_numpy("float32") for k, x in {"r20": f / f.shift(20) - 1, "r60": f / f.shift(60) - 1, "r1": f / f.shift(1) - 1, "low60": f / f.rolling(60, min_periods=60).min() - 1, "high": f / s.rolling(252, min_periods=227).max() - 1,
                                                    "calm": g.rolling(20, min_periods=15).std() / sd, "volume": w.rolling(5).mean() / w.rolling(60).mean(), "sigma": sd}.items()}


def rows(m: op.Market, log=print) -> pd.DataFrame:
    nxt, T, year = np.vstack([m.normal[1:], np.zeros((1, len(m.symbols)), bool)]), len(m.dates), np.asarray(m.dates.year)
    n, at, out = int((m.eligible & nxt).sum()), 0, {}
    for j in range(len(m.symbols)):
        t = np.flatnonzero(m.eligible[:, j] & nxt[:, j])
        if not len(t):
            continue
        b = before(m.close[:, j], m.volume[:, j])
        x = follow(m.open[:, j], m.close[:, j], m.volume[:, j], b["sigma"].astype(float), t)
        x |= {k: a[t] for k, a in b.items()} | {"t": t.astype("int32"), "col": np.full(len(t), j, "int16"), "room": np.minimum(T - 1 - t, SPAN).astype("int16"), "fifth": m.fifth[t, j].astype("int8"), "year": year[t].astype("int16")}
        for k, a in x.items():
            if k not in out:
                out[k] = np.empty(n, "float32" if a.dtype.kind == "f" else "int16" if a.dtype == np.int64 else a.dtype)
            out[k][at:at + len(t)] = a
        at += len(t)
        if j % 200 == 0:
            log(f"종목 {j + 1:,}/{len(m.symbols):,}")
    return pd.DataFrame(out, copy=False)


# --------------------------------------------------------------------------- names of what happened

def band(x: np.ndarray) -> np.ndarray:
    """0 = never above the entry, 1 = up to 5%, ... 6 = 50% or more."""
    return np.where(x <= 0, 0, np.searchsorted(np.array(BANDS) - EDGE, x, side="right"))


def kinds(d: pd.DataFrame) -> dict:
    """What a buyer lived through in 250 sessions; one day can carry several names or none."""
    big = d["up0.3"] > 0
    return {"지속 하락": (d["max250"] < .1 - EDGE) & (d["end250"] <= -.2 + EDGE),
            "거짓 상승": (d["up0.1"] > 0) & (d["up0.1"] <= 20) & (d["low_after_up0.1"] <= -.1 + EDGE) & ~big,
            "장기 정체": (d["max250"] <= .15) & (d["min250"] >= -.15),
            "급락 뒤 회복": (d["dn0.2"] > 0) & (d["high_after_dn0.2"] >= 0),
            "급락 뒤 미회복": (d["dn0.2"] > 0) & ~(d["high_after_dn0.2"] >= 0),
            "상승 뒤 반납": (d["up0.2"] > 0) & (d["low_after_up0.2"] <= 0),
            "반복 헛신호": (d["visits"] >= 3) & ~big & (d["end250"] < .1),
            "가격이 끝남": d["ends"],
            "크게 오르고 유지": big & (d["end250"] >= .3 - EDGE)}


def spaced(d: pd.DataFrame, mask: np.ndarray, gap: int) -> int:
    """How many of the marked days are left when the next one of the same name must be at least gap sessions later."""
    n = 0
    for _, t in d.loc[mask, ["col", "t"]].groupby("col")["t"]:
        t, i = t.to_numpy(), 0
        while i < len(t):
            n, i = n + 1, int(np.searchsorted(t, t[i] + gap))
    return n


def _mid(d: pd.DataFrame, names: dict) -> dict:
    return {k: float(d[v].median()) if len(d) else np.nan for k, v in names.items()}


# --------------------------------------------------------------------------- tables

def table_bands(d: pd.DataFrame) -> pd.DataFrame:
    """Buying days by the highest close within m sessions: how long, how, and what was left."""
    out = []
    for m in WINDOWS:
        x = d.loc[d["room"] >= m, ["t", "col", "fifth", "sigma"] + [k + str(m) for k in ("max", "min", "end", "first_low", "dip", "big")] + [f"max{m}_day"]]
        for look, y in ({"전체": x} | {f"변동성 {q}분위": x[x["fifth"] == q] for q in range(1, 6)}).items():
            b = band(y[f"max{m}"].to_numpy(float))
            for i, name in enumerate(BAND_NAMES):
                g = y[b == i]
                r = {"look": look, "window": m, "band": name, "n": len(g), "share": len(g) / max(len(y), 1), "names": g["col"].nunique()}
                if len(g) >= 30:
                    if look == "전체":
                        r["spaced"] = spaced(y, b == i, m)
                    r |= _mid(g, {"top_day": f"max{m}_day", "end": f"end{m}", "low_first": f"first_low{m}", "dip": f"dip{m}", "biggest_day": f"big{m}", "sigma": "sigma"})
                    r |= {"sigmas": float((np.log1p(g[f"max{m}"].astype(float)) / (g["sigma"] * np.sqrt(m))).median()), "one_day_half": float((g[f"big{m}"] >= .5).mean()), "end_loss": float((g[f"end{m}"] < 0).mean()),
                          "kept_half": float((g[f"end{m}"] >= g[f"max{m}"] / 2).mean()), "low10_first": float((g[f"first_low{m}"] <= -.1).mean()), "low10_ever": float((g[f"min{m}"] <= -.1).mean()), "low20_ever": float((g[f"min{m}"] <= -.2).mean())}
                out.append(r)
    return pd.DataFrame(out)


def table_next(d: pd.DataFrame) -> pd.DataFrame:
    """Buying days by the highest close of the first 20 sessions: what the rest of the 250 sessions brought."""
    x = d[d["room"] >= SPAN]
    b, out = band(x["max20"].to_numpy(float)), []
    for i, name in enumerate(BAND_NAMES):
        g = x[b == i]
        if len(g):
            out.append({"band": name, "n": len(g)} | {f"later_up{k:g}": float((g["late_max"] >= k - EDGE).mean()) for k in (.1, .2, .3, .5)} | {f"later_dn{k:g}": float((g["late_min"] <= -k + EDGE).mean()) for k in (.1, .2, .3)} | _mid(g, {"end250": "end250", "max250": "max250"}))
    return pd.DataFrame(out)


def table_before(d: pd.DataFrame) -> pd.DataFrame:
    """Where a buying day stood among the names of the same day and volatility fifth (mean percentile, 50 = the middle)."""
    x = d.loc[(d["room"] >= 60) & (d["fifth"] > 0), ["t", "fifth", "max20", "max60", *BEFORE]]
    key = [x["t"], x["fifth"]]
    rank = {k: 100 * (x[k].groupby(key).rank() - .5) / x[k].groupby(key).transform("count") for k in BEFORE}
    out = []
    for m in (20, 60):
        b = band(x[f"max{m}"].to_numpy(float))
        for i, name in enumerate(BAND_NAMES):
            at = b == i
            out.append({"window": m, "band": name, "n": int(at.sum())} | {f"{k}_rank": float(rank[k][at].mean()) for k in BEFORE} | {f"{k}_mid": float(x[k][at].median()) for k in BEFORE})
    return pd.DataFrame(out)


def table_filter(d: pd.DataFrame, book: pd.DataFrame, c: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Which part of the chances lay outside the names the earlier studies started from. Not a score of those conditions."""
    sign = {"60일 +50% 이상": d["r60"] >= STRONG - EDGE, "60일 저점 +20% 이상": d["low60"] >= .2 - EDGE, "하루 +10% 이상": d["r1"] >= .1 - EDGE}
    sign["셋 중 하나"] = sign["60일 +50% 이상"] | sign["60일 저점 +20% 이상"] | sign["하루 +10% 이상"]
    out = []
    for m in WINDOWS:
        ok = (d["room"] >= m).to_numpy()
        b = band(d[f"max{m}"].to_numpy(float))
        for name, s in sign.items():
            s = s.to_numpy()
            for i, word in [(-1, "모든 매수일"), *enumerate(BAND_NAMES)]:
                at = ok & (b == i if i >= 0 else True)
                out.append({"window": m, "condition": name, "band": word, "n": int(at.sum()), "outside": float((~s[at]).mean()) if at.any() else np.nan})
    # separate rises: did a day before the top ever carry the 60-session mark
    e, seen = book[(book["drop"] == .2) & (book["eligible"] > 0)], []
    days = {k: x for k, x in d.assign(on=sign["60일 +50% 이상"].to_numpy())[["col", "t", "on"]].groupby("col")}
    for size, word in ((.3, "+30–50%"), (.5, "+50–100%"), (1.0, "+100% 이상")):
        g = e[(e["size"] >= size - EDGE) & (e["size"] < {.3: .5, .5: 1.0, 1.0: np.inf}[size] - EDGE)]
        hit, any_, passed = 0, 0, []
        for r in g.itertuples():
            x = days.get(r.col)
            y = x[(x["t"] >= r.low) & (x["t"] < r.top)] if x is not None else ()
            any_ += len(y) > 0
            if len(y) and y["on"].any():
                hit += 1
                k = int(y["t"][y["on"]].iloc[0])
                a, now, b = (float(c[s, r.col]) for s in (r.low, k, r.top))
                passed.append((np.log(now / a) / np.log(b / a), b / now - 1, k - r.low))
        seen.append({"size": word, "rises": len(g), "buyable": any_, "marked": hit, "never_marked": 1 - hit / max(any_, 1)} | dict(zip(("done_when_marked", "left_when_marked", "days_when_marked"), np.median(np.array(passed), axis=0) if passed else (np.nan,) * 3)))
    return pd.DataFrame(out), pd.DataFrame(seen)


def table_labels(d: pd.DataFrame) -> pd.DataFrame:
    """The end-return labels of C-13..C-15 on every buying day: what each class had offered or cost on the way."""
    out = []
    for m, win, fail in ((60, .5, -.2), (250, 1.0, -.3)):
        x = d[d["room"] >= m]
        e = x[f"end{m}"]
        for name, g in {"실패": x[e <= fail], "어느 쪽도 아님": x[(e > fail) & (e < win)], "큰 승자": x[e >= win]}.items():
            r = {"window": m, "label": name, "n": len(g), "share": len(g) / max(len(x), 1)}
            for k in (.05, .1, .2, .3, .5):
                r[f"up{k:g}"] = float(((g[f"up{k:g}"] > 0) & (g[f"up{k:g}"] <= m)).mean())
            for k in (.1, .2):
                r[f"dn{k:g}"] = float(((g[f"dn{k:g}"] > 0) & (g[f"dn{k:g}"] <= m)).mean())
            for k in (.1, .2):
                u, v = g[f"up{k:g}"], g[f"dn{k:g}"]
                r[f"up_first{k:g}"] = float(((u > 0) & (u <= m) & ((v == 0) | (u < v))).mean())
            out.append(r)
    return pd.DataFrame(out)


def table_kinds(d: pd.DataFrame, count: bool = True) -> tuple[pd.DataFrame, pd.DataFrame]:
    x = d.loc[d["room"] >= SPAN, ["t", "col", "fifth", "year", "max250", "max250_day", "min250", "min250_day", "end250", "visits", "ends", "up0.05", "up0.1", "up0.2", "up0.3", "up0.5", "dn0.2", "low_after_up0.1", "low_after_up0.2", "high_after_dn0.2"]].reset_index(drop=True)
    k = {a: b.to_numpy() for a, b in kinds(x).items()}
    named = np.zeros(len(x), bool)
    for a in k:
        named |= k[a]
    out = []
    for name, at in (k | {"이름 없음": ~named, "가격이 끝남: 진입가 이상": k["가격이 끝남"] & (x["end250"] >= 0).to_numpy(), "가격이 끝남: 진입가 아래": k["가격이 끝남"] & (x["end250"] < 0).to_numpy(), "모든 매수일": np.ones(len(x), bool)}).items():
        g = x[at]
        r = {"kind": name, "n": len(g), "share": len(g) / max(len(x), 1), "names": g["col"].nunique()}
        if len(g) >= 30:
            r |= {"spaced": spaced(x, at, SPAN)} if count else {}
            r |= _mid(g, {"max": "max250", "max_day": "max250_day", "min": "min250", "min_day": "min250_day", "end": "end250"})
            r |= {f"up{a:g}_in20": float(((g[f"up{a:g}"] > 0) & (g[f"up{a:g}"] <= 20)).mean()) for a in (.05, .1, .2)} | {f"up{a:g}": float((g[f"up{a:g}"] > 0).mean()) for a in (.05, .1, .2, .3, .5)}
            r |= {"fifth1": float((g["fifth"] == 1).mean()), "fifth5": float((g["fifth"] == 5).mean())}
            r |= {e: float(at[y].mean()) if y.any() else np.nan for e, y in (("1994–2003", x["year"] <= 2003), ("2004–2013", x["year"].between(2004, 2013)), ("2014–2022", x["year"] >= 2014))}
        out.append(r)
    both = pd.DataFrame([{"kind": a} | {b: float((k[a] & k[b]).sum() / max(k[a].sum(), 1)) for b in k} for a in k])
    return pd.DataFrame(out), both


def early(d: pd.DataFrame) -> dict:
    """Two starts and how each went on. ok = the rest of the path went the good way, bad = the other way; the rest is in between."""
    x = d["room"] >= SPAN
    down, up = x & (d["end20"] <= -.15 + EDGE), x & (d["end20"] >= .10 - EDGE)
    return {"처음에 밀림": (down, down & (d["late_max"] >= .2 - EDGE), down & ~(d["late_max"] >= 0)),
            "처음에 오름": (up, up & (d["late_max"] >= .3 - EDGE), up & (d["late_min"] <= 0) & ~(d["late_max"] >= .3 - EDGE))}


def twins(d: pd.DataFrame, good: np.ndarray, bad: np.ndarray, near: float = .03) -> pd.DataFrame:
    """Every good row with the bad row of the same day and volatility fifth whose 20th close is nearest (at most `near` apart)."""
    a = d.loc[good, ["t", "fifth", "end20", "col"]].assign(i=np.flatnonzero(good))
    b = d.loc[bad, ["t", "fifth", "end20", "col"]].assign(j=np.flatnonzero(bad))
    a, b = (z[z["fifth"] > 0].astype({"end20": float, "fifth": int, "t": int}).sort_values("end20") for z in (a, b))
    p = pd.merge_asof(a, b.rename(columns={"end20": "other", "col": "other_col"}).assign(end20=lambda z: z["other"]), on="end20", by=["t", "fifth"], direction="nearest", tolerance=near)
    return p[p["j"].notna()].astype({"j": int}).sort_values("i").reset_index(drop=True)


def table_early(d: pd.DataFrame, boot: int = 1000) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rng, share, diff, year = np.random.default_rng(SEED), [], [], []
    for name, (start, good, bad) in early(d).items():
        start, good, bad = (z.to_numpy() for z in (start, good, bad))
        g = d[start]
        share.append({"start": name, "n": int(start.sum()), "names": g["col"].nunique(), "spaced": spaced(d, start, SPAN), "good": good.sum() / max(start.sum(), 1), "bad": bad.sum() / max(start.sum(), 1)} | {f"later_up{k:g}": float((g["late_max"] >= k - EDGE).mean()) for k in (0, .1, .2, .3, .5)}
                     | {f"later_dn{k:g}": float((g["late_min"] <= -k + EDGE).mean()) for k in (0, .1, .2, .3, .5)} | _mid(g, {"end250": "end250"}))
        year.append(pd.DataFrame({"year": d["year"][start], "good": good[start], "bad": bad[start]}).groupby("year").agg(n=("good", "size"), good=("good", "mean"), bad=("bad", "mean")).reset_index().assign(start=name))
        p = twins(d, good, bad)
        if not len(p):
            continue
        yy = d["year"].to_numpy()[p["i"]]
        for k in FIRST:
            v = d[k].to_numpy(float)
            z = v[p["i"]] - v[p["j"]]
            ok = np.isfinite(z)
            tot, n = (np.bincount(yy[ok] - 1990, weights=w, minlength=40) for w in (z[ok], np.ones(ok.sum())))
            pick = rng.choice(np.flatnonzero(n), (boot, int((n > 0).sum())))
            s = tot[pick].sum(axis=1) / n[pick].sum(axis=1)
            diff.append({"start": name, "measure": FIRST[k], "pairs": int(ok.sum()), "good_mid": float(np.nanmedian(v[p["i"]])), "bad_mid": float(np.nanmedian(v[p["j"]])), "diff": float(z[ok].mean()), "low": float(np.quantile(s, .025)), "high": float(np.quantile(s, .975)), "good_larger": float((z[ok] > 0).mean())}
                        | {e: float(z[ok & y].mean()) if (ok & y).any() else np.nan for e, y in (("1994–2003", yy <= 2003), ("2004–2013", (yy >= 2004) & (yy <= 2013)), ("2014–2022", yy >= 2014))})
    return pd.DataFrame(share), pd.DataFrame(diff), pd.concat(year, ignore_index=True)


def table_ledger(d: pd.DataFrame, book: pd.DataFrame) -> pd.DataFrame:
    """Buying days whose gain within m sessions belongs to no rise of the +30% list (any of its three rulers)."""
    inside = {}
    at = {c: g["t"].to_numpy() for c, g in d.groupby("col")}
    first = {c: g.index.to_numpy() for c, g in d.groupby("col")}
    for drop in (.1, .2, .3):
        x = np.zeros(len(d), bool)
        for r in book[book["drop"] == drop].itertuples():
            if r.col in at:
                a, b = np.searchsorted(at[r.col], [r.low, r.top])
                x[first[r.col][a:b]] = True
        inside[drop] = x
    out = []
    for m in (20, 60):
        ok = (d["room"] >= m).to_numpy()
        b = band(d[f"max{m}"].to_numpy(float))
        for i, name in enumerate(BAND_NAMES):
            z = ok & (b == i)
            out.append({"window": m, "band": name, "n": int(z.sum())} | {f"outside_{k:g}": float((~inside[k][z]).mean()) for k in inside} | {"outside_all": float((~(inside[.1] | inside[.2] | inside[.3])[z]).mean())})
    return pd.DataFrame(out)


# --------------------------------------------------------------------------- the 60 charts and the 30 questions, by what happened in them

def describe(d: pd.DataFrame) -> pd.DataFrame:
    k = kinds(d)
    text = [", ".join(a for a in KINDS if k[a].iloc[i]) or "이름 없음" for i in range(len(d))]
    b = lambda m: [BAND_NAMES[i] for i in band(d[f"max{m}"].to_numpy(float))]
    day = lambda c: [int(v) if v else "" for v in d[c]]
    return pd.DataFrame({"유형": text, "20일 최고": b(20), "60일 최고": b(60), "250일 최고": b(250), "+10% 첫 도달": day("up0.1"), "+30% 첫 도달": day("up0.3"), "-10% 첫 도달": day("dn0.1"), "-20% 첫 도달": day("dn0.2"),
                         "최저 종가": [f"{100 * v:+.0f}%" for v in d["min250"]], "250일째": [f"{100 * v:+.0f}%" for v in d["end250"]]})


def charts60(d: pd.DataFrame, days: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(private index of the existing 60 charts in their printed order, counts by group and kind)."""
    p = op.choose(days)
    x = d.iloc[p["i"]].reset_index(drop=True)
    idx = pd.concat([pd.DataFrame({"쪽": np.arange(len(p)) // 4 + 1, "위에서": np.arange(len(p)) % 4 + 1, "묶음": p["kind"]}), describe(x)], axis=1)
    k = pd.DataFrame({a: b.astype(int) for a, b in kinds(x).items()} | {"먼저 +10%": ((x["up0.1"] > 0) & ((x["dn0.1"] == 0) | (x["up0.1"] < x["dn0.1"]))).astype(int), "250일 안 +10%": (x["up0.1"] > 0).astype(int), "250일 안 +20%": (x["up0.2"] > 0).astype(int)})
    return idx, k.assign(group=p["kind"].to_numpy(), charts=1).groupby("group", sort=False).sum().reset_index()


def blind30(m: op.Market, key: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(private index by question and side, counts for winners and failures, also split by whether the user had picked the winner)."""
    col, rows_ = {s: j for j, s in enumerate(m.symbols)}, []
    for q in key.sort_values("number").itertuples():
        for side in ("winner", "failure"):
            j, t = col[str(getattr(q, f"{side}_symbol"))], int(np.searchsorted(m.dates, pd.Timestamp(getattr(q, f"{side}_date"))))
            b = before(m.close[:, j], m.volume[:, j])
            x = follow(m.open[:, j], m.close[:, j], m.volume[:, j], b["sigma"].astype(float), np.array([t]))
            rows_.append({"number": q.number, "side": q.winner_side if side == "winner" else "AB".replace(q.winner_side, ""), "winner": side == "winner", "right": q.number not in WRONG} | {k: v[0] for k, v in x.items()})
    x = pd.DataFrame(rows_)
    idx = pd.concat([pd.DataFrame({"문항": x["number"], "쪽": x["side"], "결과": np.where(x["winner"], "큰 승자", "실패"), "내 답": np.where(x["right"], "맞음", "틀림")}), describe(x)], axis=1)
    out = []
    for name, g in {"큰 승자": x[x["winner"]], "실패": x[~x["winner"]], "실패, 내가 맞힌 문항": x[~x["winner"] & x["right"]], "실패, 내가 틀린 문항": x[~x["winner"] & ~x["right"]]}.items():
        hit = lambda c, n=SPAN: int(((g[c] > 0) & (g[c] <= n)).sum())
        out.append({"group": name, "charts": len(g), "up0.1_in20": hit("up0.1", 20), "up0.1": hit("up0.1"), "up0.2": hit("up0.2"), "up0.3": hit("up0.3"), "up0.5": hit("up0.5"), "dn0.1": hit("dn0.1"), "dn0.2": hit("dn0.2"), "up_first": int(((g["up0.1"] > 0) & ((g["dn0.1"] == 0) | (g["up0.1"] < g["dn0.1"]))).sum())}
                   | {a: int(b.sum()) for a, b in kinds(g).items()})
    return idx, pd.DataFrame(out)


# --------------------------------------------------------------------------- real cases, private

def cases(d: pd.DataFrame, used: set, per: int = 4, pairs: int = 12) -> list[tuple[str, list[int]]]:
    """[(heading, rows)]: buying days taken with a fixed seed, no name twice, none of the names of the first 60 charts."""
    rng, used, full, out = np.random.default_rng(SEED), set(used), (d["room"] >= SPAN).to_numpy(), []
    col = d["col"].to_numpy()

    def draw(pool: np.ndarray, n: int) -> list[int]:
        got = []
        for i in rng.permutation(np.flatnonzero(pool)):
            if col[i] not in used:
                used.add(int(col[i]))
                got.append(int(i))
                if len(got) == n:
                    break
        return got

    b = band(d["max60"].to_numpy(float))
    for i in range(2, 7):
        out.append((f"1부. 60거래일 안의 최고 종가가 {BAND_NAMES[i]}", draw(full & (b == i), per)))
    for name, at in kinds(d).items():
        if name != "크게 오르고 유지":
            out.append((f"2부. {name}", draw(full & at.to_numpy(), per)))
    for name, (_, good, bad) in early(d).items():
        p, n = twins(d, good.to_numpy(), bad.to_numpy()), 0
        for r in p.iloc[rng.permutation(len(p))].itertuples():
            if n == pairs // 2:
                break
            if r.col in used or r.other_col in used:
                continue
            used |= {int(r.col), int(r.other_col)}
            two = [int(r.i), int(r.j)]
            out.append((f"3부. {name}: 같은 날, 비슷한 변동성, 20일째까지 비슷했던 두 종목 ({n + 1})", two if rng.random() < .5 else two[::-1]))
            n += 1
    return out


def book(m: op.Market, d: pd.DataFrame, sets: list, names: dict, tables: list, file: Path, back: int = 120) -> int:
    plt = bm.use_fonts()
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams["axes.unicode_minus"] = False
    flat = [(h, i) for h, rows_ in sets for i in rows_]
    with PdfPages(file) as pdf:
        for title, t in tables:                                    # the index of the older charts first
            for a in range(0, len(t), 30):
                fig, ax = plt.subplots(figsize=(15, 10))
                ax.axis("off")
                x = t.iloc[a:a + 30]
                g = ax.table(cellText=x.astype(str).to_numpy(), colLabels=list(x), loc="upper left", cellLoc="left")
                g.auto_set_font_size(False), g.set_fontsize(7.5), g.auto_set_column_width(range(x.shape[1])), g.scale(1, 1.25)
                ax.set_title(f"{title} (개인 보관용, 외부 공유 금지)", loc="left", fontsize=11)
                pdf.savefig(fig), plt.close(fig)
        for a in range(0, len(flat), 4):
            fig, axes = plt.subplots(4, 1, figsize=(11, 15.5))
            for ax in axes[len(flat) - a:]:
                ax.axis("off")
            for ax, (head, i) in zip(axes, flat[a:a + 4]):
                r = d.iloc[i]
                t, j = int(r["t"]), int(r["col"])
                day = np.arange(max(t - back, 0), min(t + SPAN, len(m.dates) - 1) + 1)
                entry = float(m.open[t + 1, j])
                pct = lambda v: 100 * (v[day, j] / entry - 1)
                ax.axvspan(.5, EARLY + .5, color="#f3f2ee", zorder=0)
                ax.fill_between(day - t, pct(m.low), pct(m.high), color="#c9d8ea", linewidth=0)
                ax.plot(day - t, pct(m.close), color="#1c5cab", linewidth=1.4)
                ax.axvline(.5, color=bm.INK, linewidth=1), ax.axhline(0, color="#999999", linewidth=.8)
                for level in (-20, -10, 10, 20, 30, 50):
                    ax.axhline(level, color="#e2e0d8", linewidth=.7, linestyle=(0, (4, 3)), zorder=0)
                x = describe(d.iloc[[i]]).iloc[0]
                ax.set_title(f"{head}\n{names.get(m.symbols[j], '')} ({m.symbols[j]}) | 매수 {m.dates[t + 1].date()} 시가 | 최고 {100 * r['max250']:+.0f}% ({int(r['max250_day'])}일째), 최저 {100 * r['min250']:+.0f}% ({int(r['min250_day'])}일째), 끝 {100 * r['end250']:+.0f}% | {x['유형']}", fontsize=8.5, loc="left")
                ax.set_ylabel("매수가 대비 %"), ax.set_xlim(-back, SPAN)
            fig.suptitle("CRSP 실제 가격(배당·분할 수정). 세로선 오른쪽은 지나고 나서 본 경로, 회색 바탕은 산 뒤 20거래일. 외부 공유 금지", fontsize=9, x=.01, ha="left")
            fig.tight_layout(rect=(0, 0, 1, .985))
            pdf.savefig(fig), plt.close(fig)
    return len(flat)


# --------------------------------------------------------------------------- run

SAME = {"max20": "close_max20", "max60": "close_max60", "max250": "close_max250", "min20": "close_min20", "min250": "close_min250", "end20": "end20", "end60": "end60", "end250": "end250", "up0.1": "close_up0.1", "up0.3": "close_up0.3", "up0.5": "close_up0.5", "dn0.1": "close_dn0.1", "dn0.2": "close_dn0.2", "visits": "visits0.1"}
CHOOSE = ["t", "col", "room", "close_up0.5", "close_before0.5", "close_max60", "close_min60", "after0.5", "again0.5"]


def compare(d: pd.DataFrame, days: dict) -> dict:
    """Rows that differ from the stored ones, per measure (a level touched within the rounding of float32 may differ)."""
    out = {"rows": int((d["t"].to_numpy() != days["t"]).sum() + (d["col"].to_numpy() != days["col"]).sum())}
    for a, b in SAME.items():
        x, y = d[a].to_numpy(float), np.asarray(days[b], float)
        out[a] = int((~((np.abs(x - y) <= 1e-4 * (1 + np.abs(y))) | (~np.isfinite(x) & ~np.isfinite(y)))).sum())
    return out


def tables(m: op.Market, d: pd.DataFrame, rises: pd.DataFrame, log=print) -> dict:
    t = {"bands": table_bands(d), "next": table_next(d), "before": table_before(d), "labels": table_labels(d), "ledger": table_ledger(d, rises)}
    log("크기별 표 끝")
    t["filter"], t["filter_rises"] = table_filter(d, rises, m.close)
    t["kinds"], t["overlap"] = table_kinds(d)
    log("유형 표 끝")
    t["early"], t["early_diff"], t["early_years"] = table_early(d)
    return t


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="작은 상승과 실패 경험 (C-16 1단계 보완)")
    ap.add_argument("what", choices=("dry", "run"))
    for k in ("days", "rises", "share", "info", "key"):
        ap.add_argument(f"--{k}", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--code", default="")
    a = ap.parse_args(argv)
    t0, public, private = time.time(), a.out / "public", a.out / "charts_private"
    say = lambda what: print(f"[{time.time() - t0:5.0f}초, {a8.peak_mb() or 0:,.0f} MB] {what}", flush=True)
    if (public / "DONE").exists():
        raise SystemExit("결과가 이미 있음: 다시 돌리지 않음")
    want = list(dict.fromkeys(CHOOSE + list(SAME.values())))
    if a.what == "dry":
        m = op.dry_market(names=200, sessions=1100)
        x, _, _ = op.every_day(m, lambda _: None)
        days, rises = {k: x[k] for k in want}, pd.concat([op.all_rises(m, k).assign(drop=k) for k in (.2, .1, .3)], ignore_index=True)
    else:
        m = op.read_input(a.share)
        x = pd.read_parquet(a.days, columns=want)
        days, rises = {k: x[k].to_numpy() for k in want}, pd.read_parquet(a.rises, columns=["col", "low", "top", "size", "eligible", "drop"])
    if m.dates[-1] > pd.Timestamp("2023-12-31") and a.what == "run":
        raise SystemExit("2024년 자료가 들어 있음")
    del x
    d = rows(m, say)
    differ = compare(d, days)
    say(f"저장된 C-16 값과 다른 행: {differ}")
    if differ["rows"] or max(differ.values()) > len(d) * 1e-5:
        raise SystemExit("저장된 C-16 값과 맞지 않음")
    t = tables(m, d, rises, say)
    index = []
    idx, t["charts60"] = charts60(d, days)
    index.append(("기존 차트 60장(opportunity_60.pdf)을 새 유형으로 다시 찾기", idx))
    if a.key:
        idx30, t["blind30"] = blind30(m, pd.read_csv(a.key, dtype={"winner_symbol": str, "failure_symbol": str}))
        index.append(("블라인드 30문항의 양쪽을 새 유형으로 다시 찾기", idx30))
    op.save(public, t)
    private.mkdir(parents=True, exist_ok=True)
    names = pd.read_csv(a.info, dtype={"symbol": str, "name": str}).set_index("symbol")["name"].fillna("").to_dict() if a.info else {}
    sets = cases(d, set(d["col"].to_numpy()[op.choose(days)["i"]].tolist()))
    n = book(m, d, sets, names, index, private / "experience_cases.pdf")
    say(f"표와 실제 차트 {n}장 저장")
    del d, days
    ref = rows(op.reorder(m, apart=True), lambda _: None)
    r = {"bands": table_bands(ref), "next": table_next(ref), "early": table_early(ref)[0]}
    r["kinds"], _ = table_kinds(ref)
    op.save(public, r, "ref2_")
    meta = {"task": "C-16 step 1, supplement", "code": a.code, "group": 0, "differ_from_stored": differ, "charts": n, "accounts_run": False, "seconds": round(time.time() - t0, 1), "peak_memory_mb": a8.peak_mb(), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (public / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (public / "DONE").write_text(meta["finished"] + "\n", encoding="utf-8")
    say(f"끝: {public}")


if __name__ == "__main__":
    main()
