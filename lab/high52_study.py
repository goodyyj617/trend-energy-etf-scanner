"""C-15: 52주 고가에서 먼 후보를 빼면 돈에 보탬이 되는가, 실패 횟수만 줄어드는가 (group 0, 저장된 거래표만, 탐색).

    python -m lab.high52_study --trades FILE --sha HASH --rows FILE --expected DIR --out DIR --code HASH

No price is read and no trade is calculated. The outcomes, the distance to the 52-week high and the thirds are the stored rows of C-13
(lab/winner_study.py, commit 4d13fc9). The lines about that distance in the stored tables of C-13 must come out again, digit for digit,
before anything new is written. Definitions shared with G-14: docs/research/lab/2026-12-28_high52_01_definition.md.

Two samples stand side by side: the strong signals (compared with their pool, e_) and every eligible name of each 20th session (g_).
The third of C-13 ranks a signal among all signals of 29 years: it describes, nobody could have used it on the day.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import asym_study as a8
from . import breadth_study as bs
from . import winner_study as ws

HORIZONS = (60, 250)
NEW, NEAR, MIDDLE, FAR, ALL = "신고가 (0%)", "−10% 이상 0% 미만", "−30% 이상 −10% 미만", "−30% 미만", "모두"
BANDS = (NEW, NEAR, MIDDLE, FAR)
CLOSE, AWAY = "고가 10% 안", "10%보다 먼 곳"
LOW, HIGH = "먼 1/3 (C-13)", "가까운 1/3 (C-13)"
SAMPLES = {"강세 신호": ("signal", "e_", "s_high"), "전체 적격": ("grid", "g_", "g_high")}
RULES = {"먼 1/3 제외": LOW, "−10% 미만 제외": AWAY, "−30% 미만 제외": FAR}
GAPS = {f"{CLOSE} − {AWAY}": (CLOSE, AWAY), f"{HIGH} − {LOW}": (HIGH, LOW)}
LOOKS = {**ws.LOOKS, "1994–2003": (1994, 2003, ()), "2004–2013": (2004, 2013, ()), "2014–2022": (2014, 2022, ())}
SMALL, READ, DIGITS = 5, 20, 6                                      # cells that are only counted, cells that are read, digits of the distance
AT = ("실패", "그 사이", "큰 승자")
MEASURES = ("net", "rel", "fail", "win")
KEPT = ["t", "date", "col", "fifth", "cell", "year", "month", "signal", "grid", "valid", "high", "sigma", "p_high", "s_high", "g_high",
        *(f"{k}{h}" for h in HORIZONS for k in ("net", "how", *ws.OUT[:3])), *(f"{p}{k}{h}" for h in HORIZONS for p in ("e_", "g_") for k in ws.OUT)]
EXPECTED = {"rows": 204950, "강세 신호": 4182, "전체 적격": 75154}
LAST = 2022                                                          # year of the last signal


# --------------------------------------------------------------------------- the stored rows

def distance(high: pd.Series) -> pd.Series:
    """Close / highest close of the last 252 sessions - 1, to six digits: a name at its high whose prices differ in the last digit stands at 0."""
    return high.astype(float).round(DIGITS) + 0.0


def band(high: pd.Series) -> pd.Series:
    x = distance(high)
    return pd.Series(np.select([x == 0, x >= -.1, x >= -.3, x < -.3], BANDS, None), high.index, dtype=object)


def sample(d: pd.DataFrame, name: str, h: int) -> pd.DataFrame:
    """Evaluated rows of C-13 (valid, sold, with a pool): x = distance, band, third (-1 far .. 1 near), net, rel = net - pool."""
    flag, e, third = SAMPLES[name]
    g = d[d[flag] & d["valid"] & d[f"net{h}"].notna() & d[f"{e}net{h}"].notna()]
    out = g[["t", "col", "year", "month", "cell", "fifth", "sigma"]].assign(x=distance(g["high"]), band=band(g["high"]), third=g[third], **{k: g[f"{k}{h}"] for k in ws.OUT}, **{f"e_{k}": g[f"{e}{k}{h}"] for k in ws.OUT})
    return out.assign(rel=out["net"] - out["e_net"]).reset_index(drop=True)


def inside(g: pd.DataFrame, group: str) -> pd.Series:
    if group in BANDS:
        return g["band"] == group
    return {ALL: pd.Series(True, g.index), CLOSE: g["band"].isin((NEW, NEAR)), AWAY: g["band"].isin((MIDDLE, FAR)), LOW: g["third"] == -1, HIGH: g["third"] == 1}[group]


def look(g: pd.DataFrame, name: str) -> pd.DataFrame:
    a, z, out = LOOKS[name]
    return g[g["year"].between(a, z) & ~g["year"].isin(out)]


def hide(t: pd.DataFrame, counts: tuple = ("n", "days", "years", "names", "horizon", "at_least")) -> pd.DataFrame:
    """A cell of fewer than SMALL rows keeps its counts only."""
    t = t.copy()
    cols = [c for c in t.select_dtypes("number") if c not in counts and not c.startswith("days_")]
    t[cols] = t[cols].astype(float).where(t["n"] >= SMALL)
    return t


# --------------------------------------------------------------------------- 1. what is avoided, what is given up

def ledger(g: pd.DataFrame, gone: pd.Series, h: int, boot: ws.Boot) -> dict:
    """The same amount in every trade. Sums are in units of one trade. with_cash = the money of the removed trades earns 0;
    with_others = each removed trade is replaced by the mean of the kept candidates of its month (0 in a month without one)."""
    a, b, n = g[gone], g[~gone], len(g)
    month = b.groupby("month")["net"].mean()
    there = a["month"].map(month)
    out = {"n": n, "n_removed": len(a), "n_kept": len(b), "share_removed": len(a) / n}
    for k in ("fail", "deep", "win"):
        out |= {f"{k}_all": int(g[k].sum()), f"{k}_removed": int(a[k].sum()), f"share_of_{k}_removed": a[k].sum() / g[k].sum(), f"rate_{k}_all": g[k].mean(), f"rate_{k}_removed": a[k].mean(), f"rate_{k}_kept": b[k].mean()}
    out |= {"loss_all": -g["net"].clip(upper=0).sum(), "gain_all": g["net"].clip(lower=0).sum(), "loss_avoided": -a["net"].clip(upper=0).sum(), "gain_forgone": a["net"].clip(lower=0).sum()}
    out |= {"net_removed": out["gain_forgone"] - out["loss_avoided"]}
    out |= {f"{word}_{part}": x[k].mean() for word, k in (("mean", "net"), ("rel", "rel")) for part, x in (("all", g), ("removed", a), ("kept", b))}
    out |= {"median_all": g["net"].median(), "median_removed": a["net"].median(), "median_kept": b["net"].median()}
    out |= {"kept_minus_all": out["mean_kept"] - out["mean_all"], "with_cash": b["net"].sum() / n, "with_others": (b["net"].sum() + there.fillna(0).sum()) / n, "no_other_that_month": int(there.isna().sum())}
    i = bs.interval(b, ["net"], h, boot, np.sort(g["month"].unique()), g)
    return out | {"kept_minus_all_lo": i.get("net_lo", np.nan), "kept_minus_all_hi": i.get("net_hi", np.nan)}


def table_ledger(x: dict, boot: ws.Boot) -> pd.DataFrame:
    return pd.DataFrame([{"sample": name, "horizon": h, "rule": rule, **ledger(g, inside(g, group), h, boot)} for (name, h), g in x.items() for rule, group in RULES.items()])


def table_turned(x: dict) -> pd.DataFrame:
    """Where the same trades stood after 60 and after 250 sessions."""
    rows = []
    place = lambda g: np.where(g["fail"] == 1, AT[0], np.where(g["win"] == 1, AT[2], AT[1]))
    for name in SAMPLES:
        a, b = (x[name, h].assign(at=place(x[name, h])).set_index(["t", "col"]) for h in HORIZONS)
        m = a[["band", "third", "at", "net"]].join(b[["at", "net"]], rsuffix="_later", how="inner")
        for rule, group in {ALL: ALL, **RULES}.items():
            gone = inside(m, group)
            for part, z in ((ALL, m),) if rule == ALL else (("제외한 거래", m[gone]), ("남은 거래", m[~gone])):
                for p in AT:
                    of = z[z["at"] == p]
                    for q in AT:
                        s = of[of["at_later"] == q]
                        rows.append({"sample": name, "rule": rule, "part": part, "at60": p, "at250": q, "n": len(s), "of_at60": len(s) / len(of) if len(of) else np.nan, "net60": s["net"].mean(), "net250": s["net_later"].mean()})
    return hide(pd.DataFrame(rows), ("n", "of_at60"))


# --------------------------------------------------------------------------- 2. when, 4. at which distance

def tell(g: pd.DataFrame) -> dict:
    if not len(g):
        return {"n": 0}
    q = g["net"].quantile([.05, .25, .5, .75, .95]).to_numpy()
    return {"n": len(g), "days": g["t"].nunique(), "years": g["year"].nunique(), "names": g["col"].nunique(), "fail": g["fail"].mean(), "deep": g["deep"].mean(), "win": g["win"].mean(), "mean": g["net"].mean(), "q05": q[0], "q25": q[1], "median": q[2], "q75": q[3], "q95": q[4], "positive": (g["net"] > 0).mean(),
            "rel": g["rel"].mean(), "pool_mean": g["e_net"].mean(), "pool_fail": g["e_fail"].mean(), "pool_win": g["e_win"].mean(), "sigma": g["sigma"].median(), "distance": g["x"].median()}


def table_bands(x: dict, boot: ws.Boot) -> pd.DataFrame:
    rows = []
    for (name, h), g in x.items():
        months = np.sort(g["month"].unique())
        for b in (*BANDS, ALL):
            z = g[inside(g, b)]
            rows.append({"sample": name, "horizon": h, "band": b, **tell(z), "share": len(z) / len(g), "part_net": z["net"].sum() / len(g), "part_rel": z["rel"].sum() / len(g), **bs.interval(z, ["net", "rel", "fail"], h, boot, months)})
    return hide(pd.DataFrame(rows))


def table_periods(x: dict) -> pd.DataFrame:
    rows = []
    for (name, h), g in x.items():
        for w in LOOKS:
            z = look(g, w)
            rows += [{"sample": name, "horizon": h, "look": w, "group": k, **tell(z[inside(z, k)])} for k in (ALL, CLOSE, AWAY, HIGH, LOW, *BANDS)]
    return hide(pd.DataFrame(rows))


def table_gaps(x: dict, boot: ws.Boot) -> pd.DataFrame:
    """Near minus far in the same period; rel and x_fail have the pool of the day taken off first."""
    rows, cols = [], [*MEASURES, "x_fail", "x_win"]
    for (name, h), g in x.items():
        g = g.assign(x_fail=g["fail"] - g["e_fail"], x_win=g["win"] - g["e_win"])
        for w in LOOKS:
            z = look(g, w)
            for word, (near, far) in GAPS.items():
                a, b = z[inside(z, near)], z[inside(z, far)]
                row = {"sample": name, "horizon": h, "look": w, "gap": word, "n_near": len(a), "n_far": len(b)}
                if min(len(a), len(b)) >= SMALL:
                    row |= {k: a[k].mean() - b[k].mean() for k in cols} | bs.interval(a, cols, h, boot, np.sort(z["month"].unique()), b)
                rows.append(row)
    return pd.DataFrame(rows).rename(columns=lambda c: c.replace("x_fail", "fail_over_pool").replace("x_win", "win_over_pool"))


# --------------------------------------------------------------------------- 3. several candidates on one day

def by_day(g: pd.DataFrame) -> pd.DataFrame:
    """One line per day: candidates, and the mean of those nearest to their high (every tie), of the others, and of all."""
    top = g["x"] == g.groupby("t")["x"].transform("max")
    cols = [*MEASURES, "sigma"]
    out = g.groupby("t").agg(n=("x", "size"), year=("year", "first"), month=("month", "first"))
    for word, z in (("top", g[top]), ("rest", g[~top]), ("day", g)):
        out = out.join(z.groupby("t")[cols].mean().add_prefix(f"{word}_"))
    return out.assign(n_top=top.groupby(g["t"]).sum(), **{f"gap_{k}": out[f"top_{k}"] - out[f"rest_{k}"] for k in cols}, **{f"over_random_{k}": out[f"top_{k}"] - out[f"day_{k}"] for k in cols}).reset_index()


def table_choice(x: dict, boot: ws.Boot) -> pd.DataFrame:
    """Every day weighs the same. gap = nearest - the others, on days where the candidates differ. over_random = nearest - the mean of
    the day = what one name drawn at random would have paid; a day on which all stand at the same distance counts as 0."""
    rows = []
    for (name, h), g in x.items():
        days = by_day(g)
        for w in LOOKS:
            z = look(days, w)
            for least in (2, 3):
                many = z[z["n"] >= least]
                differ = many[many["rest_net"].notna()]
                row = {"sample": name, "horizon": h, "look": w, "at_least": least, "one_candidate_days": int((z["n"] == 1).sum()), "n": len(many), "days": len(many), "days_all_tied": len(many) - len(differ), "days_compared": len(differ), "days_with_ties_at_the_top": int((differ["n_top"] > 1).sum()), "candidates": many["n"].mean()}
                months = np.sort(z["month"].unique())
                for word in ("top", "rest", "day"):
                    row |= {f"{word}_{k}": differ[f"{word}_{k}"].mean() for k in (*MEASURES, "sigma")}
                for word, y in (("gap", differ), ("over_random", many)):
                    cols = [f"{word}_{k}" for k in MEASURES]
                    row |= {c: y[c].mean() for c in cols} | bs.interval(y, cols, h, boot, months)
                row["share_top_better"] = (differ["gap_net"] > 0).mean()
                rows.append(row)
    return hide(pd.DataFrame(rows), ("n", "days", "horizon", "at_least", "one_candidate_days"))


# --------------------------------------------------------------------------- is it C-13?

def reproduce(d: pd.DataFrame, expected: Path, boot: ws.Boot) -> pd.DataFrame:
    """The lines of thirds.csv and features.csv about the distance to the high, calculated again from the input."""
    rows = []
    def compare(table, key, now, old):
        rows.extend({"table": table, "line": key, "what": k, "stored": old[k], "now": v, "ok": bool(np.isclose(v, old[k], rtol=2e-5, atol=1e-9, equal_nan=True))} for k, v in now.items())
    t, f = pd.read_csv(expected / "thirds.csv", keep_default_na=False, na_values=[""]), pd.read_csv(expected / "features.csv")
    for name, (flag, e, third) in SAMPLES.items():
        g = d[d[flag] & d["valid"]]
        for h in HORIZONS:
            for word, z in ((ALL, g), *((ws.PLACE[v], g[g[third] == v]) for v in ws.PLACE)):
                old = t[(t["sample"] == name) & (t["horizon"] == h) & (t["third"] == word) & (t["feature"].isna() if word == ALL else t["feature"] == "high")]
                compare("thirds", f"{name} | {h} | {word}", ws.tell(z, h, e), old.iloc[0])
            how = {"signal": "비교 집단 안의 순위", "grid": "같은 칸 안의 순위"}[flag]
            for w in ws.LOOKS:
                old = f[(f["sample"] == name) & (f["how"] == how) & (f["horizon"] == h) & (f["feature"] == "high") & (f["look"] == w)]
                compare("features", f"{name} | {h} | {w}", ws.contrast(ws.look(g, w), third, h, boot, e), old.iloc[0])
    return pd.DataFrame(rows)


def analyse(d: pd.DataFrame) -> dict:
    boot = ws.Boot()
    x = {(name, h): sample(d, name, h) for name in SAMPLES for h in HORIZONS}
    return {"ledger": table_ledger(x, boot), "turned": table_turned(x), "periods": table_periods(x), "gaps": table_gaps(x, boot), "choice": table_choice(x, boot), "bands": table_bands(x, boot)}


# --------------------------------------------------------------------------- run

def sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while part := f.read(1 << 22):
            h.update(part)
    return h.hexdigest()


def run(trades: Path, expected_sha: str, rows: Path, expected: Path, out: Path, code: str, log=print) -> None:
    t0, public = time.time(), out / "public"
    say = lambda what: log(f"[{time.time() - t0:5.0f}초, {a8.peak_mb() or 0:,.0f} MB] {what}")
    if (public / "DONE").exists():
        raise SystemExit("C-15의 결과가 이미 있음: 다시 돌리지 않음")
    if sha(trades) != expected_sha:
        raise SystemExit("공통 입력의 해시가 다름: 다른 파일로 대신하지 않고 멈춤")
    d = pd.read_parquet(trades)
    if sorted(d.columns) != sorted(KEPT) or not d.equals(pd.read_parquet(rows, columns=list(d.columns))):
        raise SystemExit("공통 입력이 C-13에 저장된 행과 다름")
    got = {"rows": len(d), **{name: len(sample(d, name, h)) for name in SAMPLES for h in HORIZONS}}
    if got != EXPECTED:
        raise SystemExit(f"개수가 다름: {got}")
    if max(d["year"].max(), pd.DatetimeIndex(d["date"]).max().year) > LAST:
        raise SystemExit("연구 구간 밖의 신호가 있음")
    check = reproduce(d, expected, ws.Boot())
    say(f"입력 {len(d):,}행, C-13과 대조: {int(check['ok'].sum())} / {len(check)}개 값이 같음")
    if not check["ok"].all():
        raise SystemExit("C-13이 재현되지 않음: 집계하지 않고 멈춤\n" + check[~check["ok"]].head(40).to_string())
    tables = analyse(d)
    public.mkdir(parents=True, exist_ok=True)
    check.to_csv(public / "check.csv", index=False, float_format="%.10g")
    for k, t in tables.items():
        t.to_csv(public / f"{k}.csv", index=False, float_format="%.8g")
    meta = {"task": "C-15", "code": code, "group": 0, "prices_read": False, "trades_calculated": False, "accounts_run": False, "counts": got, "input_sha256": expected_sha, "input_equals_c13_rows": True, "compared_with_c13": len(check), "equal": int(check["ok"].sum()),
            "distance_digits": DIGITS, "lines": [0, -.1, -.3], "resamples": ws.BOOT, "block_months": ws.BLOCK, "seed": ws.SEED, "only_counted_below": SMALL, "read_from": READ, "peak_memory_mb": a8.peak_mb(), "seconds": round(time.time() - t0, 1), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    (public / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (public / "DONE").write_text(meta["finished"] + "\n", encoding="utf-8")
    say(f"끝: {public}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="52주 고가까지의 거리와 저장된 거래표 (C-15)")
    for k in ("trades", "rows", "expected", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--code", default="")
    a = ap.parse_args(argv)
    run(a.trades, a.sha, a.rows, a.expected, a.out, a.code)


if __name__ == "__main__":
    main()
