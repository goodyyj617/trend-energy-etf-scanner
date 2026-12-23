"""저장된 사건 표만으로 손익비 · 꼬리 기여도 · 임계값 의존성을 읽는다 (C-07, 1단계). Observation only: no rule, no pass mark.

    python -m lab.payoff_saved --edge DIR --path DIR --out DIR

Reads the per-event rows that C-04 (`path_01/private/events.parquet`) and C-06 (`edge_02_rehearse/private/{events,rises}_0.parquet`)
already stored for group 0. The price panel is not opened. Writes tables without symbols to out/public.

Every return is "next normal open -> close of session h" (h = 5, 20, 60): the position is assumed closed at a date fixed
beforehand, so nothing sells at a peak.

win = share of events with a return above 0 · gain, loss = mean return of the events above / at or below 0
payoff = gain / |loss| · even = (1 - win) / win, the payoff at which the mean is zero · factor = sum of gains / |sum of losses|
top5_net = sum of the best 5% / sum of all · top5_gross = sum of the best 5% / sum of gains · without5 = mean of the other 95%
`noedge_*` = the same numbers for a log-normal price with zero expected return and the usual volatility of the event's own fifth.
"""
from __future__ import annotations

import argparse
import json
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from . import edge_confirm as ec
from .edge_study import H, block_of, interval

LEAST = 100                          # smallest group that is reported
FIFTH_VOL = np.array([np.nan, 0.012243, 0.017077, 0.022229, 0.028905, 0.042790])      # median 60-day volatility of each fifth (base_rate.csv of C-05)
RISE = {"초기": (0.20, 0.225, 0.25, 0.30, 0.40, 9), "5일": (0.15, 0.17, 0.20, 0.25, 0.35, 9), "60일": (0.30, 0.35, 0.40, 0.50, 0.75, 9), "조정": (0.30, 0.35, 0.45, 0.60, 0.90, 99)}
DEPTHS = (-0.05, -0.10, -0.15, -0.20, -0.30)


def norm_cdf(x: np.ndarray) -> np.ndarray:
    return 0.5 * (1 + np.vectorize(erf, otypes=[float])(np.asarray(x) / sqrt(2)))


def no_edge(sigma: np.ndarray, h: int) -> dict:
    """win, gain, loss of a zero-mean log-normal with daily volatility sigma, pooled over the events."""
    s = np.asarray(sigma, "float64") * sqrt(h)
    s = s[np.isfinite(s) & (s > 0)]
    if not len(s):
        return {"noedge_win": np.nan, "noedge_payoff": np.nan}
    win = norm_cdf(-s / 2)                               # P(return > 0)
    mass = norm_cdf(s / 2) - norm_cdf(-s / 2)            # E[return; return > 0] = -E[return; return <= 0]
    w = win.mean()
    return {"noedge_win": w, "noedge_payoff": (mass.mean() / w) / (mass.mean() / (1 - w))}


def payoff(x: np.ndarray) -> dict:
    x = np.sort(np.asarray(x, "float64"))
    up, dn = x[x > 0], x[x <= 0]
    r = {"win": len(up) / len(x), "gain": up.mean(), "loss": dn.mean(), "mean": x.mean(), "median": np.median(x), "skew": float(pd.Series(x).skew())}
    r |= {"payoff": r["gain"] / -r["loss"], "even": (1 - r["win"]) / r["win"], "factor": up.sum() / -dn.sum()}
    for k in (1, 5, 10):
        n = max(int(round(len(x) * k / 100)), 1)
        r |= {f"top{k}_net": x[-n:].sum() / x.sum() if x.sum() > 0 else np.nan, f"top{k}_gross": x[-n:].sum() / up.sum(), f"without{k}": x[:-n].mean(), f"trim{k}": x[n:-n].mean(), f"line{k}": x[-n]}
    return r


def payoff_interval(x: np.ndarray, block: np.ndarray, boot: int = 1000) -> dict:
    """95% interval of win, payoff and payoff - even from resampling whole blocks of time."""
    x = np.asarray(x, "float64")
    g = pd.DataFrame({"b": block, "u": x > 0, "g": np.where(x > 0, x, 0), "l": np.where(x > 0, 0, -x), "n": 1.0}).astype({"u": float}).groupby("b").sum().to_numpy()
    u, a, l, n = g[np.random.default_rng(20261222).integers(0, len(g), (boot, len(g)))].sum(axis=1).T
    with np.errstate(all="ignore"):
        p, e = (a / u) / (l / (n - u)), (n - u) / u
    q = lambda v: np.nanquantile(v, [.025, .975])
    (a1, a2), (b1, b2) = q(p), q(p - e)
    return {"payoff_low": a1, "payoff_high": a2, "margin_low": b1, "margin_high": b2}


def row(e: pd.DataFrame, h: int, sigma: np.ndarray, **key) -> dict:
    x = e[f"ret{h}"].to_numpy("float64")
    cost = 2 * ec.one_way(e) if "cap" in e else np.full(len(e), np.nan)       # the two window rises were stored without their size
    r = {**key, "h": h, "n": len(e), "names": e["symbol"].nunique() if "symbol" in e else e["col"].nunique(), **payoff(x), **payoff_interval(x, block_of(e, h)), **no_edge(sigma[e["fifth"].to_numpy(int)], h)}
    r["mean_low"], r["mean_high"] = interval(x, block_of(e, h))[1:]
    r["rel"], r["rel_low"], r["rel_high"] = interval(e[f"rel{h}"], block_of(e, h))
    r |= {"cost": cost.mean(), "net40bp_mean": r["mean"] - 0.004}
    if np.isfinite(cost).all():
        r |= {f"net_{k}": v for k, v in payoff(x - cost).items() if k in ("mean", "median", "win", "gain", "loss", "payoff", "even", "factor", "without5")}
    best = e.iloc[np.argsort(x)[-max(int(round(len(x) * .05)), 1):]]
    years = best["y"].value_counts(normalize=True)
    who = best["symbol"] if "symbol" in best else best["col"]
    r |= {"top5_names": who.nunique(), "top5_years": len(years), "top5_busiest_year": int(years.index[0]), "top5_busiest_share": years.iloc[0], "top5_quarters": best["q"].nunique()}
    r |= {"up": e[f"up{h}"].median(), "dn": e[f"dn{h}"].median(), "hit50": (e[f"up{h}"] >= .5).mean(), "hit30": (e[f"up{h}"] >= .3).mean(), "hitdn20": (e[f"dn{h}"] <= -.2).mean(), "ret30": (x >= .3).mean(), "retdn20": (x <= -.2).mean()}
    return r


def sets_of(d: pd.DataFrame, rises: pd.DataFrame) -> dict[str, pd.DataFrame]:
    j = d[d["question"] == "Q3"]
    return {"+10% 날": j, "5일": rises[rises["event"] == "5일"], "초기": d[d["question"] == "Q1"], "60일": rises[rises["event"] == "60일"], "조정": d[d["question"] == "Q2"]}


def tables(d: pd.DataFrame, rises: pd.DataFrame, sigma: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, mix = [], []
    for name, e in sets_of(d, rises).items():
        for f in range(1, 6):
            mix.append({"event": name, "fifth": f, "n": int((e["fifth"] == f).sum()), "share": (e["fifth"] == f).mean(), "winners30": (e.loc[e["up60"] >= .3, "fifth"] == f).mean(), "losers20": (e.loc[e["dn60"] <= -.2, "fifth"] == f).mean()})
        groups = {("전체", "전체"): e} | {("변동성", f"{f}/5"): e[e["fifth"] == f] for f in range(1, 6)} | {("시기", k): e[(e["y"] >= a) & (e["y"] <= z)] for k, a, z in ec.ERAS}
        if name in RISE:
            edges = RISE[name]
            groups |= {("오른 폭", f"{100 * a:g}–{100 * z:g}%" if z < 9 else f"{100 * a:g}% 이상"): e[(e["rise"] >= a - 1e-6) & (e["rise"] < z - 1e-6)] for a, z in zip(edges, edges[1:])}
        if name == "+10% 날":
            groups |= {("고가까지", k): e[(e["high"] >= a) & (e["high"] < z)] for a, z, k in ec.PLACES}
        if "money" in e:
            groups |= {("거래대금", k): e[(e["money"] >= a) & (e["money"] < z)] for k, a, z in ec.MONEY}
        for (split, value), g in groups.items():
            for h in H:
                g1 = g[np.isfinite(g[f"ret{h}"]) & np.isfinite(g[f"rel{h}"])]
                if len(g1) >= LEAST:
                    rows.append(row(g1, h, sigma, event=name, split=split, value=value))
    return pd.DataFrame(rows), pd.DataFrame(mix)


def path_tables(e: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """States of C-04, whose rows hold the usual volatility and the worst close before the best close."""
    adverse, units = [], []
    for st, whole in e.groupby("state"):
        for h in (20, 60):
            for f in (0, 1, 2, 3, 4, 5):
                g = whole if f == 0 else whole[whole["fifth"] == f]
                s = g["vol60"].to_numpy() * sqrt(h)
                up, dn, ag = (g[f"{k}{h}"].to_numpy() for k in ("up", "down", "against"))
                if f == 0 or len(g) >= LEAST:
                    key = {"state": st, "h": h, "fifth": f, "n": len(g), "vol60": g["vol60"].median()}
                    units.append({**key, "up_pct": np.nanmedian(up), "dn_pct": np.nanmedian(dn), "up_sigma": np.nanmedian(np.log1p(up) / s), "dn_sigma": np.nanmedian(np.log1p(dn) / s),
                                  "up30": (up >= .3).mean(), "dn20": (dn <= -.2).mean(), "up1s": (np.log1p(up) >= s).mean(), "dn1s": (np.log1p(dn) <= -s).mean(), "up2s": (np.log1p(up) >= 2 * s).mean(), "dn2s": (np.log1p(dn) <= -2 * s).mean()})
                    for lo, hi, name in ((.3, .5, "+30–50%"), (.5, 1, "+50–100%"), (1, 1e9, "+100% 이상"), (.3, 1e9, "+30% 이상"), (0, .3, "+30% 미만")):
                        k = (up >= lo) & (up < hi)
                        if k.sum() >= LEAST:
                            adverse.append({**key, "best": name, "n_best": int(k.sum()), "share": k.mean(), **{f"q{q}": np.quantile(ag[k], q / 100) for q in (10, 25, 50, 75, 90)}, "q50_sigma": np.median(np.log1p(ag[k]) / s[k]),
                                            **{f"below{int(-100 * x)}": (ag[k] <= x).mean() for x in DEPTHS}, "ret": g[f"ret{h}"].to_numpy()[k].mean(), "ret_median": np.median(g[f"ret{h}"].to_numpy()[k]), "best_median": np.median(up[k])})
    return pd.DataFrame(adverse), pd.DataFrame(units)


def strength(e: pd.DataFrame) -> pd.DataFrame:
    """The same rise read twice: as a percentage and against the name's own volatility (rise / (vol60 x sqrt(days))), in ten equal groups each."""
    rows, g = [], e[(e["state"] == "초기") & (e["speed"] > 0) & (e["vol60"] > 0)].copy()
    g["%"], g["σ"] = np.log1p(g["rise"]), np.log1p(g["rise"]) / (g["vol60"] * np.sqrt(g["speed"]))
    g["y"] = g["year"]
    for unit in ("%", "σ"):
        part = np.ceil(g[unit].rank(pct=True, method="first") * 10).astype(int)
        for k, x in g.groupby(part):
            for h in H:
                s = x["vol60"] * sqrt(h)
                r = payoff(x[f"ret{h}"].dropna())
                m, lo, hi = interval(x[f"ret{h}"], x["y"])
                rows.append({"unit": unit, "tenth": k, "h": h, "n": len(x), "middle": x[unit].median(), "rise": x["rise"].median(), "speed": x["speed"].median(), "vol60": x["vol60"].median(), "fifth5": (x["fifth"] == 5).mean(),
                             **{c: r[c] for c in ("win", "gain", "loss", "payoff", "even", "mean", "median", "without5")}, "mean_low": lo, "mean_high": hi,
                             "up": x[f"up{h}"].median(), "dn": x[f"down{h}"].median(), "up30": (x[f"up{h}"] >= .3).mean(), "dn20": (x[f"down{h}"] <= -.2).mean(),
                             "up_sigma": (np.log1p(x[f"up{h}"]) / s).median(), "dn_sigma": (np.log1p(x[f"down{h}"]) / s).median()})
    return pd.DataFrame(rows)


def run(edge: Path, path: Path, out: Path) -> None:
    public = Path(out) / "public"
    public.mkdir(parents=True, exist_ok=True)
    sigma = FIFTH_VOL
    d, r = pd.read_parquet(edge / "events_0.parquet"), pd.read_parquet(edge / "rises_0.parquet")
    e = pd.read_parquet(path / "events.parquet")
    a, m = tables(d, r, sigma)
    b, u = path_tables(e)
    for name, t in (("payoff", a), ("mix", m), ("adverse", b), ("units", u), ("strength", strength(e))):
        t.to_csv(public / f"{name}.csv", index=False)
    (public / "meta.json").write_text(json.dumps({"task": "C-07", "version": "v1", "source": "stored event rows of C-04 and C-06 (rehearsal), group 0 of 10, 1994-2023", "panel_opened": False, "rows": {"events": len(d), "rises": len(r), "states": len(e)},
                                                 "sigma_by_fifth": sigma[1:].tolist(), "smallest_group": LEAST, "holdout_2024_used": False}, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="저장된 사건 표로 손익비와 꼬리 기여도 읽기")
    ap.add_argument("--edge", type=Path, required=True)
    ap.add_argument("--path", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    run(a.edge, a.path, a.out)


if __name__ == "__main__":
    main()
