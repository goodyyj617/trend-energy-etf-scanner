"""저장된 사건 표만으로 손익비 · 꼬리 기여도 · 임계값 의존성을 읽는다 (C-07, 1단계). Observation only: no rule, no pass mark.

    python -m lab.payoff_saved --edge DIR --path DIR --out DIR

Reads the per-event rows that C-04 (`path_01/private/events.parquet`) and C-06 (`edge_02_rehearse/private/events.parquet`)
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
from importlib.util import find_spec
from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

from . import bigmove_study as bm
from . import edge_confirm as ec
from .edge_study import H, block_of, interval

LEAST = 100                          # smallest group that is reported
FIFTH_VOL = np.array([np.nan, 0.012243, 0.017077, 0.022229, 0.028905, 0.042790])      # median 60-day volatility of each fifth (base_rate.csv of C-05)
RISE = {"초기": (0.20, 0.225, 0.25, 0.30, 0.40, 9), "조정": (0.30, 0.35, 0.45, 0.60, 0.90, 99)}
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
    cost = 2 * ec.one_way(e)
    r = {**key, "h": h, "n": len(e), "names": e["symbol"].nunique(), **payoff(x), **payoff_interval(x, block_of(e, h)), **no_edge(sigma[e["fifth"].to_numpy(int)], h)}
    r["mean_low"], r["mean_high"] = interval(x, block_of(e, h))[1:]
    r["rel"], r["rel_low"], r["rel_high"] = interval(e[f"rel{h}"], block_of(e, h))
    r |= {"cost": cost.mean(), "net40bp_mean": r["mean"] - 0.004}
    r |= {f"net_{k}": v for k, v in payoff(x - cost).items() if k in ("mean", "median", "win", "gain", "loss", "payoff", "even", "factor", "without5")}
    best = e.iloc[np.argsort(x)[-max(int(round(len(x) * .05)), 1):]]
    years = best["y"].value_counts(normalize=True)
    r |= {"top5_names": best["symbol"].nunique(), "top5_years": len(years), "top5_busiest_year": int(years.index[0]), "top5_busiest_share": years.iloc[0], "top5_quarters": best["q"].nunique()}
    r |= {"up": e[f"up{h}"].median(), "dn": e[f"dn{h}"].median(), "hit50": (e[f"up{h}"] >= .5).mean(), "hit30": (e[f"up{h}"] >= .3).mean(), "hitdn20": (e[f"dn{h}"] <= -.2).mean(), "ret30": (x >= .3).mean(), "retdn20": (x <= -.2).mean()}
    return r


EVENTS = {"+10% 날": "Q3", "초기": "Q1", "조정": "Q2"}


def tables(d: pd.DataFrame, sigma: np.ndarray) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, mix = [], []
    for name, q in EVENTS.items():
        e = d[d["question"] == q]
        for f in range(1, 6):
            mix.append({"event": name, "fifth": f, "n": int((e["fifth"] == f).sum()), "share": (e["fifth"] == f).mean(), "winners30": (e.loc[e["up60"] >= .3, "fifth"] == f).mean(), "losers20": (e.loc[e["dn60"] <= -.2, "fifth"] == f).mean()})
        groups = {("전체", "전체"): e} | {("변동성", f"{f}/5"): e[e["fifth"] == f] for f in range(1, 6)} | {("시기", k): e[(e["y"] >= a) & (e["y"] <= z)] for k, a, z in ec.ERAS}
        if name in RISE:
            edges = RISE[name]
            groups |= {("오른 폭", f"{100 * a:g}–{100 * z:g}%" if z < 9 else f"{100 * a:g}% 이상"): e[(e["rise"] >= a - 1e-6) & (e["rise"] < z - 1e-6)] for a, z in zip(edges, edges[1:])}
        if name == "+10% 날":
            groups |= {("고가까지", k): e[(e["high"] >= a) & (e["high"] < z)] for a, z, k in ec.PLACES}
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
    d = pd.read_parquet(edge / "events.parquet")
    e = pd.read_parquet(path / "events.parquet")
    a, m = tables(d, sigma)
    b, u = path_tables(e)
    for name, t in (("payoff", a), ("mix", m), ("adverse", b), ("units", u), ("strength", strength(e))):
        t.to_csv(public / f"{name}.csv", index=False)
    (public / "meta.json").write_text(json.dumps({"task": "C-07", "version": "v1", "source": "stored event rows of C-04 and C-06 (rehearsal), group 0 of 10, 1994-2023", "panel_opened": False, "rows": {"events": len(d), "states": len(e)},
                                                 "sigma_by_fifth": sigma[1:].tolist(), "smallest_group": LEAST, "holdout_2024_used": False}, ensure_ascii=False, indent=2), encoding="utf-8")
    if find_spec("matplotlib"):
        write_figures(public, public / "figures")


# --------------------------------------------------------------------------- figures (from the tables alone)

def write_figures(public: Path, folder: Path) -> None:
    plt = bm.use_fonts()
    folder.mkdir(parents=True, exist_ok=True)
    read = lambda n: pd.read_csv(public / f"{n}.csv")
    BLUE, ORANGE, GREY, INK = bm.BLUE, bm.ORANGE, bm.GREY, bm.INK
    a, h = read("payoff"), 60
    a = a[a["h"] == h]

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(folder / f"{name}.png", dpi=150)
        plt.close(fig)

    # 1. payoff against win rate, by volatility fifth
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.3), sharey=True, sharex=True)
    w = np.linspace(0.42, 0.66, 50)
    for ax, name in zip(axes, EVENTS):
        g = a[(a["event"] == name) & (a["split"] == "변동성")]
        ax.plot(w, (1 - w) / w, color=INK, linewidth=1.2, label="평균 수익률이 0이 되는 선")
        ax.plot(g["noedge_win"], g["noedge_payoff"], "o", color=GREY, markersize=6, label="기대수익 0인 가상 가격 (같은 변동성)")
        ax.plot(g["win"], g["payoff"], "o", color=BLUE, markersize=7, markeredgecolor="white", label="실제 사건")
        for _, r in g.iterrows():
            ax.annotate(r["value"], (r["win"], r["payoff"]), xytext=(6, -11 if r["value"] in ("2/5", "4/5") else 5), textcoords="offset points", fontsize=8, color=INK)
        ax.set_title({"+10% 날": "하루 +10% 오른 날", "초기": "60일 저점보다 +20% 오른 첫날", "조정": "+30% 상승 뒤 첫 -10%"}[name], loc="left")
        ax.set_xlabel("이긴 비율 (60거래일 수익률 > 0)")
        ax.xaxis.set_major_formatter(lambda x, _: f"{100 * x:.0f}%")
    axes[0].set_ylabel("손익비 = 평균 이익 ÷ 평균 손실")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left")
    save(fig, "payoff_win")

    # 2. the unit of the outcome decides who looks good
    u = read("units")
    u = u[(u["state"] == "초기") & (u["h"] == h)].set_index("fifth").reindex(range(1, 6))       # small groups are not reported
    m = read("mix")
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.9))
    x = np.arange(5)
    g = m[m["event"] == "+10% 날"]
    axes[0].bar(x, 100 * g["share"], color=BLUE, width=0.6)
    axes[0].set_title("하루 +10% 사건의 구성 (%)", loc="left")
    for ax, (up, dn, ku, kd, title) in zip(axes[1:], (("up30", "dn20", "+30% 도달", "-20% 도달", "%로 잰 도달 비율 (%)"), ("up1s", "dn1s", "+1σ 도달", "-1σ 도달", "종목 변동성(σ)으로 잰 도달 비율 (%)"))):
        for d, k, c, lab in ((-0.19, up, BLUE, ku), (0.19, dn, ORANGE, kd)):
            ax.bar(x + d, 100 * u[k], width=0.35, color=c, label=lab)
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 52)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
    for ax, v in ((axes[0], 100 * g["share"]), ):
        for i, y in enumerate(v):
            ax.annotate(f"{y:.0f}", (i, y), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    for ax in axes:
        ax.set_xticks(x, [f"{i}/5" for i in range(1, 6)])
        ax.set_xlabel("60일 변동성 5분위 (5/5 = 가장 큼)")
        ax.grid(axis="x", visible=False)
    save(fig, "units")

    # 3. no cut-off: ten groups by strength, in both units
    s = read("strength")
    s = s[s["h"] == h]
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.2), sharex="col", sharey="row")
    for j, (unit, title) in enumerate((("%", "오른 폭(%)으로 줄 세움"), ("σ", "종목 변동성 대비 크기(σ)로 줄 세움"))):
        g = s[s["unit"] == unit]
        ax = axes[0, j]
        ax.plot(g["tenth"], 100 * g["gain"], "-o", color=BLUE, markersize=5, label="평균 이익")
        ax.plot(g["tenth"], 100 * g["loss"], "-o", color=ORANGE, markersize=5, label="평균 손실")
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_title(title, loc="left")
        ax = axes[1, j]
        ax.errorbar(g["tenth"], 100 * g["mean"], yerr=100 * np.array([g["mean"] - g["mean_low"], g["mean_high"] - g["mean"]]), fmt="o", color=BLUE, linewidth=1.5, markersize=5)
        ax.axhline(0, color=INK, linewidth=0.8)
        ax.set_xticks(range(1, 11), [f"{100 * np.expm1(v):.0f}%" if unit == "%" else f"{v:.1f}σ" for v in g["middle"]])
        ax.set_xlabel("각 묶음의 가운데 값 (약 1,876건씩 10묶음)")
    axes[0, 0].legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(0, 0.62))
    axes[0, 0].set_ylabel("60거래일 수익률 (%)")
    axes[1, 0].set_ylabel("평균 (%, 95% 구간)")
    save(fig, "strength")

    # 4. what the best 5% carry
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.9), width_ratios=(1.25, 1))
    names = list(EVENTS)
    t = a[a["split"] == "전체"].set_index("event").reindex(names)
    ax = axes[0]
    for d, k, c, lab in ((-0.27, "mean", BLUE, "전체 평균"), (0, "without5", ORANGE, "상위 5%를 뺀 평균"), (0.27, "trim5", GREY, "상위 · 하위 5%를 모두 뺀 평균")):
        ax.bar(np.arange(3) + d, 100 * t[k], width=0.24, color=c, label=lab)
        for i, v in enumerate(100 * t[k]):
            ax.annotate(f"{v:+.1f}", (i + d, v), xytext=(0, 3 if v >= 0 else -11), textcoords="offset points", ha="center", fontsize=8)
    ax.axhline(0, color=INK, linewidth=0.8)
    ax.set_xticks(range(3), names)
    ax.set_ylim(-4.2, 6.2)
    ax.set_title("60거래일 평균 수익률 (%)", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    e = a[(a["split"] == "시기")]
    for i, (name, d) in enumerate(zip(names, (-0.27, 0, 0.27))):
        g = e[e["event"] == name].set_index("value").reindex([k for k, _, _ in ec.ERAS])
        ax.bar(np.arange(3) + d, 100 * g["top5_busiest_share"], width=0.24, color=(BLUE, ORANGE, GREY)[i], label=name)
        for k, (v, y) in enumerate(zip(100 * g["top5_busiest_share"], g["top5_busiest_year"])):
            if v == v:
                ax.annotate(f"{y:.0f}", (k + d, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=7.5)
    ax.set_xticks(range(3), [k for k, _, _ in ec.ERAS])
    ax.set_ylim(0, 72)
    ax.set_title("상위 5% 사건 중 한 해에 몰린 비율 (%)", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    ax.grid(axis="x", visible=False)
    save(fig, "tail")

    # 5. the prior rise of a pullback
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    g = a[(a["event"] == "조정") & (a["split"] == "오른 폭")]
    x = np.arange(len(g))
    ax.errorbar(x, g["payoff"], yerr=np.array([g["payoff"] - g["payoff_low"], g["payoff_high"] - g["payoff"]]), fmt="o", color=BLUE, linewidth=1.8, markersize=7, label="실제 손익비 (95% 구간)")
    ax.plot(x, g["noedge_payoff"], "o", color=GREY, markersize=6, label="기대수익 0인 가상 가격의 손익비")
    ax.plot(x, g["even"], "_", color=INK, markersize=22, markeredgewidth=1.8, label="이 비율을 넘어야 평균이 플러스")
    for i, (v, r) in enumerate(zip(g["payoff"], g["mean"])):
        ax.annotate(f"평균 {100 * r:+.1f}%", (i, v), xytext=(9, 0), textcoords="offset points", va="center", fontsize=8)
    ax.set_xticks(x, g["value"])
    ax.set_xlim(-0.4, len(g) - 0.3)
    ax.set_xlabel("첫 -10% 조정 전까지 오른 폭")
    ax.set_ylabel("60거래일 손익비")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    save(fig, "pullback_rise")

    # 6. the way to the best close
    b = read("adverse")
    b = b[(b["h"] == h) & (b["fifth"] == 0) & (b["best"] == "+30% 이상")]
    cols = [f"below{int(-100 * d)}" for d in DEPTHS]
    fig, ax = plt.subplots(figsize=(8.5, 3.7))
    for (state, color), d in zip((("초기", BLUE), ("조정", ORANGE), ("회복", GREY)), (-0.27, 0, 0.27)):
        g = b[b["state"] == state]
        if g.empty:
            continue
        v = 100 * g[cols].iloc[0].to_numpy(float)
        ax.bar(np.arange(len(cols)) + d, v, width=0.24, color=color, label=f"{state} (n={int(g['n_best'].iloc[0]):,})")
        for i, y in enumerate(v):
            ax.annotate(f"{y:.0f}", (i + d, y), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
    ax.set_xticks(range(len(cols)), [f"{100 * d:.0f}% 이하" for d in DEPTHS])
    ax.set_xlabel("최고 종가 전에 진입가 아래로 내려간 가장 낮은 종가")
    ax.set_title("60거래일 안에 +30% 이상 오른 사건 중 그만큼 먼저 내려갔던 비율 (%)", loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax.set_ylim(0, 44)
    ax.grid(axis="x", visible=False)
    save(fig, "adverse")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="저장된 사건 표로 손익비와 꼬리 기여도 읽기")
    ap.add_argument("--edge", type=Path, required=True)
    ap.add_argument("--path", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    run(a.edge, a.path, a.out)


if __name__ == "__main__":
    main()
