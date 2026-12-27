"""Charts of lab/capital_study.py (C-12), drawn from its public tables only (no prices, no names).

    python -m lab.capital_figures PUBLIC_DIR FOLDER [NULL_DIR]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import bigmove_study as bm

METHODS = ["F 250일", "F 120일", "L 5σ", "T 8σ", "S 20일"]
NAMES = {"F 250일": "250일 보유", "F 120일": "120일 보유", "L 5σ": "손실 제한 5σ", "T 8σ": "고점 추적 8σ", "S 20일": "20일째 정체 청산", "SPY 보유": "SPY 보유", "단기국채": "단기국채"}
COLORS = {"F 250일": bm.INK, "F 120일": "#8a8984", "L 5σ": bm.BLUE, "T 8σ": bm.ORANGE, "S 20일": "#1baf7a", "SPY 보유": "#b0aea6", "단기국채": "#c9c7bf"}
FOUR = (1999, 2000, 2009, 2020)
NOTE = "CRSP 실제 가격, 0번 묶음, 1994-01 – 2022-11, 자리 20개, 신호의 절반만 봄, 반복 200번, 비용 뒤"


class Page:
    def __init__(self, public: Path, folder: Path, note: str = NOTE):
        self.plt, self.public, self.folder, self.note = bm.use_fonts(), Path(public), Path(folder), note
        self.folder.mkdir(parents=True, exist_ok=True)
        family = self.plt.rcParams["font.family"]
        self.plt.rcParams["font.family"] = [*([family] if isinstance(family, str) else family), "DejaVu Sans"]      # for the minus sign

    def read(self, name: str) -> pd.DataFrame:
        return pd.read_csv(self.public / f"{name}.csv")

    def save(self, fig, name: str, title: str, more: str = "") -> None:
        fig.suptitle(f"{title}\n{self.note}{'. ' + more if more else ''}", fontsize=11, x=.01, ha="left", color=bm.INK)
        for ax in fig.axes:
            ax.tick_params(labelsize=8.5)
        fig.tight_layout(rect=(0, 0, 1, .985))
        fig.savefig(self.folder / f"{name}.png", dpi=150)
        self.plt.close(fig)


def apart(y: list, least: float) -> np.ndarray:
    """Label positions at least `least` apart, in the order of y."""
    o, out = np.argsort(y), np.array(y, float)
    for a, b in zip(o[:-1], o[1:]):
        out[b] = max(out[b], out[a] + least)
    return out - (out - np.array(y, float)).mean()


def growth(o: Page) -> None:
    b, a = o.read("bands"), o.read("accounts")
    fig, (ax, bx) = o.plt.subplots(1, 2, figsize=(12.5, 5.2), width_ratios=(1.7, 1))
    ends, keys = [], []
    for k in [*METHODS, "SPY 보유", "단기국채"]:
        d = b[b["account"] == (f"재사용 | {k}" if k in METHODS else k)]
        if not len(d):
            continue
        t = d["year"] + d["month"] / 12
        ax.plot(np.r_[1994, t], np.r_[1, d["p50"]], color=COLORS[k], linewidth=2 if k in METHODS else 1.3, linestyle="-" if k in METHODS else (0, (4, 2)))
        ends.append(np.log(d["p50"].iloc[-1])), keys.append(k)
    lo, hi = np.log(ax.get_ylim()[0]) if ax.get_ylim()[0] > 0 else -1, max(ends)
    for k, y in zip(keys, apart(ends, .055 * (hi - min(lo, -.5)))):
        ax.annotate(NAMES[k], (2023.1, np.exp(y)), fontsize=8.5, color=bm.INK, va="center", annotation_clip=False)
        ax.plot([2022.95], [np.exp(ends[keys.index(k)])], "o", color=COLORS[k], markersize=5, clip_on=False)
    ax.set_yscale("log")
    ticks = [v for v in (.25, .5, 1, 2, 4, 8, 16, 32, 64, 128) if np.log(v) <= hi + .3 and v >= b["p50"].min() * .8]
    ax.set_yticks(ticks, [f"{v:g}배" for v in ticks])
    ax.minorticks_off()
    ax.set_xlim(1994, 2028)
    ax.set_xticks(range(1995, 2023, 5))
    ax.set_title("처음 자산의 몇 배가 되었나 (반복 200번의 중앙값, 로그 눈금)", loc="left")
    d = a[(a["setting"] == "기본") & (a["kind"] == "재사용")].set_index("method").loc[METHODS]
    y = np.arange(len(METHODS))[::-1]
    for i, k in zip(y, METHODS):
        r = d.loc[k]
        bx.plot([100 * r["cagr_p5"], 100 * r["cagr_p95"]], [i, i], color=COLORS[k], linewidth=2)
        bx.plot(100 * r["cagr"], i, "o", color=COLORS[k], markersize=9, markeredgecolor="white")
        bx.annotate(f"{100 * r['cagr']:.1f}%", (100 * r["cagr"], i), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5, color=bm.INK)
    for k in ("SPY 보유", "단기국채"):
        r = a[a["method"] == k]
        if len(r):
            v = 100 * r["cagr"].iloc[0]
            bx.axvline(v, color=bm.INK, linewidth=.9, linestyle=(0, (4, 2)))
            bx.annotate(f"{NAMES[k]} {v:.1f}%", (v, -.75), fontsize=8, color=bm.INK, ha="center")
    bx.set_yticks(y, [NAMES[k] for k in METHODS])
    bx.set_ylim(-1, len(METHODS) - .4)
    bx.set_title("CAGR: 중앙값과 반복의 5–95%", loc="left")
    bx.set_xlabel("%", fontsize=9)
    o.save(fig, "1_growth", "재사용 계좌는 얼마나 불어났나")


def split(o: Page) -> None:
    c = o.read("compare")
    c = c[c["setting"] == "기본"].set_index("what")
    fig, axes = o.plt.subplots(1, 4, figsize=(12.5, 3.9), sharex=True, sharey=True)
    rows = [("{}", "합: 재사용 − 250일 보유"), ("② {}", "② 다시 쓴 효과"), ("① {}", "① 일찍 판 효과")]
    for ax, k in zip(axes, METHODS[1:]):
        for y, (f, _) in enumerate(rows):
            r = c.loc[f.format(k)]
            joint = np.isfinite(r["joint_low"])
            lo, hi = (r["joint_low"], r["joint_high"]) if joint else (r["low"], r["high"])
            ax.plot([100 * lo, 100 * hi], [y, y], color=COLORS[k], linewidth=2.4 if y == 0 else 1.6)
            ax.plot(100 * r["diff"], y, "o", color=COLORS[k] if y == 0 else "white", markeredgecolor=COLORS[k], markersize=9 if y == 0 else 7, markeredgewidth=1.5)
            ax.annotate(f"{100 * r['diff']:+.1f}", (100 * r["diff"], y), xytext=(0, 9), textcoords="offset points", ha="center", fontsize=8.5, color=bm.INK)
        ax.axvline(0, color=bm.INK, linewidth=.8)
        ax.set_title(NAMES[k], loc="left")
        ax.set_xlabel("연 로그 성장률의 차이 (%p)", fontsize=8.5)
    axes[0].set_yticks(range(3), [x for _, x in rows])
    axes[0].set_ylim(-.5, 2.6)
    o.save(fig, "2_split", "250일 보유와의 차이를 둘로 나누면", "선 = 24개월 덩어리로 다시 뽑은 95% 구간 (손실 제한 · 고점 추적 · 정체 청산의 합은 셋을 함께 보는 구간)")


def windows(o: Page) -> None:
    w, a = o.read("windows").set_index("q"), o.read("accounts")
    fig, ax = o.plt.subplots(figsize=(10.5, 4.6))
    keys = [k for k in [*METHODS, "SPY 보유"] if (f"재사용 | {k}" if k in METHODS else k) in w]
    y = np.arange(len(keys))[::-1]
    q = lambda v, p: float(v.iloc[np.abs(v.index - p).argmin()])
    for i, k in zip(y, keys):
        v = w[f"재사용 | {k}" if k in METHODS else k]
        ax.plot([q(v, .1), q(v, .9)], [i, i], color=COLORS[k], linewidth=2)
        ax.plot([q(v, .25), q(v, .75)], [i, i], color=COLORS[k], linewidth=8, solid_capstyle="butt", alpha=.45)
        ax.plot(q(v, .5), i, "o", color=COLORS[k], markersize=9, markeredgecolor="white")
        r = a[(a["method"] == k) & a["setting"].isin(["기본", "참고선"]) & (a["kind"].fillna("").isin(["재사용", ""]))].iloc[0]
        above, below = (v >= 2).mean(), (v <= .5).mean()
        ax.annotate(f"2배 이상 {100 * above:.0f}%, 절반 이하 {100 * below:.0f}%", (1.01, i), xycoords=("axes fraction", "data"), fontsize=8.5, color=bm.INK, va="center")
    ax.set_xscale("log")
    ax.set_xticks([.4, .5, .7, 1, 1.5, 2, 3, 4], ["0.4배", "0.5배", "0.7배", "1배", "1.5배", "2배", "3배", "4배"])
    ax.minorticks_off()
    ax.axvline(1, color=bm.INK, linewidth=.8)
    ax.set_yticks(y, [NAMES[k] for k in keys])
    ax.set_xlabel("36개월 뒤 자산 ÷ 시작 자산 (로그 눈금)", fontsize=9)
    o.save(fig, "3_windows", "3년을 들고 있었다면: 매달 시작한 36개월 구간의 결과", "점 = 중앙값, 굵은 선 = 25–75%, 가는 선 = 10–90%")


def risk(o: Page) -> None:
    r = o.read("reps")
    r = r[r["kind"] == "재사용"]
    fig, axes = o.plt.subplots(1, 5, figsize=(13, 3.6), sharex=True, sharey=True)
    for ax, k in zip(axes, METHODS):
        d = r[r["method"] == k]
        ax.plot(100 * r["mdd"], 100 * np.expm1(r["growth"]), "o", color="#dddcd6", markersize=2.5)
        ax.plot(100 * d["mdd"], 100 * np.expm1(d["growth"]), "o", color=COLORS[k], markersize=4, alpha=.6, markeredgewidth=0)
        x, y = 100 * d["mdd"].median(), 100 * np.expm1(d["growth"].median())
        ax.plot(x, y, "o", color=COLORS[k], markersize=11, markeredgecolor="white", markeredgewidth=2)
        ax.annotate(f"중앙값\nCAGR {y:.1f}%\nMDD {x:.0f}%", (.04, .97), xycoords="axes fraction", va="top", fontsize=8.5, color=bm.INK)
        ax.set_title(NAMES[k], loc="left")
        ax.set_xlabel("MDD (%)", fontsize=8.5)
    axes[0].set_ylabel("CAGR (%)", fontsize=9)
    o.save(fig, "4_risk", "성장과 낙폭: 점 하나가 반복 한 번", "회색 = 다섯 방법 전부")


def trades(o: Page) -> None:
    h, t = o.read("trade_hist"), o.read("trades").set_index("method")
    fig, axes = o.plt.subplots(1, 5, figsize=(13.5, 3.7), sharey=True)
    for ax, k in zip(axes, METHODS):
        d, r = h[h["method"] == k], t.loc[k]
        ax.bar(100 * d["low"] + 5, 100 * d["share"], width=8.6, color=COLORS[k])
        ax.axvline(0, color=bm.INK, linewidth=.8)
        ax.annotate(f"평균 {100 * r['mean']:+.1f}%\n중앙값 {100 * r['median']:+.1f}%\n승률 {100 * r['win']:.0f}%\n+50% 이상 {100 * r['ge_50']:.0f}%\n−20% 이하 {100 * r['le_20']:.0f}%", (.98, .97), xycoords="axes fraction", va="top", ha="right", fontsize=8.5, color=bm.INK)
        ax.set_title(NAMES[k], loc="left")
        ax.set_xticks([-100, -50, 0, 50, 100, 150, 205], ["−100", "−50", "0", "50", "100", "150", "200+"], fontsize=7.5)
        ax.set_xlabel("거래 한 건의 손익 (%)", fontsize=8.5)
    axes[0].set_ylabel("거래의 비율 (%)", fontsize=9)
    o.save(fig, "5_trades", "계좌가 산 거래 한 건 한 건의 손익 분포", "마지막 날까지 끝난 거래")


def variants(o: Page) -> None:
    c = o.read("compare")
    names = [n for n in c["setting"].drop_duplicates()]
    y = np.arange(len(names))[::-1]
    fig, axes = o.plt.subplots(1, 4, figsize=(13, .36 * len(names) + 2), sharex=True, sharey=True)
    for ax, k in zip(axes, METHODS[1:]):
        d = c[c["what"] == k].set_index("setting")
        for i, n in zip(y, names):
            r = d.loc[n]
            ax.plot([100 * r["low"], 100 * r["high"]], [i, i], color=COLORS[k], linewidth=2.4 if n == "기본" else 1.4)
            ax.plot(100 * r["diff"], i, "o", color=COLORS[k] if n == "기본" else "white", markeredgecolor=COLORS[k], markersize=8 if n == "기본" else 6, markeredgewidth=1.4)
        ax.axvline(0, color=bm.INK, linewidth=.8)
        ax.set_title(NAMES[k], loc="left")
        ax.set_xlabel("250일 보유와의 차이 (연 로그, %p)", fontsize=8.5)
    axes[0].set_yticks(y, names)
    o.save(fig, "6_settings", "설정을 하나씩 바꾸면: 같은 설정의 250일 보유와의 차이", "선 = 하나씩 본 95% 구간. 가장 좋은 설정을 고르는 용도가 아님")


def years(o: Page) -> None:
    d = o.read("years").set_index("year")
    fig, axes = o.plt.subplots(4, 1, figsize=(11, 7.6), sharex=True, sharey=True)
    for ax, k in zip(axes, METHODS[1:]):
        v = 100 * (d[f"재사용 | {k}"] - d[f"재사용 | {METHODS[0]}"])
        ax.bar(v.index, v, width=.8, color=[COLORS[k] if y not in FOUR else bm.INK for y in v.index])
        ax.axhline(0, color=bm.INK, linewidth=.8)
        ax.set_title(f"{NAMES[k]} − 250일 보유", loc="left")
        ax.set_ylabel("%p", fontsize=8.5)
    axes[-1].set_xticks(range(1994, 2023, 2))
    o.save(fig, "7_years", "해마다의 차이 (그해의 로그수익률, 반복 200번의 평균)", "검은 막대 = 1999 · 2000 · 2009 · 2020년")


def tops(o: Page) -> None:
    a = o.read("accounts")
    a = a[(a["setting"] == "기본") & (a["kind"] == "재사용")].set_index("method")
    fig, ax = o.plt.subplots(figsize=(8.5, 4.6))
    ends = []
    for k in METHODS:
        v = 100 * a.loc[k, ["cagr", "cagr_without_top1", "cagr_without_top5", "cagr_without_top10"]].to_numpy(float)
        ax.plot(range(4), v, "-o", color=COLORS[k], linewidth=2, markersize=7, markeredgecolor="white")
        ends.append(v[-1])
    for k, y in zip(METHODS, apart(ends, .05 * np.ptp(ax.get_ylim()))):
        ax.annotate(NAMES[k], (3.08, y), fontsize=8.5, color=bm.INK, va="center", annotation_clip=False)
    ax.axhline(0, color=bm.INK, linewidth=.8)
    ax.set_xlim(-.15, 3.9)
    ax.set_xticks(range(4), ["그대로", "가장 큰 1건", "가장 큰 5건", "가장 큰 10건"])
    ax.set_ylabel("CAGR 중앙값 (%)", fontsize=9)
    o.save(fig, "8_top_trades", "가장 크게 번 거래의 돈을 단기국채에 두었다면", "직접 기여를 뺀 진단, 계좌를 다시 돌린 것이 아님")


def chance(o: Page, null: Path) -> None:
    """The three main differences beside those of 20 worlds without information (costs as a flat 0.55% one way)."""
    c = o.read("compare")
    c = c[c["setting"] == "기본"].set_index("what")
    n = pd.concat([pd.read_csv(f) for f in sorted(Path(null).glob("compare_*.csv"))])
    n = n[n["cost"] != "비용 0"]
    fig, axes = o.plt.subplots(1, 3, figsize=(12, 3.6), sharey=True, sharex=True)
    parts = [("{}", "합"), ("② {}", "② 다시 쓴 효과"), ("① {}", "① 일찍 판 효과")]
    for ax, k in zip(axes, METHODS[2:]):
        for y, (f, _) in enumerate(parts):
            v = 100 * n.loc[n["what"] == f.format(k), "diff"].to_numpy()
            ax.plot(v, np.full(len(v), y) + np.linspace(-.16, .16, len(v)), "o", color="#b0aea6", markersize=4)
            ax.plot(100 * c.loc[f.format(k), "diff"], y, "D", color=COLORS[k], markersize=9, markeredgecolor="white")
        ax.axvline(0, color=bm.INK, linewidth=.8)
        ax.set_title(NAMES[k], loc="left")
        ax.set_xlabel("연 로그 성장률의 차이 (%p)", fontsize=8.5)
    axes[0].set_yticks(range(3), [x for _, x in parts])
    o.save(fig, "9_chance", "정보가 없는 가상 가격 20벌에서도 이만큼은 벌어진다", "마름모 = 실제 가격, 회색 점 = 가상 가격 한 벌 (기대수익 0, 단기국채 0%, 비용 편도 0.55%)")


def write_figures(public: Path, folder: Path, null: Path | None = None, note: str = NOTE) -> None:
    o = Page(public, folder, note)
    for f in (growth, split, windows, risk, trades, variants, years, tops):
        f(o)
    if null is not None:
        chance(o, null)


if __name__ == "__main__":
    write_figures(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]) if len(sys.argv) > 3 else None)
