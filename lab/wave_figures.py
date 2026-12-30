"""Charts of lab/wave_study.py (C-16 step 1: W-1, W-2, W-3), drawn from its public tables only (no prices, no names).

    python -m lab.wave_figures PUBLIC_DIR FOLDER
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from . import bigmove_study as bm
from .capital_figures import Page
from .opportunity_figures import GREY, RED, _label
from .wave_study import DOWN_NAMES, REASONS, UP_NAMES

NOTE = "CRSP 실제 종가, 0번 묶음(1/10 표본), 1994–2023년. 크기와 남은 폭은 지나고 나서 잰 값이며 실현 수익이 아님"
PALE, DARK = "#9cc4f3", "#123f73"
SIDES = ((True, bm.BLUE, "상승"), (False, bm.ORANGE, "하락"))
WHY = {"합병": bm.BLUE, "부실 · 요건 미달": RED, "기타": "#c9b458", "미확인": "#c9c7bf"}


def often(o: Page) -> None:
    a, b = (o.read(k).query("look == '전체'").set_index(["ruler", "up", "band"])["per_year"] for k in ("sizes", "ref2_sizes"))
    fig, axes = o.plt.subplots(1, 2, figsize=(13, 4.7), sharey=True)
    x = np.arange(5)
    for ax, (up, _, word), names in zip(axes, SIDES, (UP_NAMES, DOWN_NAMES)):
        for side, ruler, c in ((-.27, "5%", PALE), (0, "10%", bm.BLUE), (.27, "20%", DARK)):
            keys = [(ruler, up, n) for n in names[1:]]
            v, w = a.reindex(keys).fillna(0).to_numpy(), b.reindex(keys).fillna(0).to_numpy()
            ax.bar(x + side, v, width=.25, color=c, label=f"{ruler} 눈금")
            ax.plot(np.where(w > .005, x + side, np.nan), w, "D", color=bm.INK, markersize=4, linestyle="none", label="순서를 섞은 참고 가격" if side > 0 else None)
            for i, k in zip(x, v):
                if k > .005:
                    _label(ax, i + side, max(k, w[i]), f"{k:.1f}", dy=5, fontsize=8)
        ax.set_xticks(x, names[1:])
        ax.set_title(f"{word} 파동의 크기", loc="left")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("적격일 250일마다 한 종목에서 확인된 수")
    axes[1].legend(frameon=False, fontsize=9)
    o.save(fig, "1_often", "작은 상승과 하락은 큰 것보다 훨씬 잦았고, 두 방향의 수는 거의 같았다", "눈금이 다른 막대는 같은 움직임을 다른 자로 잰 것이므로 더하지 않음")


def speed(o: Page) -> None:
    a, b = (o.read(k).query("look == '전체' and ruler == '10%'").set_index(["up", "band"]) for k in ("sizes", "ref2_sizes"))
    fig, axes = o.plt.subplots(1, 3, figsize=(13.5, 4.5))
    x = np.arange(4)
    ticks = [f"{u}\n{d}" for u, d in zip(UP_NAMES[2:], DOWN_NAMES[2:])]
    for ax, key, k, title in ((axes[0], "days", 1, "시작에서 끝까지 (거래일, 중앙값)"), (axes[1], "speed", 100, "하루 평균 속도 (로그 %, 중앙값)"), (axes[2], "big", 100, "가장 큰 하루가 차지한 몫 (%, 중앙값)")):
        for up, c, word in SIDES:
            names = (UP_NAMES if up else DOWN_NAMES)[2:]
            v, w = (k * t.loc[[(up, n) for n in names], key].to_numpy() for t in (a, b))
            ax.plot(x, v, "-o", color=c, linewidth=2, markersize=6, label=word)
            ax.plot(x, w, color=c, linewidth=1, linestyle=(0, (4, 3)), label=f"{word}, 참고 가격")
            other = (a if k == 1 else k * a).loc[[(not up, n) for n in (DOWN_NAMES if up else UP_NAMES)[2:]], key].to_numpy()
            for i in (0, 3):
                _label(ax, i, v[i], f"{v[i]:.0f}" if k == 1 or key == "big" else f"{v[i]:.1f}", dy=8 if v[i] >= other[i] else -16)
        ax.set_xticks(x, ticks), ax.set_xlim(-.4, 3.4), ax.set_ylim(0, ax.get_ylim()[1] * 1.12)
        ax.set_title(title, loc="left")
    axes[0].legend(frameon=False, fontsize=9)
    o.save(fig, "2_speed", "작은 폭에서는 상승과 하락이 비슷했고, 큰 하락은 큰 상승보다 짧고 빨랐다 (10% 눈금)")


def left(o: Page) -> None:
    a, b = (o.read(k).query("look == '전체'").set_index(["ruler", "up"]) for k in ("left", "ref2_left"))
    fig, axes = o.plt.subplots(1, 2, figsize=(13, 4.7), width_ratios=(1, 1.25))
    rulers, ax = ("5%", "10%", "20%"), axes[0]
    for i, ruler in enumerate(rulers):
        for up, c, word in SIDES:
            y, s, r, q = -i + (.17 if up else -.17), 1 if up else -1, a.loc[(ruler, up)], b.loc[(ruler, up)]
            lo, mid, hi = (100 * r[f"open_p{p}"] for p in ((25, 50, 75) if up else (75, 50, 25)))
            ax.plot([lo, hi], [y, y], color=c, linewidth=7, alpha=.35, solid_capstyle="butt")
            ax.plot(mid, y, "o", color=c, markersize=8, label=f"{word}: 다음 날 시가에서" if not i else None)
            ax.plot(100 * r["close_p50"], y, "|", color=bm.INK, markersize=13, markeredgewidth=2, label="확인일 종가에서" if not i and up else None)
            ax.plot(100 * q["open_p50"], y, "D", color=bm.INK, markersize=4, linestyle="none", label="참고 가격" if not i and up else None)
            _label(ax, mid, y, f"{mid:+.1f}".replace("-", "−"), dy=8)
    ax.axvline(0, color=bm.INK, linewidth=.8)
    ax.set_yticks([0, -1, -2], [f"{r} 눈금" for r in rulers]), ax.set_ylim(-2.5, 1.35)
    ax.set_xlabel("끝까지 더 간 폭 (%), 점은 중앙값, 띠는 가운데 절반")
    ax.set_title("확인한 뒤 남아 있던 폭 (끝을 알고 잰 상한)", loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left", ncols=2)
    ax, x = axes[1], np.arange(4)
    for side, ruler, c in ((-.27, "5%", PALE), (0, "10%", bm.BLUE), (.27, "20%", DARK)):
        v = [100 * a.loc[(ruler, True), f"open{k:g}"] for k in (.05, .1, .2, .3)]
        w = [100 * b.loc[(ruler, True), f"open{k:g}"] for k in (.05, .1, .2, .3)]
        ax.bar(x + side, v, width=.25, color=c, label=f"{ruler} 눈금")
        ax.plot(x + side, w, "D", color=bm.INK, markersize=4, linestyle="none", label="참고 가격" if side > 0 else None)
        for i, k in zip(x, v):
            _label(ax, i + side, max(k, w[i]), f"{k:.0f}", dy=5)
    ax.set_xticks(x, ["+5% 이상", "+10% 이상", "+20% 이상", "+30% 이상"])
    ax.set_ylabel("확인된 상승 파동의 %")
    ax.set_title("상승이 확인된 다음 날 시가부터 그만큼 더 오른 몫", loc="left")
    ax.legend(frameon=False, fontsize=9)
    axes[0].grid(axis="y", visible=False), axes[1].grid(axis="x", visible=False)
    o.save(fig, "3_left", "반전을 확인한 뒤에 남은 폭은 순서를 섞은 참고 가격과 거의 같았다")


def streak(o: Page) -> None:
    a, b = o.read("next"), o.read("ref2_next")
    fig, axes = o.plt.subplots(1, 2, figsize=(13, 4.7), sharey=True)
    marks = ["0", "1", "2", "3–4", "5 이상"]
    for ax, ruler, goals in ((axes[0], "5%", (.1, .2, .3)), (axes[1], "10%", (.2, .3, .5))):
        for goal, c in zip(goals, (PALE, bm.BLUE, DARK)):
            v, w = (100 * t[(t["ruler"] == ruler) & (t["goal"] == goal)].set_index("before")["same_mix"].reindex(marks) for t in (a, b))
            ax.plot(range(5), v, "-o", color=c, linewidth=2, markersize=6, label=f"+{100 * goal:g}% 이상")
            ax.plot(range(5), w, color=c, linewidth=1, linestyle=(0, (4, 3)), label="참고 가격" if goal == goals[0] else None)
            for i in (0, 4):
                if np.isfinite(v.iloc[i]):
                    _label(ax, i, v.iloc[i], f"{v.iloc[i]:.0f}", dy=7)
        ax.set_xticks(range(5), marks), ax.set_xlim(-.3, 4.3)
        ax.set_xlabel("그 앞에 이어진, 그보다 작은 상승의 수")
        ax.set_title(f"{ruler} 눈금", loc="left")
        ax.legend(frameon=False, fontsize=9, title="다음 상승의 크기", title_fontsize=9, loc="upper right")
    axes[0].set_ylabel("다음에 확인된 상승이 그 크기가 된 %")
    axes[0].set_ylim(0, 112), axes[0].set_yticks(range(0, 101, 20))
    o.save(fig, "4_streak", "작은 상승이 되풀이된 뒤라고 해서 다음 상승이 더 커지지는 않았다", "종목의 변동성 구성을 같게 맞춘 값. 작은 상승으로 끝난 경우도 모두 분모에 들어 있음")


def inside(o: Page) -> None:
    n, c = o.read("nested").set_index(["ruler", "up", "band"]), o.read("coverage")
    fig, axes = o.plt.subplots(1, 2, figsize=(13, 4.7), width_ratios=(1.2, 1))
    ax, rows = axes[0], [(r, True, b) for r in ("5%", "10%") for b in UP_NAMES[1:4]]
    rows = [k for k in rows if k in n.index]
    for i, k in enumerate(rows):
        r, at = n.loc[k], 0
        for v, color, word, ink in ((r["in_rise"], bm.BLUE, "20% 눈금의 상승 안", "white"), (r["in_fall"], bm.ORANGE, "20% 눈금의 하락 안", bm.INK), (r["across"] + r["none"], "#d9d7cf", "걸치거나 밖", bm.INK)):
            ax.barh(-i, 100 * v, left=at, height=.62, color=color, edgecolor="white", linewidth=1.5, label=word if not i else None)
            if v > .045:
                ax.text(at + 50 * v, -i, f"{100 * v:.0f}", ha="center", va="center", fontsize=9, color=ink)
            at += 100 * v
    ax.set_yticks([-i for i in range(len(rows))], [f"{r} 눈금 {b}" for r, _, b in rows])
    ax.set_xlim(0, 100), ax.set_ylim(-len(rows) + .4, 1.2)
    ax.set_xlabel("작은 상승 파동의 %")
    ax.set_title("작은 상승은 큰 흐름의 어디에 있었나", loc="left")
    ax.legend(frameon=False, fontsize=9, ncols=3, loc="upper left")
    ax, x = axes[1], np.arange(4)
    for side, ruler, color in ((-.27, "5%", PALE), (0, "10%", bm.BLUE), (.27, "20%", DARK)):
        v = 100 * c[(c["ruler"] == ruler) & c["up"]].set_index("level")["outside"].to_numpy()
        ax.bar(x + side, v, width=.25, color=color, label=f"{ruler} 눈금")
        for i, k in zip(x, v):
            _label(ax, i + side, k, f"{k:.0f}")
    ax.set_xticks(x, ["+5%", "+10%", "+20%", "+30%"])
    ax.set_xlabel("산 뒤 20거래일 안에 닿은 수준")
    ax.set_ylabel("그날 상승 파동 안에 있지 않았던 매수일의 %")
    ax.set_title("파동 목록만 보면 빠지는 매수일", loc="left")
    ax.set_ylim(0, 40), ax.legend(frameon=False, fontsize=9, ncols=3, loc="upper left")
    axes[0].grid(axis="y", visible=False), ax.grid(axis="x", visible=False)
    o.save(fig, "5_inside", "작은 상승의 상당수는 큰 하락 도중의 반등이었고, 어느 눈금도 모든 기회를 담지 못했다")


def why(o: Page) -> None:
    n, d, k = o.read("ended_names").set_index("reason"), o.read("ended_days").set_index("reason"), o.read("ended_kinds").set_index("kind")
    fig, axes = o.plt.subplots(1, 2, figsize=(13, 4.7), width_ratios=(1.15, 1))
    ax = axes[0]
    kinds = [a for a in k.index if a not in ("가격이 끝남",)]
    rows = [(f"가격이 끝난 종목 ({int(n.loc['전체', 'names']):,}개)", [n.loc[r, "share"] for r in REASONS]), (f"가격이 끝난 매수일 ({int(d.loc['전체', 'n']):,}일)", [d.loc[r, "share"] for r in REASONS])]
    for i, (word, v) in enumerate(rows):
        at = 0
        for r, s in zip(REASONS, v):
            ax.barh(-i, 100 * s, left=at, height=.5, color=WHY[r], edgecolor="white", linewidth=1.5, label=r if not i else None)
            if s > .04:
                ax.text(at + 50 * s, -i, f"{100 * s:.0f}", ha="center", va="center", fontsize=9.5, color="white" if r in ("합병", "부실 · 요건 미달") else bm.INK)
            at += 100 * s
    ax.set_yticks([0, -1], [w for w, _ in rows]), ax.set_xlim(0, 100), ax.set_ylim(-1.6, .9)
    ax.set_xlabel("%")
    ax.legend(frameon=False, fontsize=9, ncols=4, loc="upper left")
    ax.set_title("끝난 사유 (CRSP 상장폐지 코드)", loc="left")
    ax = axes[1]
    for i, a in enumerate(kinds):
        at = 0
        for r in REASONS:
            ax.barh(-i, 100 * k.loc[a, r], left=at, height=.6, color=WHY[r], edgecolor="white", linewidth=1)
            at += 100 * k.loc[a, r]
        ax.annotate(f"{at:.1f}", (at, -i), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9, color=bm.INK)
    ax.set_yticks([-i for i in range(len(kinds))], kinds), ax.set_xlim(0, 38)
    ax.set_xlabel("그 유형의 매수일 가운데 250거래일 안에 가격이 끝난 %")
    ax.set_title("유형마다 섞여 있는 끝난 가격", loc="left")
    for ax in axes:
        ax.grid(axis="y", visible=False)
    o.save(fig, "6_why", "가격이 끝난 까닭은 대부분 합병이었고, 장기 정체로 보인 매수일의 31%도 합병으로 끝난 가격이었다")


def write_figures(public: Path, folder: Path, note: str = NOTE) -> None:
    o = Page(public, folder, note)
    often(o), speed(o), left(o), streak(o), inside(o), why(o)


if __name__ == "__main__":
    write_figures(Path(sys.argv[1]), Path(sys.argv[2]))
