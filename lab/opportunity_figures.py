"""Charts of lab/opportunity_study.py (C-16 step 1), drawn from its public tables only (no prices, no names).

    python -m lab.opportunity_figures PUBLIC_DIR FOLDER
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from . import bigmove_study as bm
from .capital_figures import Page

NOTE = "CRSP 실제 가격, 0번 묶음(1/10 표본), 1994–2023년. 지나고 나서 잰 값이며 실현 수익이 아님"
GREY, RED = "#a9a79f", "#c0392b"
UP = {.3: "#9cc4f3", .5: bm.BLUE, 1.0: "#123f73"}
DOWN = {.2: "#e8b4ac", .3: RED, .5: "#6e1d14"}
SHAPES = ("빠른 급등 뒤 하락", "하락 뒤 상승", "정체 뒤 상승", "반복 기회")
FROM = (.3, .5, 1.0)


def _label(ax, x, y, text, dy=3, **k):
    ax.annotate(text, (x, y), xytext=(0, dy), textcoords="offset points", **({"ha": "center", "fontsize": 8.5, "color": bm.INK} | k))


def reach(o: Page) -> None:
    t = o.read("curves").query("look == '전체'")
    fig, axes = o.plt.subplots(1, 2, figsize=(12, 4.9), sharey=True)
    for ax, side, colors, title in ((axes[0], "up", UP, "오르는 쪽에 도달한 매수일"), (axes[1], "dn", DOWN, "내리는 쪽에 도달한 매수일")):
        for x, c in colors.items():
            y, z = 100 * t[f"close_{side}{x:g}"], 100 * t[f"day_{side}{x:g}"]
            ax.plot(t["session"], y, color=c, linewidth=2, label="종가" if x == .3 else None)
            ax.plot(t["session"], z, color=c, linewidth=1, linestyle=(0, (3, 2)), label="장중" if x == .3 else None)
            ax.annotate(f"{'+' if side == 'up' else '−'}{100 * x:g}%  {y.iloc[-1]:.1f}\n(장중 {z.iloc[-1]:.1f})", (250, y.iloc[-1]), xytext=(5, 0), textcoords="offset points", va="center", fontsize=8.5, color=bm.INK)
        ax.set_title(title, loc="left")
        ax.set_xlabel("산 뒤 거래일")
        ax.set_xlim(0, 292)
        ax.set_xticks([1, 20, 60, 120, 180, 250])
        ax.legend(frameon=False, loc="upper left", fontsize=8.5)
    axes[0].set_ylabel("그날까지 한 번이라도 도달한 비율 (%)")
    o.save(fig, "1_reach", "어느 날 사더라도, 며칠 안에 그 수준을 한 번이라도 봤나", f"매수일 {int(t['n'].iloc[0]):,}일. 매수일은 서로 겹치므로 독립된 표본이 아님")


def ends(o: Page) -> None:
    t = o.read("shapes").query("look == '전체' and shape == '도달'").set_index("level")
    p = o.read("paths").query("look == '전체'").set_index("level")
    fig, axes = o.plt.subplots(1, 2, figsize=(12, 4.4), width_ratios=(1.35, 1))
    ax = axes[0]
    for i, x in enumerate(FROM):
        r, left = t.loc[x], 0
        both = r["both_under"]
        for v, c, word, ink in ((1 - r["end60_under"], bm.BLUE, "60일째에 그 수준 이상", "white"), (r["end60_under"] - both, "#9cc4f3", "60일째에는 아래, 250일째에 이상", bm.INK), (both, bm.ORANGE, "두 날 모두 아래", bm.INK)):
            ax.barh(-i, 100 * v, left=left, height=.56, color=c, edgecolor="white", linewidth=1.5, label=word if not i else None)
            if v > .035:
                ax.text(left + 50 * v, -i, f"{100 * v:.0f}", ha="center", va="center", fontsize=9.5, color=ink)
            left += 100 * v
    ax.set_yticks([-i for i in range(len(FROM))], [f"+{100 * x:g}% 도달\n{int(t.loc[x, 'n']):,}일" for x in FROM])
    ax.set_xlabel("250거래일 안에 도달한 매수일의 %")
    ax.set_xlim(0, 100)
    ax.grid(axis="y", visible=False)
    ax.legend(frameon=False, fontsize=8.5, ncols=3, loc="lower left", bbox_to_anchor=(-.02, 1.0), columnspacing=1, handlelength=1)
    ax.set_title("정해진 날의 수익률만 보면 놓치는 몫", loc="left", pad=26)
    ax = axes[1]
    for i, x in enumerate(FROM):
        r = p.loc[x]
        ax.plot([r["above_p10"], r["above_p90"]], [-i, -i], color=UP[.3], linewidth=3, solid_capstyle="round")
        ax.plot([r["above_p25"], r["above_p75"]], [-i, -i], color=bm.BLUE, linewidth=9, solid_capstyle="butt")
        ax.plot(r["above_p50"], -i, "o", color="white", markeredgecolor=bm.INK, markersize=8)
        _label(ax, r["above_p50"], -i, f"{r['above_p50']:.0f}일", dy=10)
    ax.set_yticks([-i for i in range(len(FROM))], [f"+{100 * x:g}% 위" for x in FROM])
    ax.set_ylim(-len(FROM) + .45, .6)
    ax.set_xlabel("그 수준 위에서 끝난 거래일 수 (산 뒤 250일 안, 이어지지 않아도 셈)")
    ax.grid(axis="y", visible=False)
    ax.set_title("도달한 뒤 얼마나 머물렀나 (10 · 25 · 50 · 75 · 90%)", loc="left", pad=26)
    o.save(fig, "2_ends", "도달했지만 정해진 날에는 사라진 기회, 그리고 머문 시간")


def before(o: Page) -> None:
    p, q = (o.read(n).query("look == '전체'").set_index("level") for n in ("paths", "ref2_paths"))
    s, u = (o.read(n).query("look == '전체'").set_index(["level", "shape"]) for n in ("shapes", "ref2_shapes"))
    fig, axes = o.plt.subplots(1, 2, figsize=(12, 4.6))
    ax, cuts = axes[0], (5, 10, 15, 20, 30)
    x = np.arange(len(cuts))
    for t, c, side, word in ((p, bm.BLUE, -.2, "실제"), (q, GREY, .2, "순서만 섞은 참고 가격")):
        v = [100 * t.loc[.5, f"before_under{k}"] for k in cuts]
        ax.bar(x + side, v, width=.38, color=c, label=word)
        for a, b in zip(x, v):
            _label(ax, a + side, b, f"{b:.0f}")
    ax.set_xticks(x, [f"−{k}% 이하" for k in cuts])
    ax.set_ylabel("+50%에 도달한 매수일의 %")
    ax.set_title("+50%에 닿기 전, 매수가보다 이만큼 낮은 종가가 있었나", loc="left")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="x", visible=False)
    ax, x = axes[1], np.arange(len(SHAPES))
    for t, c, side, word in ((s, bm.BLUE, -.2, "실제"), (u, GREY, .2, "순서만 섞은 참고 가격")):
        v = [100 * t.loc[(.5, k), "of_reached"] for k in SHAPES]
        ax.bar(x + side, v, width=.38, color=c, label=word)
        for a, b in zip(x, v):
            _label(ax, a + side, b, f"{b:.1f}")
    ax.set_xticks(x, [k.replace(" 뒤 ", " 뒤\n") for k in SHAPES])
    ax.set_ylabel("+50%에 도달한 매수일의 %")
    ax.set_title("도달한 길의 네 모양 (겹칠 수 있음)", loc="left")
    ax.margins(y=.12)
    ax.grid(axis="x", visible=False)
    o.save(fig, "3_before", "도달하기 전의 역행폭과 상승의 모양", "참고 가격은 같은 종목의 하루 움직임을 순서만 섞은 것. 변동성이 몰리는 성질과 시장이 함께 움직이는 성질이 사라짐")


def book(o: Page) -> None:
    w, v = (o.read(n).query("look == '전체' and `drop` == .2").set_index("size_from") for n in ("windows", "ref2_windows"))
    y = o.read("rise_years").query("`drop` == .2").pivot(index="year", columns="size_from", values="n").fillna(0)
    fig, axes = o.plt.subplots(1, 2, figsize=(12, 4.6), width_ratios=(1.3, 1))
    ax = axes[0]
    ax.bar(y.index, y[.5], width=.8, color="#9cc4f3", label="+50% 이상")
    ax.bar(y.index, y[1.0], width=.8, color=bm.BLUE, label="그중 +100% 이상")
    top = y[.5].nlargest(3).index
    for k in [*top, y[.5].idxmin()]:
        _label(ax, k, y.loc[k, .5], f"{int(y.loc[k, .5])}")
    ax.set_ylabel("서로 다른 상승의 수")
    ax.set_xlabel("상승 안에서 처음 적격이 된 해")
    ax.set_title(f"해마다의 상승 (+50% 이상 {int(y[.5].sum()):,}번)", loc="left")
    ax.legend(frameon=False, fontsize=8.5)
    ax.grid(axis="x", visible=False)
    ax, ks = axes[1], (0, 1, 2, 5, 10, 20, 60)
    for t, c, word in ((w, bm.BLUE, "실제"), (v, GREY, "순서만 섞은 참고 가격")):
        r = t.loc[.5]
        share = [100 * r["none"]] + [100 * (r["none"] + (1 - r["none"]) * r[f"to_{k}"]) for k in ks[1:]]
        ax.plot(range(len(ks)), share, "-o", color=c, markersize=6, linewidth=2, label=word)
        for i, b in enumerate(share):
            _label(ax, i, b, f"{b:.0f}", dy=7 if c == bm.BLUE else -14)
    ax.set_xticks(range(len(ks)), ["없음"] + [f"{k}일\n이하" for k in ks[1:]])
    ax.set_ylabel("+50% 이상 상승의 %, 누적")
    ax.set_title("+30% 이상 남은 채로 살 수 있던 날의 수", loc="left")
    ax.margins(y=.13)
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    o.save(fig, "4_book", "한 상승을 한 번만 센 목록: 언제 있었고, 며칠 동안 살 수 있었나", "저점 종가에서 시작해 최고 종가에서 20% 내려오면 끝난 것으로 셈")


def where(o: Page) -> None:
    y, r = o.read("years"), o.read("reach").query("mark == 250 and kind == 'close'").set_index(["look", "level"])["share"]
    fig, axes = o.plt.subplots(1, 3, figsize=(13, 4.4), width_ratios=(1.7, 1, .75))
    ax = axes[0]
    ax.plot(y["year"], 100 * y["up0.5"], "-o", color=bm.BLUE, markersize=4, linewidth=2, label="+50% 도달")
    ax.plot(y["year"], 100 * y["dn0.3"], "-o", color=RED, markersize=4, linewidth=2, label="−30% 도달")
    ax.set_ylabel("매수일의 % (250거래일 안, 종가)")
    ax.set_xlabel("산 해")
    ax.set_title("산 해마다", loc="left")
    ax.legend(frameon=False, fontsize=8.5, ncols=2)
    ax.margins(y=.14)
    for ax, names, words, title in ((axes[1], [f"변동성 {q}분위" for q in range(1, 6)], ["낮음", "2", "3", "4", "높음"], "산 날의 변동성 5분위"), (axes[2], ["시총 1–500위", "시총 501–1500위", "시총 1501–3000위"], ["1–500", "501–1500", "1501–3000"], "산 날의 시총 순위")):
        x = np.arange(len(names))
        for level, c, side in ((.5, bm.BLUE, -.2), (-.3, RED, .2)):
            v = [100 * r.get((k, level), np.nan) for k in names]
            ax.bar(x + side, v, width=.38, color=c)
            for a, b in zip(x, v):
                _label(ax, a + side, b, f"{b:.0f}")
        ax.set_xticks(x, words)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    o.save(fig, "5_where", "큰 상승이 잦은 종목에서는 큰 하락도 잦았다. 해마다의 차이도 컸다")


def write_figures(public: Path, folder: Path, note: str = NOTE) -> None:
    o = Page(public, folder, note)
    reach(o), ends(o), before(o), book(o), where(o)


if __name__ == "__main__":
    write_figures(Path(sys.argv[1]), Path(sys.argv[2]))
