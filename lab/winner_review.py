"""블라인드 30쌍(U-01)의 복기용 차트북: 문제에 보인 1년 뒤로 실제 2년을 이어 그린다. 사용자의 비공개 폴더에만 쓴다 (CRSP).

    python -m lab.winner_review --panel DIR --stored FILE --fix FILE --c13 DIR --answers FILE --out FILE

Only draws what was already chosen and judged: numbers, sides and the 250-session verdict come from the stored key and are not
calculated again. answers = csv with number, choice (A or B), unsure (0/1), reason, right (0/1, how it was scored before).

What a page may show after the signal: the closes of the repaired panel (dividends and splits included), up to 504 sessions and never
after 2023. A day without a close stays empty and is not filled. The delisting value is a mark of its own, not part of the line, and
says whether CRSP has it or the standard rule (-30% / 0%) stands in for a missing one; a stand-in does not enter rise or drawdown.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

from . import bigmove_study as bm
from . import capital_study as cs
from . import winner_charts as wc
from . import winner_study as ws

AHEAD, YEAR = 504, 252
STEPS = (21, 63, 126, 250, 504)
GREEN, RED, SOFT = "#1a8a4a", "#d03b3b", "#77756e"
JUMP = .15                                                    # ln change of raw / adjusted price in one step that is worth a mark
TICKS = (1, 2, 3, 5, 7, 10, 15, 20, 30, 40, 50, 70, 100, 150, 200, 300, 400, 600, 1000, 1500, 2000, 3000, 5000, 10000)


def kind_of(code: int) -> str:
    return {2: "인수·합병", 3: "주식 교환", 4: "청산"}.get(int(code) // 100, "상장폐지·거래소 퇴출")


def after(w: ws.World, t: int, col: int, end: dict | None = None) -> dict:
    """The sessions t .. t+504 of one name. end = row of the delisting table (code, dlret, status) or None.
    path: session, price (100 = close of t, NaN = no close), volume (1 = mean of the year before), quote (close without a trade)."""
    stop = min(t + AHEAD, w.T - 1)
    at, base = np.arange(t, stop + 1), float(w.b.c[t, col])
    price = np.where(w.has[at, col], w.p.close[at, col], np.nan).astype(float) * 100 / base
    v = np.nan_to_num(w.p.volume[:, col].astype(float))
    volume = v[at] / v[t - wc.BACK + 1:t + 1].mean()
    event, closing = int(w.event[col]), None
    if event <= stop:
        seen = end is not None and str(end["status"]) in ("zero", "nonzero")
        closing = {"session": event - t, "price": float(price[event - t]), "observed": seen, "code": int(end["code"]) if end is not None else 0, "dlret": float(end["dlret"]) if seen else None}
        price[event - t:], volume[event - t:] = np.nan, np.nan
    path = pd.DataFrame({"session": at - t, "price": price, "volume": volume, "quote": np.isfinite(price) & (v[at] == 0)})
    last = int(path["session"][path["price"].notna()].max())
    ended = closing is not None or not w.has[t + last + 1:, col].any() and t + last < w.T - 1
    return {"path": path, "closing": closing, "last": last, "ended": bool(ended), "silent": closing is None and not ended and t + last < stop, "cut": stop < t + AHEAD, "sessions": stop - t}


def numbers(a: dict) -> dict:
    """Returns from the close of the signal to the close h sessions later, and the extremes on the way (closes only)."""
    x = a["path"].set_index("session")["price"]
    out = {}
    for h in STEPS:
        if h in x.index and np.isfinite(x[h]):
            out[h] = x[h] / 100 - 1
        else:
            out[h] = "종료" if a["ended"] and h > a["last"] else "2024년" if h > a["sessions"] else "가격 없음"
    seen = x.dropna()
    c = a["closing"]
    if c and c["observed"]:
        seen.loc[c["session"]] = c["price"]
    drop = seen / seen.cummax() - 1
    return out | {"rise": seen.max() / 100 - 1, "rise_at": int(seen.idxmax()), "low": seen.min() / 100 - 1, "low_at": int(seen.idxmin()), "drawdown": float(drop.min()), "drawdown_at": int(drop.idxmin())}


def adjustments(raw: np.ndarray, close: np.ndarray) -> list[tuple[int, float]]:
    """(place, new shares per old share) where the printed price and the adjusted one part by more than JUMP: splits, reverse
    splits or a very large distribution. Prices alone do not tell these apart."""
    ok = np.flatnonzero(np.isfinite(raw) & np.isfinite(close) & (raw > 0) & (close > 0))
    r = np.log(close[ok].astype(float) / raw[ok].astype(float))
    step = np.diff(r)
    return [(int(ok[i + 1]), float(np.exp(step[i]))) for i in np.flatnonzero(np.abs(step) > JUMP)]


def _date(w, t, s):
    return str(w.p.dates[t + s].date()) if t + s < w.T else "2024년 이후"


def _side(ax, bx, tx, w, s: dict, y: tuple, v: float) -> None:
    b, a, color = s["before"], s["after"], GREEN if s["winner"] else RED
    x = a["path"]
    ax.axvspan(-wc.BACK, 0, color="#f3f2ee", zorder=0)
    bx.axvspan(-wc.BACK, 0, color="#f3f2ee", zorder=0)
    ax.plot(b["session"], b["price"], color=color, linewidth=1.0, alpha=.65)
    ax.plot(x["session"], x["price"], color=color, linewidth=1.5)
    ax.axhline(100, color=SOFT, linewidth=.6, linestyle=":")
    ax.set_yscale("log")
    ax.set_ylim(*y)
    ax.set_yticks([k for k in TICKS if y[0] <= k <= y[1]], [f"{k:,}" for k in TICKS if y[0] <= k <= y[1]])
    ax.minorticks_off()
    bx.bar(b["session"], np.minimum(b["volume"], v), width=1.0, color=color, alpha=.45)
    bx.bar(x["session"][1:], np.minimum(x["volume"][1:], v), width=1.0, color=color, alpha=.75)
    bx.set_ylim(0, v)
    bx.set_yticks([0, round(v / 2, 1), v])
    for at, name in ((0, "판단일"), (YEAR, "1년 (252일)"), (AHEAD, "2년 (504일)")):
        for k in (ax, bx):
            k.axvline(at, color=bm.INK, linewidth=1.1 if at == 0 else .8, linestyle="-" if at == 0 else (0, (4, 3)))
        ax.text(at + (4 if at < AHEAD else -4), .985, f"{name}\n{_date(w, s['t'], at)}", transform=ax.get_xaxis_transform(), fontsize=7, va="top", ha="left" if at < AHEAD else "right", color=bm.INK, bbox={"facecolor": "white", "edgecolor": "none", "alpha": .75, "pad": 1}, zorder=5)
    notes, c = [], a["closing"]
    if c:
        ax.plot([c["session"]], [max(c["price"], y[0])], marker="X" if c["observed"] else "o", markersize=8, color=color, markerfacecolor=color if c["observed"] else "white", zorder=6, clip_on=False, linestyle="none")
        how = f"CRSP 상장폐지 수익률 {c['dlret']:+.1%} 반영" if c["observed"] else "상장폐지 수익률 결측, 표준 규칙의 가정값(빈 동그라미)"
        notes.append(f"{c['session']}거래일째({_date(w, s['t'], c['session'])}) 시계열 종료: {kind_of(c['code'])}(코드 {c['code']}). 마지막 값 {c['price'] / 100 - 1:+.1%}, {how}")
    elif a["ended"]:
        notes.append(f"{a['last']}거래일째({_date(w, s['t'], a['last'])})에 가격 기록이 끝남. 상장폐지 값은 확인되지 않아 표시하지 않음")
    blank = (a["last"] + 1 if a["ended"] else a["sessions"] + 1 if a["cut"] else None)
    if c:
        blank = c["session"] + 1
    if blank is not None and blank < AHEAD:
        for k in (ax, bx):
            k.axvspan(blank, AHEAD, facecolor="#ebeae5", edgecolor="#d5d3cb", hatch="///", linewidth=0, zorder=0)
        ax.text((blank + AHEAD) / 2, .06, "가격 없음\n(시계열 종료)" if a["ended"] else "2024년 자료\n사용 안 함", transform=ax.get_xaxis_transform(), ha="center", fontsize=7.5, color=SOFT)
    if a["cut"] and not a["ended"]:
        notes.append(f"2024년 자료를 쓰지 않아 {a['sessions']}거래일({_date(w, s['t'], a['sessions'])})까지만 표시")
    if a["silent"]:                                               # no price up to the end of the page, though the name is quoted again later
        for k in (ax, bx):
            k.axvspan(a["last"] + 1, a["sessions"], facecolor="#ebeae5", edgecolor="#d5d3cb", hatch="///", linewidth=0, zorder=0)
        ax.text((a["last"] + 1 + a["sessions"]) / 2, .06, "가격 없음\n(자료에 종가가 없음)", transform=ax.get_xaxis_transform(), ha="center", fontsize=7.5, color=SOFT)
        notes.append(f"{a['last'] + 1}거래일째({_date(w, s['t'], a['last'] + 1)})부터 {a['sessions']}거래일째까지 자료에 종가가 없어 비워 둠(상장폐지 기록은 아님)")
    if s["how"] == cs.SILENT:
        notes.append("위 판정값은 60거래일 동안 가격이 없으면 마지막 종가의 70%에 판 것으로 보는 기존 규칙의 값(실제 매도 아님)")
    if s["how"] == cs.EVENT:
        notes.append("위 판정값은 250거래일 전에 상장폐지되어 그때의 값으로 판정한 것")
    for at, k in s["adjusted"]:
        ax.plot([at], [.015], marker="^", markersize=6, color=bm.INK, transform=ax.get_xaxis_transform(), clip_on=False, linestyle="none", zorder=6)
    if s["adjusted"]:
        shown = ", ".join(f"{at:+d}일 ×{k:.3g}" for at, k in s["adjusted"][:5]) + (f" 외 {len(s['adjusted']) - 5}건" if len(s["adjusted"]) > 5 else "")
        notes.append(f"▲ 분할·병합 또는 큰 배당의 수정(가격에 반영됨): {shown}")
    inside = x[(x["session"] > 0) & (x["session"] <= a["last"])]
    if inside["price"].isna().any():
        notes.append(f"종가가 없는 날 {int(inside['price'].isna().sum())}일은 비워 둠")
    if inside["quote"].any():
        notes.append(f"거래 없이 호가 중간값만 있는 날 {int(inside['quote'].sum())}일")
    ax.set_title(f"{s['side']}  ·  {'정답 (250거래일 +100% 이상)' if s['winner'] else '오답 (250거래일 −30% 이하)'}  ·  {s['name']}", loc="left", fontsize=11, color=color)
    bx.set_xlabel("판단일부터의 거래일", fontsize=8)
    ax.tick_params(labelbottom=False)
    bx.set_xlim(-wc.BACK - 2, AHEAD + 4)
    bx.set_xticks([-252, -126, 0, 126, 252, 378, 504])
    n = s["numbers"]
    tx.axis("off")
    cells = [(f"{h}일", f"{n[h]:+.1%}" if not isinstance(n[h], str) else n[h]) for h in STEPS] + [("최대 상승", f"{n['rise']:+.1%}\n({n['rise_at']}일째)"), ("최저점", f"{n['low']:+.1%}\n({n['low_at']}일째)"), ("최대 낙폭", f"{n['drawdown']:.1%}\n({n['drawdown_at']}일째)")]
    for i, (head, value) in enumerate(cells):
        at = .055 + i * .127
        tx.text(at, 1.0, head, transform=tx.transAxes, fontsize=7.6, ha="center", va="top", color=SOFT)
        tx.text(at, .87, value, transform=tx.transAxes, fontsize=9, ha="center", va="top", color=bm.INK, linespacing=1.25)
    lines = [f"기존 정답 판정값(다음 날 시가 매수, 비용 뒤 250거래일 순수익): {s['verdict']:+.1%}"] + notes
    text = "\n".join("\n".join(textwrap.wrap(k, 60, subsequent_indent="   ")) for k in lines)
    tx.text(0, .53, text, transform=tx.transAxes, fontsize=7.2, va="top", color="#45433e", linespacing=1.4)


def page(plt, w, number: int, many: int, sides: dict, answer: dict | None):
    parts = [k for s in sides.values() for k in (s["before"][["price"]], s["after"]["path"][["price"]].dropna())]
    parts += [pd.DataFrame({"price": [s["after"]["closing"]["price"]]}) for s in sides.values() if s["after"]["closing"]]
    y = wc._limits(parts)
    y = (y[0], y[1] * 1.12)
    v = float(np.ceil(max(np.nanpercentile(np.r_[s["before"]["volume"], s["after"]["path"]["volume"]], 98.5) for s in sides.values())))
    fig = plt.figure(figsize=(11.7, 8.27))
    g = fig.add_gridspec(3, 2, height_ratios=(3.3, .95, 1.35), left=.065, right=.985, top=.865, bottom=.035, hspace=.13, wspace=.12)
    for k, side in enumerate("AB"):
        ax = fig.add_subplot(g[0, k])
        bx = fig.add_subplot(g[1, k], sharex=ax)
        box = g[2, k].get_position(fig)
        tx = fig.add_axes([box.x0, box.y0, box.width, box.height - .035])
        _side(ax, bx, tx, w, sides[side], y, v)
        if k == 0:
            ax.set_ylabel("판단일 종가 = 100 (로그 눈금)", fontsize=8.5)
            bx.set_ylabel("거래량 (배)", fontsize=8.5)
    good = next(k for k, s in sides.items() if s["winner"])
    fig.text(.012, .972, f"문제 {number} / {many}", fontsize=15, weight="bold", va="center")
    if answer:
        fig.text(.135, .972, f"정답 {good}   ·   내 답 {answer['choice']}{' (불확실)' if answer['unsure'] else ''}   ·   {'맞음' if answer['choice'] == good else '틀림'}", fontsize=12.5, weight="bold", va="center", color=GREEN if answer["choice"] == good else RED)
        fig.text(.012, .945, "\n".join(textwrap.wrap(f"당시 이유(요약): {answer['reason']}", 95)), fontsize=9.5, va="top")
    else:
        fig.text(.135, .972, f"정답 {good}   ·   내 답: 기록 없음", fontsize=12.5, va="center")
    fig.text(.985, .972, "회색 배경 = 문제에서 보인 1년", fontsize=8, ha="right", va="center", color=SOFT)
    fig.text(.012, .008, f"가격 = 배당·분할을 반영한 CRSP 수정 종가. 수익률·최대 상승·최저점은 판단일 종가 기준, 최대 낙폭은 판단일 이후 고점 대비 (모두 종가). 두 차트의 눈금은 같고, 거래량은 이전 1년 평균 = 1이고 {v:g}배에서 자름.", fontsize=6.8, color=SOFT)
    return fig


def book(w: ws.World, key: pd.DataFrame, answers: pd.DataFrame | None, names: dict, table: pd.DataFrame | None, raw: pd.DataFrame | None, file: Path) -> dict:
    """Draws one page per line of the key and returns counts only (no name, no price)."""
    from matplotlib.backends.backend_pdf import PdfPages
    plt = wc._fonts()
    where, ends = {str(s): j for j, s in enumerate(w.p.symbols)}, {} if table is None else table.assign(symbol=table["symbol"].astype(str)).set_index("symbol").to_dict("index")
    said = {} if answers is None else answers.set_index("number").to_dict("index")
    count = {"pages": 0, "answers": 0, "right": 0, "delisted_in_2_years": 0, "value_missing_in_crsp": 0, "ended_without_value": 0, "cut_by_2024": 0, "sides_with_adjustments": 0, "sides_with_days_without_a_close": 0}
    with PdfPages(file, metadata={"Title": "U-01 복기용 차트북 (비공개)"}) as pdf:
        for q in key.sort_values("number").itertuples():
            sides = {}
            for what in ("winner", "failure"):
                symbol, day = str(getattr(q, f"{what}_symbol")), pd.Timestamp(getattr(q, f"{what}_date"))
                col, t = where[symbol], int(w.p.dates.get_loc(day))
                a = after(w, t, col, ends.get(symbol))
                lo, hi = t - wc.BACK + 1, t + a["sessions"] + 1
                jumps = [] if raw is None else [(at + lo - t, k) for at, k in adjustments(raw[symbol].to_numpy()[lo:hi], np.where(w.has[lo:hi, col], w.p.close[lo:hi, col], np.nan))]
                side = q.winner_side if what == "winner" else "AB".replace(q.winner_side, "")
                sides[side] = {"side": side, "winner": what == "winner", "name": f"{names.get(symbol, '')} (PERMNO {symbol})", "t": t, "before": wc.before(w, t, col), "after": a, "numbers": numbers(a), "adjusted": jumps, "verdict": float(getattr(q, f"{what}_net250")), "how": int(ws.paid(w, np.array([t]), np.array([col]), 250)[1][0])}
                c = a["closing"]
                count["delisted_in_2_years"] += c is not None
                count["value_missing_in_crsp"] += c is not None and not c["observed"]
                count["ended_without_value"] += a["ended"] and c is None
                count["cut_by_2024"] += a["cut"] and not a["ended"]
                count["sides_with_adjustments"] += bool(jumps)
                count["sides_with_days_without_a_close"] += bool(a["silent"] or a["path"]["price"][:a["last"] + 1].isna().any())
            answer = said.get(q.number)
            fig = page(plt, w, q.number, len(key), sides, answer)
            pdf.savefig(fig)
            plt.close(fig)
            count["pages"] += 1
            count["answers"] += answer is not None
            count["right"] += answer is not None and answer["choice"] == q.winner_side
    return {k: int(v) for k, v in count.items()}


def check_key(w: ws.World, d: pd.DataFrame, key: pd.DataFrame, answers: pd.DataFrame | None) -> None:
    """The stored key is the pairs of C-13, its verdicts are the stored ones, and the answers score as they did before."""
    p = wc.choose(d)
    p = p[p["use"] == "blind"].set_index("number")
    k = key.set_index("number")
    if sorted(k.index) != sorted(p.index) or (k["winner_side"] != p["winner_side"].reindex(k.index)).any():
        raise SystemExit("정답표의 번호나 A/B 배치가 C-13의 짝과 다름")
    for what in ("winner", "failure"):
        r = d.loc[p[what].reindex(k.index)]
        if (w.p.symbols[r["col"]].astype(str) != k[f"{what}_symbol"].astype(str).to_numpy()).any() or (w.p.dates[r["t"]] != pd.DatetimeIndex(k[f"{what}_date"])).any() or not np.allclose(r["net250"], k[f"{what}_net250"], atol=1e-4):
            raise SystemExit("정답표의 종목, 날짜, 판정값이 저장된 행과 다름")
    if answers is not None:
        a = answers.set_index("number")
        if ((a["choice"] == k["winner_side"].reindex(a.index)).astype(int) != a["right"]).any():
            raise SystemExit("답안의 채점이 이전 채점과 다름")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="U-01 복기용 차트북")
    for k in ("panel", "stored", "fix", "c13", "answers", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.out.exists():
        raise SystemExit("파일이 이미 있음: 덮어쓰지 않음")
    charts = a.c13 / "charts_private"
    key = pd.read_csv(next(charts.glob("*/blind_key.csv")), dtype={"winner_symbol": str, "failure_symbol": str})
    answers = pd.read_csv(a.answers)
    w, _ = ws.crsp_world(a.panel, a.stored, a.fix, a.c13 / "private", False)
    d = pd.read_parquet(a.c13 / "private" / "rows.parquet")
    check_key(w, d, key, answers)
    with tempfile.TemporaryDirectory() as tmp:
        p = wc.choose(d)
        wc.draw_blind(w, d, p[p["use"] == "blind"], Path(tmp) / "again.pdf")
        same = (Path(tmp) / "again.pdf").read_bytes() == (charts / "2_블라인드_30쌍.pdf").read_bytes()
    symbols = sorted({*key["winner_symbol"], *key["failure_symbol"]})
    raw = bm.read_wide(a.panel / "extra_raw_close.parquet", symbols).reindex(w.p.dates)
    names = pd.read_csv(a.panel / "info.csv", dtype={"symbol": str}).set_index("symbol")["name"].dropna().astype(str).to_dict()
    count = book(w, key, answers, names, pd.read_parquet(a.fix), raw, a.out)
    print(json.dumps(count | {"old_question_file_redrawn_byte_for_byte": same, "last_day": str(w.p.dates[-1].date())}, ensure_ascii=False))


if __name__ == "__main__":
    main()
