"""Private index of the real charts already made (76 cases, the 60 of C-16, both sides of the 30 blind questions): by subject, which
file and page to open, and all of them again in small with the confirmations of the 10% waves. No new case is drawn, the old files
stay as they are. Everything here holds single names: private. Only the number of charts per subject leaves this module."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import bigmove_study as bm
from . import experience_study as ex
from . import opportunity_study as op

FILES = {"사례집": "experience_cases.pdf (76장)", "60장": "opportunity_60.pdf (60장)", "블라인드": "30문항의 양쪽 (60개, 복기용 차트북은 문항 번호가 쪽 번호)"}
FRONT = 60 // 30                                                   # index pages before the charts of the case book, per table
PLACE = ("맨 위", "둘째", "셋째", "맨 아래")


def cards(m: op.Market, d: pd.DataFrame, days: dict, key: pd.DataFrame | None, end: pd.DataFrame) -> pd.DataFrame:
    """One row per printed chart, found again with the same seeds the books were made with."""
    first = op.choose(days)
    a = d.iloc[first["i"].to_numpy()].assign(file="60장", page=np.arange(len(first)) // 4 + 1, place=[PLACE[i % 4] for i in range(len(first))], part=first["kind"].to_numpy())
    sets = ex.cases(d, set(d["col"].to_numpy()[first["i"]].tolist()))
    flat = [(h, i) for h, rows in sets for i in rows]
    front = FRONT * (1 if key is None else 2)
    b = d.iloc[[i for _, i in flat]].assign(file="사례집", page=np.arange(len(flat)) // 4 + 1 + front, place=[PLACE[i % 4] for i in range(len(flat))], part=[h for h, _ in flat])
    parts = [b, a]
    if key is not None:
        col, rows = {s: j for j, s in enumerate(m.symbols)}, []
        for q in key.sort_values("number").itertuples():
            for side in ("winner", "failure"):
                j, t = col[str(getattr(q, f"{side}_symbol"))], int(np.searchsorted(m.dates, pd.Timestamp(getattr(q, f"{side}_date"))))
                was = ex.before(m.close[:, j], m.volume[:, j])
                x = ex.follow(m.open[:, j], m.close[:, j], m.volume[:, j], was["sigma"].astype(float), np.array([t]))
                rows.append({k: v[0] for k, v in x.items()} | {"t": t, "col": j, "room": min(len(m.dates) - 1 - t, ex.SPAN), "file": "블라인드", "page": q.number, "place": q.winner_side if side == "winner" else "AB".replace(q.winner_side, ""), "part": "큰 승자" if side == "winner" else "실패"})
        parts.append(pd.DataFrame(rows).sort_values(["page", "place"]))
    x = pd.concat(parts, ignore_index=True)
    return x.assign(reason=np.where(x["ends"].astype(bool), x["col"].map(end.set_index("col")["reason"]), ""))


def subjects(x: pd.DataFrame) -> dict:
    """{subject: charts}. A chart can stand under several."""
    b, k = ex.band(x["max60"].to_numpy(float)), ex.kinds(x)
    out = {"작은 상승 1. 60거래일 최고 +5–10%": b == 2, "작은 상승 2. 60거래일 최고 +10–20%": b == 3, "작은 상승 3. 60거래일 최고 +20–30%": b == 4,
           "작은 상승 4. 10거래일 안에 +10%, 그러나 +30%에는 못 감": (x["up0.1"] > 0) & (x["up0.1"] <= 10) & (x["up0.3"] == 0)}
    out |= {f"실패 {i}. {n}": k[n] for i, n in enumerate((n for n in ex.KINDS if n not in ("크게 오르고 유지", "가격이 끝남")), 1)}
    out |= {f"가격이 끝남: {r}": x["reason"] == r for r in ("합병", "부실 · 요건 미달", "기타", "미확인")}
    out["문턱 근처: 최고 +25–35%, 최저 −17–−23%, 또는 끝이 ±3% 안"] = x["max250"].between(.25, .35) | x["min250"].between(-.23, -.17) | x["end250"].between(-.03, .03)
    out["비교. 크게 오르고 유지"] = k["크게 오르고 유지"]
    return {n: np.asarray(v, bool) for n, v in out.items()}


def _where(r) -> str:
    return f"{r.file} {r.page}번 {r.place}" if r.file == "블라인드" else f"{r.file} {r.page}쪽 {r.place}"


def write(m: op.Market, x: pd.DataFrame, waves: pd.DataFrame, names: dict, file: Path, back: int = 60) -> pd.DataFrame:
    plt = bm.use_fonts()
    from matplotlib.backends.backend_pdf import PdfPages
    plt.rcParams["axes.unicode_minus"] = False
    family = plt.rcParams["font.family"]
    plt.rcParams["font.family"] = [*([family] if isinstance(family, str) else family), "DejaVu Sans"]                  # for the minus sign
    by, sub = {c: g for c, g in waves.groupby("col")}, subjects(x)
    turns = []
    for r in x.itertuples():
        g = by.get(r.col)
        g = g[(g["q"] > r.t - back) & (g["q"] <= r.t + ex.SPAN)] if g is not None else waves.iloc[:0]
        turns.append(g[["q", "up"]].to_numpy())
    after = [z[z[:, 0] > t] if len(z) else z for z, t in zip(turns, x["t"])]
    about = pd.DataFrame({"어디": [_where(r) for r in x.itertuples()], "종목": [f"{names.get(m.symbols[c], '')[:24]} ({m.symbols[c]})" for c in x["col"]], "매수일": [str(m.dates[t + 1].date()) for t in x["t"]],
                          "최고": [f"{100 * v:+.0f}% ({int(n)}일)" for v, n in zip(x["max250"], x["max250_day"])], "최저": [f"{100 * v:+.0f}% ({int(n)}일)" for v, n in zip(x["min250"], x["min250_day"])], "끝": [f"{100 * v:+.0f}%" for v in x["end250"]],
                          "10% 오름/내림 확인": [f"{int((z[:, 1] == True).sum()) if len(z) else 0} / {int((z[:, 1] == False).sum()) if len(z) else 0}" for z in after],      # noqa: E712
                          "유형": ex.describe(x)["유형"].to_numpy(), "끝난 사유": x["reason"], "내가 본 것": " " * 40})
    head = "개인 보관용, 외부 공유 금지"
    count = pd.DataFrame([{"subject": n} | {f: int((at & (x["file"] == f)).sum()) for f in FILES} | {"all": int(at.sum())} for n, at in sub.items()])
    with PdfPages(file) as pdf:
        pages, p = [], 2                                           # a list, then small charts, subject by subject
        for at in sub.values():
            n = int(at.sum())
            pages.append((p, p + -(-n // 26)) if n else (0, 0))
            p += -(-n // 26) + -(-n // 20)
        fig, ax = plt.subplots(figsize=(15, 10))
        ax.axis("off")
        ax.set_title(f"이미 만든 실제 차트를 주제로 찾기 ({head})", loc="left", fontsize=13)
        how = ["한 차트가 여러 주제에 나올 수 있습니다. 유형은 지나고 나서 붙인 이름이며, 산 날에는 알 수 없었습니다.", "큰 그림은 아래 파일의 해당 쪽에서 봅니다. " + ", ".join(f"{k} = {v}" for k, v in FILES.items()),
               "작은 그림: 세로선 = 산 날, 회색 바탕 = 산 뒤 20거래일, ▲ = 저점에서 +10%가 확인된 날, ▼ = 고점에서 −9.1%가 확인된 날(그날 저녁에 알 수 있던 것).", "볼 때 적을 것: 산 날까지의 모습 / 처음 20일에 달라진 점 / 되돌림의 모양과 거래량 / 손을 뗐을 날과 이유 (목록의 마지막 칸이 비어 있습니다)."]
        for i, s in enumerate(how):
            ax.text(0, .97 - .035 * i, s, fontsize=10, transform=ax.transAxes)
        show = count.rename(columns={"subject": "주제", "all": "합"}).assign(목록=[f"{a}쪽" if a else "" for a, _ in pages], 작은그림=[f"{b}쪽" if b else "" for _, b in pages])
        g = ax.table(cellText=show.astype(str).to_numpy(), colLabels=list(show), cellLoc="left", bbox=(0, .05, .92, .74), colWidths=[.46, .09, .09, .09, .07, .1, .1])
        g.auto_set_font_size(False), g.set_fontsize(10)
        pdf.savefig(fig), plt.close(fig)
        for name, at in sub.items():
            pick = np.flatnonzero(at)
            for a in range(0, len(pick), 26):
                fig, ax = plt.subplots(figsize=(17, 10))
                ax.axis("off")
                t = about.iloc[pick[a:a + 26]]
                g = ax.table(cellText=t.astype(str).to_numpy(), colLabels=list(t), loc="upper left", cellLoc="left")
                g.auto_set_font_size(False), g.set_fontsize(8), g.auto_set_column_width(range(t.shape[1])), g.scale(1, 1.4)
                ax.set_title(f"{name} ({head})", loc="left", fontsize=12)
                pdf.savefig(fig), plt.close(fig)
            for a in range(0, len(pick), 20):
                fig, axes = plt.subplots(4, 5, figsize=(17, 11))
                for ax in axes.flat[len(pick) - a:]:
                    ax.axis("off")
                for ax, i in zip(axes.flat, pick[a:a + 20]):
                    r = x.iloc[i]
                    t, j = int(r["t"]), int(r["col"])
                    day = np.arange(max(t - back, 0), min(t + ex.SPAN, len(m.dates) - 1) + 1)
                    rel = lambda s: 100 * (m.close[s, j] / float(m.open[t + 1, j]) - 1)
                    ax.axvspan(.5, 20.5, color="#efeee9", zorder=0)
                    ax.axhline(0, color="#999999", linewidth=.7), ax.axvline(.5, color=bm.INK, linewidth=.9)
                    ax.plot(day - t, rel(day), color="#1c5cab", linewidth=1.1)
                    for q, up in turns[i]:
                        ax.plot(int(q) - t, rel(int(q)), "^" if up else "v", color="#12805c" if up else bm.ORANGE, markersize=5)
                    ax.set_xlim(-back, ex.SPAN), ax.tick_params(labelsize=7)
                    ax.set_title(f"{about['어디'].iloc[i]}\n{about['매수일'].iloc[i]} | 최고 {100 * r['max250']:+.0f} 최저 {100 * r['min250']:+.0f} 끝 {100 * r['end250']:+.0f}%", fontsize=7.5, loc="left")
                fig.suptitle(f"{name}, 산 가격 대비 % (CRSP 실제 가격, {head})", fontsize=11, x=.01, ha="left")
                fig.tight_layout(rect=(0, 0, 1, .98))
                pdf.savefig(fig), plt.close(fig)
    return count
