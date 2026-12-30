"""C-11: C-10 (lab/sell_study.py, unchanged) once more on corrected delisting bars, and what that moves. Group 0, trades only.

    python -m lab.sell_fix_study checks --panel DIR --eligible FILE --stored DIR --work DIR
    python -m lab.sell_fix_study run    --panel DIR --eligible FILE --stored DIR --work DIR --out DIR --code HASH

checks: 1 counts, 2-4 only the approved cells move, 5 the repaired reader gives the same bars from the source, and with the
        correction off the stored C-10 trades come out bit for bit.
run:    'main' (DLRET as the source has it) and 'low' (-30% for performance delistings with exactly 0), one time each. Stops
        before any table when an entry, a planned day or a trade sold before the end differs from the stored one.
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
from . import crsp
from . import delist_fix as df
from . import edge_confirm as ec
from . import edge_study as es
from . import sell_study as ss

SAME = ["group", "root", "t", "col", "w", "y", "q", "fifth", "sigma", "r60", "money", "cost"]
CLASS = {2: "합병 등 (200대)", 3: "교환 (300대)", 4: "청산 (400대)", 5: "퇴출 등 (500대)"}
DEEP = -0.50


class Stop(SystemExit):
    pass


def must(ok: bool, what: str, log=print) -> None:
    log(f"  {'통과' if ok else '실패'}  {what}")
    if not ok:
        raise Stop(f"검산 실패, 중단: {what}")


def equal(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a == b) | ((a != a) & (b != b))


def load(panel: Path, eligible: Path) -> bm.Prices:
    p = es.load_group(panel, eligible, 0)
    info = pd.read_csv(panel / "info.csv", dtype={"symbol": str}).set_index("symbol")
    p.merged, p.symbols = info["delist_code"].dropna().to_dict(), p.symbols.astype(str)
    return p


def corrected(p: bm.Prices, table: pd.DataFrame, scenario: str) -> bm.Prices:
    new, _ = df.patch({"open": p.open, "close": p.close}, p.symbols, table, scenario)
    q = bm.Prices(p.dates, p.symbols, new["open"], new["close"], p.volume, p.eligible, p.line, p.spy, cap_rank=p.cap_rank)
    fixed = table[table["how"].isin(["replace", "add"])]
    q.merged = p.merged | dict(zip(fixed["symbol"], fixed["code"]))
    return q


class Stored:
    """The trades of C-10 as saved: entries, planned days, net per planned day (float32), kind of end."""

    def __init__(self, folder: Path):
        self.d = pd.read_parquet(folder / "private" / "trades.parquet")
        z = np.load(folder / "private" / "paid.npz")
        self.net, self.end = z["net"], z["end"]
        self.plan = {(H, n): self.d[f"{H} {n}"].to_numpy() for H in ss.HS for n in ss.RULES} | {(H, f"F {h}일"): np.full(len(self.d), h) for H in ss.HS for h in ss.FIXED if h <= H}


def same_entries(d: pd.DataFrame, old: Stored, entry: np.ndarray, log=print) -> None:
    must(len(d) == len(old.d), f"진입 {len(old.d):,}건의 수가 같음", log)
    for c in SAME + ["entry"]:
        x = entry if c == "entry" else d[c].to_numpy()
        y = old.d[c].to_numpy()
        must(bool(np.all(x == y) if x.dtype == object or c == "group" else np.all(equal(x, y))), f"진입의 {c}가 모두 같음", log)


def build(p: bm.Prices, money: np.ndarray, book: bool, cache: dict):
    """sell_study.prepare; the shuffles depend on the entries only, so the second scenario reuses the first one's."""
    if not book:
        none = np.full(p.close.shape, np.nan, "float32")
        b = es.Board(p, none, none, *bm.volatility(p))
        b.fwd, b.up, b.dn = {}, {}, {}
        mv = ss.moves(b)
        d, _ = ss.entries(b, mv["r60"], ss.crossings(b, mv), money)
        return ss.Trades(b, d, p.merged)
    far = ss.far_shuffles
    def once(d):
        key = pd.util.hash_pandas_object(d[["group", "t", "fifth"]], index=True).sum()
        if key not in cache:
            cache[key] = far(d)
        return cache[key]
    ss.far_shuffles = once
    try:
        return ss.prepare(p, money)
    finally:
        ss.far_shuffles = far


# --------------------------------------------------------------------------- checks

def checks(panel: Path, eligible: Path, stored: Path, work: Path, log=print) -> None:
    t0, t = time.time(), pd.read_parquet(work / "table.parquet")
    log("1. 종목 수")
    must(len(t) == t["symbol"].nunique() == 9375, f"상장폐지 코드가 있는 종목 {len(t):,}개, 한 종목은 한 줄", log)
    must(int((t["how"] == "normal").sum()) == 1206, "이미 맞는 종목 1,206개", log)
    log("2-4. 바뀐 칸 (전체 종목의 시가 · 고가 · 저가 · 종가)")
    names = [s for s in bm.columns_of(panel / "close.parquet") if s != bm.BENCHMARK]
    fix = t[t["how"].isin(["replace", "add"])].set_index("symbol")
    log(f"  보정 {len(fix):,}개 (바꿈 {(fix['how'] == 'replace').sum():,}, 새로 넣음 {(fix['how'] == 'add').sum():,}), 뒤의 빈 막대를 지운 종목 {(fix['clear'] > 0).sum():,}, 지운 막대 {fix['clear'].sum():,}")
    right = t[t["how"] == "normal"].set_index("symbol")
    for f in ("close", "open", "high", "low"):
        n = dict.fromkeys(("moved", "outside", "traded", "bars", "size", "after", "right", "twice", "zero"), 0)
        worst = 0.0
        for k in range(0, len(names), 3000):
            part = names[k:k + 3000]
            col = {s: j for j, s in enumerate(part)}
            x, v = (bm.read_wide(panel / f"{g}.parquet", part)[part].to_numpy("float32") for g in (f, "volume"))
            new, done = df.patch({f: x}, part, t, "main")
            y, some = new[f], fix[fix.index.isin(part)]
            i, j = some["at"].to_numpy(), np.array([col[s] for s in some.index])
            allowed = np.zeros(x.shape, bool)
            for a, b in zip(i, j):
                allowed[a + 1:, b] = True
            moved = ~equal(x, y)
            n["moved"] += int(moved.sum())
            n["outside"] += int((moved & ~allowed).sum())
            n["traded"] += int((moved & (v > 0)).sum())
            n["bars"] += len(done)
            n["twice"] += int((~equal(df.patch({f: y}, part, t, "main")[0][f], y)).sum())
            last = len(y) - 1 - np.isfinite(y)[::-1].argmax(axis=0)
            n["after"] += int((last[j] != i + 1).sum())
            n["zero"] += int((y[i + 1, j] == 0).sum())
            if f == "close":
                want = 1 + some["dlret"].to_numpy()
                off = np.abs(y[i + 1, j].astype("float64") / x[i, j] - want)
                worst = max(worst, off.max())
                n["size"] += int((off > 1e-6 * np.maximum(1, want)).sum())
                ok = right[right.index.isin(part)]
                i, j, want = ok["at"].to_numpy(), np.array([col[s] for s in ok.index]), 1 + ok["dlret"].to_numpy()
                n["right"] += int((np.abs(y[i + 1, j].astype("float64") / y[i, j] - want) > 1e-6 * np.maximum(1, want)).sum())
            del x, y, v, new, moved, allowed
        must(n["outside"] == 0, f"{f}: 보정 대상의 상장폐지 뒤 칸 밖에서는 모든 칸이 비트 단위로 같음 (바뀐 칸 {n['moved']:,})", log)
        must(n["traded"] == 0, f"{f}: 거래가 있던 칸은 하나도 바뀌지 않음", log)
        must(n["bars"] == len(fix) and n["after"] == 0, f"{f}: 새 막대는 종목당 하나이고 그 뒤에 남은 가격이 없음 (덮어쓰기 없음)", log)
        must(n["twice"] == 0, f"{f}: 보정을 두 번 해도 같은 값", log)
        if f == "close":
            must(n["size"] == 0, f"새 막대 ÷ 마지막 거래일 종가 = 1 + 원본 DLRET (가장 큰 차이 {worst:.1e})", log)
            must(n["right"] == 0, "이미 맞는 1,206개는 같은 식의 값과 같음", log)
            log(f"  DLRET −100%: {(fix['dlret'] <= -1).sum()}개, 새 가격 0원: {n['zero']}개")
    log(f"5. 0번 묶음을 원본에서 다시 계산 [{time.time() - t0:.0f}s]")
    r = pd.read_parquet(work / "group0_rows.parquet")
    for c in ("SHRCD", "EXCHCD"):
        r[c] = r[c].astype(str).str.replace(r"\.0$", "", regex=True)
    r = r[r["SHRCD"].isin(crsp.COMMON_SHRCD) & r["EXCHCD"].isin(crsp.EXCHANGES)].copy()
    for c in ("PRC", "VOL", "RET", "RETX", "SHROUT", "CFACPR", "OPENPRC", "BIDLO", "ASKHI", "DLSTCD", "DLRET"):
        r[c] = pd.to_numeric(r[c], errors="coerce").astype("float64")
    adj = crsp.adjust(r)
    p = load(panel, eligible)
    q = corrected(p, t, "main")
    col = {s: j for j, s in enumerate(q.symbols)}
    bars = adj[adj["date"].isna()].set_index("symbol")
    f0 = fix[fix["group0"]]
    j, i = np.array([col[s] for s in f0.index]), f0["at"].to_numpy()
    for f, have in (("close", q.close), ("open", q.open)):
        want = bars[f].reindex(f0.index).to_numpy()
        must(bool(np.all(np.abs(have[i + 1, j] - want) <= 1e-6 * np.maximum(np.abs(want), 1e-12) + 1e-12)), f"0번 묶음 보정 종목 {len(f0)}개의 막대 {f}가 고친 crsp.py의 값과 같음", log)
    long = adj[adj["date"].notna() & adj["symbol"].isin(f0.index)]
    a, b = p.dates.get_indexer(long["date"]), long["symbol"].map(col).to_numpy()
    have, want = q.close[a, b].astype("float64"), long["close"].to_numpy()
    both = np.isfinite(have) & np.isfinite(want)
    must(bool(both.all() and np.all(np.abs(have / want - 1) <= 1e-5)), f"같은 종목의 그 전 종가 {len(long):,}칸도 같음 (가장 큰 비율 차이 {np.abs(have / want - 1).max():.1e})", log)
    log(f"6. 보정을 끄면 저장된 C-10과 같은가 [{time.time() - t0:.0f}s]")
    old, money = Stored(stored), ec.money_of(panel, p)
    tr = build(p, money, False, {})
    same_entries(tr.d, old, tr.entry, log)
    must(bool(equal(tr.net.astype("float32"), old.net).all()), f"거래별 손익 {old.net.size:,}칸이 비트 단위로 같음", log)
    must(bool((tr.end == old.end).all()), "종료 종류가 모두 같음", log)
    for name, rule in ss.RULES.items():
        day = ss.trigger(tr, *rule)[0]
        must(all(bool((ss.plan_of(day, H) == old.plan[H, name]).all()) for H in ss.HS), f"{name}: 매도 예정일이 모두 같음", log)
    log(f"검산 모두 통과 [{time.time() - t0:.0f}s, {a8.peak_mb() or 0:,.0f} MB]")


# --------------------------------------------------------------------------- run

def simple(net: np.ndarray, w: np.ndarray, hold: np.ndarray, top: np.ndarray, low: np.ndarray, plan: np.ndarray) -> dict:
    """The statistics of one group and method that need no placebo; the same function for the stored and the new trades."""
    up = net > 0
    s = lambda x: float((w * x).sum())
    order = np.argsort(net, kind="stable")
    worst = order[np.cumsum(w[order]) / w.sum() <= ss.TAIL + 1e-12]
    q = dict(zip(("p5", "p25", "median", "p75", "p95"), ss.quantiles(net, w)))
    return {"mean": s(net) / w.sum(), **q, "win": s(up) / w.sum(), "payoff": (s(net * up) / s(up)) / (s(-net * ~up) / s(~up)), "factor": s(net * up) / s(-net * ~up),
            "le_20": s(net <= ss.BIG_LOSS) / w.sum(), "le_50": s(net <= DEEP) / w.sum(), "ge_50": s(net >= ss.BIG_WIN) / w.sum(), "worst5_mean": float((w[worst] * net[worst]).sum() / w[worst].sum()),
            "winners_kept": s(net * top) / s(hold * top), "loss_cut": 1 - s(net * low) / s(hold * low)}


def before_after(old: Stored, books: dict, side: dict) -> pd.DataFrame:
    rows, w = [], old.d["w"].to_numpy()
    n = np.arange(len(w))
    nets = {"before": old.net.astype("float64")} | {k: b.tr.net for k, b in books.items()}
    for g, m in side.items():
        for H in ss.HS:
            ends = {k: ss.extremes(x[m, H], w[m]) for k, x in nets.items()}
            for name in [f"F {h}일" for h in ss.FIXED if h <= H] + list(ss.RULES):
                plan = old.plan[H, name]
                for k, x in nets.items():
                    r = simple(x[n, plan][m], w[m], x[m, H], *ends[k], plan[m])
                    first = simple(x[n, plan][m], w[m], x[m, H], *ends["before"], plan[m])
                    rows.append({"group": g, "H": H, "method": name, "state": k, **r, "winners_kept_first_list": first["winners_kept"], "loss_cut_first_list": first["loss_cut"],
                                 "winners_changed": int((ends[k][0] & ~ends["before"][0]).sum()), "losers_changed": int((ends[k][1] & ~ends["before"][1]).sum())})
    return pd.DataFrame(rows)


def by_end(old: Stored, books: dict, side: dict, table: pd.DataFrame, symbols: np.ndarray) -> pd.DataFrame:
    """Trades held into the end of their series, by kind of delisting, and how much of the change of the mean each kind made."""
    t = table.set_index("symbol")
    s = pd.Index(symbols[old.d["col"].to_numpy()])
    how, why = t["how"].reindex(s).fillna("no code").to_numpy(), t["why"].reindex(s).fillna("").to_numpy()
    kind = np.where(how == "no code", "원본에 코드 없음", np.where(how == "none", np.char.add("미보정: ", why.astype(str)), (t["code"].reindex(s) // 100).map(CLASS).fillna("").to_numpy().astype(str)))
    w, n, rows = old.d["w"].to_numpy(), np.arange(len(old.d)), []
    was_right = how == "normal"
    for g, m in side.items():
        for H in ss.HS:
            for name in [f"F {h}일" for h in ss.FIXED if h <= H] + list(ss.RULES):
                plan = old.plan[H, name]
                gone = m & (old.end[n, plan] >= ss.DELISTED)
                for k in np.unique(kind[gone]):
                    x = gone & (kind == k)
                    a, b, c = old.net[n, plan][x].astype("float64"), books["main"].tr.net[n, plan][x], books["low"].tr.net[n, plan][x]
                    rows.append({"group": g, "H": H, "method": name, "kind": k, "n": int(x.sum()), "already_right": int((x & was_right).sum()), "mean_before": np.average(a, weights=w[x]), "mean_main": np.average(b, weights=w[x]), "mean_low": np.average(c, weights=w[x]),
                                 "moves_mean_main": (w[x] * (b - a)).sum() / w[m].sum(), "moves_mean_low": (w[x] * (c - a)).sum() / w[m].sum(), "assumed_30": int((x & t["bad"].reindex(s).fillna(False).to_numpy(bool) & np.isin(how, ["normal", "replace", "add"])).sum())})
    return pd.DataFrame(rows)


def run(panel: Path, eligible: Path, stored: Path, work: Path, out: Path, code: str, log=print) -> None:
    t0 = time.time()
    public, private = out / "public", out / "private"
    if (public / "before_after.csv").exists():
        raise Stop(f"이미 실행한 결과가 있습니다: {public}")
    say = lambda what: log(f"[{time.time() - t0:5.0f}초] {what} ({a8.peak_mb() or 0:,.0f} MB)")
    table, old, p = pd.read_parquet(work / "table.parquet"), Stored(stored), load(panel, eligible)
    money, books, cache, n = ec.money_of(panel, p), {}, {}, np.arange(len(old.d))
    say("자료 읽기")
    for scenario in ("main", "low"):
        q = corrected(p, table, scenario)
        book, funnel = build(q, money, True, cache)
        same_entries(book.tr.d, old, book.tr.entry, lambda m: None)
        for key, plan in old.plan.items():
            if not (book.plan[key] == plan).all():
                raise Stop(f"매도 예정일이 저장된 것과 다름: {key}")
        kept = old.end < ss.DELISTED
        if not equal(book.tr.net.astype("float32"), old.net)[kept].all() or (book.tr.end[kept] != old.end[kept]).any():
            raise Stop("상장폐지 전에 팔린 거래의 손익이 달라짐")
        if (book.tr.end[~kept] < ss.DELISTED).any():
            raise Stop("끝까지 팔지 못한 거래가 정상 체결로 바뀜")
        books[scenario] = book
        say(f"{scenario}: 진입 · 예정일 · 먼저 판 거래의 손익이 모두 같음, 매도 방식과 대조군 계산")
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)
    side = books["main"].side
    save = lambda x, name: x.to_csv(public / f"{name}.csv", index=False, float_format="%.6g")
    for k, b in books.items():
        for name, x in ss.tables(b).items():
            save(x, f"{k}_{name}")
        np.savez_compressed(private / f"paid_{k}.npz", net=b.tr.net.astype("float32"), end=b.tr.end)
        rows = []                                            # the look 'without unfilled entries' on the first run's list
        for g, m in side.items():
            keep = m & ~(old.end[:, 1:] == ss.UNFILLED).any(axis=1)
            rows += [{"group": g, "H": H, "method": r, "n": int(keep.sum())} | ss.compare(b, keep, H, r) for H in ss.HS for r in ss.RULES]
        save(pd.DataFrame(rows), f"{k}_first_filled_list")
    save(before_after(old, books, side), "before_after")
    save(by_end(old, books, side, table, p.symbols), "by_end")
    rows = []
    for g, m in side.items():
        for H in ss.HS:
            for name in [f"F {h}일" for h in ss.FIXED if h <= H] + list(ss.RULES):
                plan = old.plan[H, name]
                r = {"group": g, "H": H, "method": name, "n": int(m.sum())}
                for k, e in {"before": old.end, "main": books["main"].tr.end}.items():
                    r |= {f"{k}_delisted": int((e[n, plan][m] == ss.DELISTED).sum()), f"{k}_unfilled": int((e[n, plan][m] == ss.UNFILLED).sum())}
                r |= {f"net_changed_{k}": int((np.abs(b.tr.net[n, plan] - old.net[n, plan])[m] > 1e-6).sum()) for k, b in books.items()}
                rows.append(r)
    save(pd.DataFrame(rows), "ends")
    funnel.to_csv(public / "funnel.csv", index=False)
    (public / "meta.json").write_text(json.dumps({"task": "C-11", "source": "CRSP panel_daily3000, corrected delisting bars", "sample": "group 0 of 10", "code": code, "scenarios": {"main": "DLRET as in the source", "low": "-30% for performance delistings with DLRET exactly 0"}, "entries": {g: int(m.sum()) for g, m in side.items()}, "from": bm.START, "to": bm.END,
                                                  "seconds": round(time.time() - t0, 1), "peak_memory_mb": a8.peak_mb(), "seed": ss.SEED, "holdout_2024_used": False, "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z")}, ensure_ascii=False, indent=2), encoding="utf-8")
    say(f"끝: {public}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="상장폐지를 바로잡은 C-10 (C-11)")
    ap.add_argument("what", choices=("checks", "run"))
    for k in ("panel", "eligible", "stored", "work"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--code", default="")
    a = ap.parse_args(argv)
    if a.what == "checks":
        checks(a.panel, a.eligible, a.stored, a.work)
    else:
        run(a.panel, a.eligible, a.stored, a.work, a.out, a.code)


if __name__ == "__main__":
    main()
