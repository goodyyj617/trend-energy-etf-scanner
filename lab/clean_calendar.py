"""거래소가 쉰 날의 줄을 CRSP 패널에서 빼고, 거래대금을 계산할 수 없는 종목을 적격에서 뺀다 (G140). The panel files are only read.

The built panel has rows for four days on which the exchange was closed (1992-10-24, 1996-02-19, 2001-09-11, 2012-10-29).
Nearly every name is empty there, so a 21-row mean of the dollar volume does not exist for the next 20 rows, and
`mean < limit` is False for a missing mean: the old rule let every name pass. The same rows cancelled orders of the evening
before, shortened every window that spans them by one session, and hold a few corrected delisting bars.

    python -m lab.clean_calendar count --panel DIR --stored FILE --fix FILE --c12 FILE --out DIR --code HASH

count: how many of the C-12 candidates are touched. Counts only, no account and no return is calculated.

Order of repair: correct the delisting bars on the panel's own rows first (lab/delist_fix.patch works with row numbers), then
`without_closed_days`, which moves a bar that stands on a closed day to the next session before the row goes.
"""
from __future__ import annotations

import argparse
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import bigmove_study as bm

CLOSED_FILE = Path(__file__).with_name("nyse_closed.csv")          # weekdays 1991–2023 without a session (pandas_market_calendars, NYSE)
NEVER = 10 ** 6
LIMIT = 1e6                                                        # dollars a day
YEAR, MONTH = 252, 21


# --------------------------------------------------------------------------- the calendar

def closed_weekdays() -> pd.DatetimeIndex:
    return pd.DatetimeIndex(pd.read_csv(CLOSED_FILE)["closed_weekday"])


def sessions_of(dates: pd.DatetimeIndex) -> np.ndarray:
    """True where the exchange was open."""
    return np.asarray((dates.dayofweek < 5) & ~dates.isin(closed_weekdays()))


def compare(dates: pd.DatetimeIndex) -> dict:
    """Every row of the data against the calendar of the exchange, both ways."""
    keep = sessions_of(dates)
    every = pd.bdate_range(dates[0], dates[-1]).difference(closed_weekdays())
    return {"rows": len(dates), "sessions": len(every), "closed_days_in_the_data": [str(d.date()) for d in dates[~keep]],
            "sessions_missing_in_the_data": [str(d.date()) for d in every.difference(dates)], "duplicates": int(dates.duplicated().sum())}


def next_kept(keep: np.ndarray) -> np.ndarray:
    """Row -> number of the first kept row at or after it, counted among the kept rows (len = none)."""
    return np.cumsum(keep) - keep


def without_closed_days(dates: pd.DatetimeIndex, prices: dict, volume: np.ndarray, others: dict | None = None, event: np.ndarray | None = None) -> tuple:
    """(dates, prices, volume, others, event, what was done). prices = {field: rows x names} and must hold 'close'.

    A value on a closed day is either the last bar of its series (a delisting bar: it moves to the next session, with volume 0) or a
    repeated quote of a series that goes on (it goes with the row). `event` = row of the corrected delisting bar, NEVER = none."""
    keep, close = sessions_of(dates), prices["close"]
    prices, volume = {k: v.copy() for k, v in prices.items()}, volume.copy()
    done = {"moved": 0, "repeats_dropped": 0, "per_day": {}}
    for g in np.flatnonzero(~keep):
        names = np.flatnonzero(np.isfinite(close[g]))
        if (volume[g, names] > 0).any():
            raise AssertionError(f"휴장일에 거래량이 있음: {dates[g].date()}")
        after = np.isfinite(close[g + 1:][:, names]).any(axis=0)
        stay = names[~after]
        if len(stay):
            to = g + 1 + int(np.argmax(keep[g + 1:]))
            for v in prices.values():
                v[to, stay] = v[g, stay]
            volume[to, stay] = 0
        done["moved"] += len(stay)
        done["repeats_dropped"] += int(after.sum())
        done["per_day"][str(dates[g].date())] = {"last_bars_moved": len(stay), "repeated_quotes_dropped": int(after.sum())}
    if event is not None:
        e = event.copy()
        has = e < NEVER
        if (~keep[e[has]]).any():
            done["events_on_closed_days"] = int((~keep[e[has]]).sum())
        e[has] = next_kept(keep)[e[has]]
        event = e
    return dates[keep], {k: v[keep] for k, v in prices.items()}, volume[keep], {k: v[keep] for k, v in (others or {}).items()}, event, done


# --------------------------------------------------------------------------- eligible names

def enough_volume(money: pd.DataFrame, strict: bool) -> np.ndarray:
    """21-session mean dollar volume of at least $1M. strict: a mean that cannot be calculated does not pass; the old rule let it pass."""
    mean = money.rolling(MONTH, min_periods=MONTH).mean()
    return (mean >= LIMIT).to_numpy() if strict else ~(mean < LIMIT).to_numpy()


def eligibility(panel: Path, group: int, rules: dict, top: int = 3000, chunk: int = 400) -> dict:
    """{name of the rule: (dates, dates x names of the group, 21-session mean dollar volume or None)}. rules = {name: (drop closed days, strict)}.
    Old rule (False, False) = 'known pool' of capital_study.eligibility: top 3,000 of the day, 90% of a year of closes, price >= $5,
    dollar volume, and not among the 20% least liquid of the names that were in the top 3,000 up to that day."""
    names = bm.columns_of(panel / "close.parquet")
    dates = bm.read_wide(panel / "close.parquet", [bm.BENCHMARK]).index
    mine = np.array([s != bm.BENCHMARK and bm.group_of(s) == group for s in names])
    rows = {k: sessions_of(dates) if drop else np.ones(len(dates), bool) for k, (drop, _) in rules.items()}
    keep = {k: np.zeros((r.sum(), int(mine.sum())), bool) for k, r in rows.items()}
    money_of = {k: np.empty((r.sum(), int(mine.sum())), "float32") if rules[k][1] else None for k, r in rows.items()}
    since = {k: np.full(len(names), NEVER) for k in rules}
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        thin = {k: np.memmap(Path(tmp) / f"{n}.dat", "float64", "w+", shape=(r.sum(), len(names))) for n, (k, r) in enumerate(rows.items())}
        for a in range(0, len(names), chunk):
            part = names[a:a + chunk]
            whole = {f: bm.read_wide(panel / f"{f}.parquet", part)[part] for f in ("close", "extra_raw_close", "extra_raw_volume", "extra_cap_rank")}
            m, at = mine[a:a + chunk], np.cumsum(mine)[a:a + chunk] - 1
            for k, (_, strict) in rules.items():
                close, raw, volume, rank = (x[rows[k]] for x in whole.values())
                listed = close.notna()
                money = (raw * volume).fillna(0.0).where(listed)
                ok = (listed.astype(float).rolling(YEAR, min_periods=1).sum() >= YEAR * .9).to_numpy() & ~(raw.ffill().where(listed) < 5).to_numpy() & enough_volume(money, strict)
                thin[k][:, a:a + chunk] = (close.pct_change(fill_method=None).abs() / money.replace(0, np.nan)).rolling(63, min_periods=31).mean().to_numpy("float64")
                member = ((rank <= top) & listed).to_numpy()
                since[k][a:a + chunk] = np.where(member.any(axis=0), member.argmax(axis=0), NEVER)
                keep[k][:, at[m]] = (member & ok)[:, m]
                if strict:
                    money_of[k][:, at[m]] = money.rolling(MONTH, min_periods=MONTH).mean().to_numpy("float32")[:, m]
        for k in rules:
            for a in range(0, len(keep[k]), 400):
                block = pd.DataFrame(np.array(thin[k][a:a + 400]))
                known = since[k][None, :] <= np.arange(a, a + len(block))[:, None]
                keep[k][a:a + 400] &= ~(block.where(known).rank(axis=1, pct=True) > .8).to_numpy()[:, mine]
        del thin
    symbols = np.array([s for s, m in zip(names, mine) if m])
    return {k: (dates[rows[k]], pd.DataFrame(keep[k], dates[rows[k]], symbols), money_of[k]) for k in rules}


# --------------------------------------------------------------------------- the group, repaired

class Board:
    """What the signals and features read (the fields of edge_study.Board without its tables of outcomes)."""

    def __init__(self, p: bm.Prices):
        self.p, self.T = p, len(p.dates)
        self.vol, self.fifth = bm.volatility(p)
        self.c = pd.DataFrame(p.close).ffill().to_numpy("float32")
        self.normal = np.isfinite(p.open) & (p.open > 0) & (p.volume > 0)
        self.start = int(np.searchsorted(p.dates, pd.Timestamp(bm.START)))
        self.signal = p.eligible & (self.fifth > 0)
        self.signal[:self.start] = False
        self.year = np.asarray(p.dates.year)


class Group:
    """Prices of one group with corrected delisting bars, on the rows of the panel or (clean) on real sessions."""

    def __init__(self, panel: Path, stored: Path, fix: Path, clean: bool, eligible: pd.DataFrame):
        from . import capital_study as cs
        from . import sell_fix_study as fx
        table = pd.read_parquet(fix)
        p = fx.corrected(fx.load(panel, stored), table, "standard")
        normal = np.isfinite(p.open) & (p.open > 0) & (p.volume > 0)
        event = cs.events(p, normal, table)
        self.moved = {}
        if clean:
            before = {j: float(p.close[e, j]) for j, e in enumerate(event) if e < NEVER}
            dates, prices, volume, others, event, self.moved = without_closed_days(p.dates, {"open": p.open, "close": p.close}, p.volume, {"rank": p.cap_rank, "spy": p.spy}, event)
            p = bm.Prices(dates, p.symbols, prices["open"], prices["close"], volume, p.eligible, {}, others["spy"], cap_rank=others["rank"], merged=p.merged)
            check_events(p, event, before)
        p.eligible = eligible.reindex(index=p.dates, columns=p.symbols).to_numpy(bool)
        self.p, self.event = p, event


def check_events(p: bm.Prices, event: np.ndarray, before: dict) -> None:
    """Every corrected delisting bar is still there with its price, is the last value of its series, and nobody could trade on it."""
    normal = np.isfinite(p.open) & (p.open > 0) & (p.volume > 0)
    for j, price in before.items():
        e = event[j]
        if e >= len(p.dates) or p.close[e, j] != np.float32(price) or np.isfinite(p.close[e + 1:, j]).any() or normal[e:, j].any():
            raise AssertionError("상장폐지 막대가 옮기면서 바뀌거나 사라짐")
    if not np.isfinite(p.spy[np.isfinite(p.spy).argmax():]).all():
        raise AssertionError("SPY 값이 없는 날이 남아 있음")


# --------------------------------------------------------------------------- count

def crossings_of(p: bm.Prices) -> tuple[pd.DataFrame, np.ndarray]:
    """Signals of C-12: (one row per first crossing of +50%, days with a normal open)."""
    from . import capital_study as cs
    b = Board(p)
    s0, s1 = int(np.searchsorted(p.dates, pd.Timestamp(bm.START))), int(np.searchsorted(p.dates, pd.Timestamp(cs.END), side="right")) - 1
    return cs.strong(b, s0, s1)[0], b.normal


def classify(old: pd.DataFrame, new: pd.DataFrame, dates_old: pd.DatetimeIndex, dates_new: pd.DatetimeIndex, money: np.ndarray, normal_new: np.ndarray, reps: int = 200) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """(counts, overlap of the reasons, per closed day). money: the mean of 21 real sessions, clean rows."""
    from . import capital_study as cs
    keep = sessions_of(dates_old)
    closed = np.flatnonzero(~keep)
    t, col = old["t"].to_numpy(), old["col"].to_numpy()
    day = next_kept(keep)[t]
    since = np.array([min([x - g for g in closed if g <= x], default=NEVER) for x in t])
    mean = money[day, col]
    f = pd.DataFrame({"low": (mean < LIMIT), "unknown": ~np.isfinite(mean), "after": since <= MONTH - 1, "cancelled": np.isin(t + 1, closed)})
    f["wrong"] = f["low"] | f["unknown"]
    f["wrong_holiday"], f["wrong_own"] = f["wrong"] & f["after"], f["wrong"] & ~f["after"]
    f["could_be_bought"] = f["cancelled"] & normal_new[np.minimum(day + 1, len(normal_new) - 1), col]
    a, b = pd.MultiIndex.from_arrays([dates_old[t], col]), pd.MultiIndex.from_arrays([dates_new[new["t"].to_numpy()], new["col"].to_numpy()])
    f["gone"], fresh = ~a.isin(b), ~b.isin(a)
    seen = cs.Chance(len(old), reps).seen(.5)
    f["touched"] = f["wrong"] | f["cancelled"] | f["gone"]
    n = len(old)
    lines = [("기존 후보 (C-12)", np.ones(n, bool)), ("거래대금 조건을 잘못 통과", f["wrong"]), ("  휴장일 줄 때문", f["wrong_holiday"]), ("  그 종목의 가격이 빈 날 때문", f["wrong_own"]), ("    실제 21거래일 평균이 100만 달러 미만", f["low"]), ("    실제 21거래일로도 평균을 계산할 수 없음", f["unknown"]),
             ("휴장일 전날의 신호라 잘못 취소됨", f["cancelled"]), ("  다음 실제 거래일에는 살 수 있었음", f["could_be_bought"]), ("고치면 없어지는 후보", f["gone"]), ("  잘못 통과했던 것", f["gone"] & f["wrong"]), ("  날짜가 하루 밀리거나 간격 · 순위가 바뀐 것", f["gone"] & ~f["wrong"]), ("위 가운데 하나라도 해당", f["touched"])]
    rows = []
    for what, m in lines:
        s = seen[:, np.asarray(m)].sum(axis=1)
        rows.append({"what": what, "candidates": int(np.sum(m)), "share": float(np.mean(m)), "orders_at_most_mean": s.mean(), "orders_at_most_min": int(s.min()), "orders_at_most_max": int(s.max())})
    rows += [{"what": "고치면 새로 생기는 후보", "candidates": int(fresh.sum()), "share": fresh.sum() / n}, {"what": "고친 뒤의 후보", "candidates": len(new), "share": len(new) / n}]
    cross = f.groupby(["wrong", "cancelled", "gone"]).size().rename("candidates").reset_index()
    per = []
    for g in closed:
        near = (t > g) & (t <= g + MONTH - 1)
        per.append({"closed_day": str(dates_old[g].date()), "first_day": str(dates_old[min(g + 1, len(keep) - 1)].date()), "last_day": str(dates_old[min(g + MONTH - 1, len(keep) - 1)].date()), "candidates_in_the_20_days": int(near.sum()), "wrong": int((f["wrong"].to_numpy() & near).sum()), "cancelled": int((t == g - 1).sum())})
    return pd.DataFrame(rows), cross, pd.DataFrame(per)


def count(panel: Path, stored: Path, fix: Path, c12: Path, out: Path, code: str, log=print) -> None:
    from . import asym_study as a8
    t0 = time.time()
    say = lambda what: log(f"[{time.time() - t0:5.0f}초, {a8.peak_mb() or 0:,.0f} MB] {what}")
    dates = bm.read_wide(panel / "close.parquet", [bm.BENCHMARK]).index
    found = compare(dates)
    say(f"달력: {found}")
    if found["sessions_missing_in_the_data"] or found["duplicates"]:
        raise SystemExit("거래일이 빠졌거나 겹침: 중단")
    lists = eligibility(panel, 0, {"old": (False, False), "holidays only": (True, False), "new": (True, True)})
    cells = {k: int(v[1].to_numpy()[int(np.searchsorted(v[0], pd.Timestamp(bm.START))):].sum()) for k, v in lists.items()}
    say(f"적격 칸: {cells}")
    before = Group(panel, stored, fix, False, lists["old"][1])
    old, _ = crossings_of(before.p)
    then = pd.read_parquet(c12, columns=["t", "symbol"])
    mine = pd.DataFrame({"t": old["t"].to_numpy(), "symbol": before.p.symbols[old["col"].to_numpy()]})
    if len(then) != len(mine) or not (then["t"].to_numpy() == mine["t"].to_numpy()).all() or not (then["symbol"].astype(str).to_numpy() == mine["symbol"].astype(str).to_numpy()).all():
        raise SystemExit(f"C-12의 후보가 재현되지 않음: {len(mine)} 대 {len(then)}")
    say(f"C-12의 후보 {len(mine):,}건을 그대로 재현")
    del before
    after = Group(panel, stored, fix, True, lists["new"][1])
    say(f"휴장일 줄: {after.moved}")
    new, normal = crossings_of(after.p)
    middle = after.p
    middle.eligible = lists["holidays only"][1].reindex(index=middle.dates, columns=middle.symbols).to_numpy(bool)
    half, _ = crossings_of(middle)
    counts, cross, per = classify(old, new, dates, after.p.dates, lists["new"][2], normal)
    steps = pd.DataFrame([{"what": k, "eligible_cells_1994_on": cells[c], "candidates": n} for k, c, n in (("예전 규칙", "old", len(old)), ("휴장일 줄만 뺌", "holidays only", len(half)), ("휴장일 줄을 빼고, 계산할 수 없으면 제외", "new", len(new)))])
    public = out / "public" / "g140"
    public.mkdir(parents=True, exist_ok=True)
    for k, x in {"counts": counts, "overlap": cross, "closed_days": per, "steps": steps}.items():
        x.to_csv(public / f"{k}.csv", index=False, float_format="%.6g")
    meta = {"task": "G140", "code": code, "calendar": found, "delisting_bars": after.moved, "group": 0, "seconds": round(time.time() - t0, 1), "peak_memory_mb": a8.peak_mb(), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "accounts_run": False}
    (public / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (public / "DONE").write_text(meta["finished"] + "\n", encoding="utf-8")
    say(f"끝: {public}\n{counts.to_string(index=False)}\n{cross.to_string(index=False)}\n{per.to_string(index=False)}\n{steps.to_string(index=False)}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="휴장일 줄과 거래대금 조건 (G140)")
    ap.add_argument("what", choices=("count",))
    for k in ("panel", "stored", "fix", "c12", "out"):
        ap.add_argument(f"--{k}", type=Path, required=True)
    ap.add_argument("--code", default="")
    a = ap.parse_args(argv)
    count(a.panel, a.stored, a.fix, a.c12, a.out, a.code)


if __name__ == "__main__":
    main()
