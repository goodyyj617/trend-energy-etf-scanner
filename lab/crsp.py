"""CRSP daily stock file -> lab Panel with a point-in-time universe (DECISIONS 70).

Input: the user's CRSP export, one parquet (or csv) per 5-year block, columns as in the CRSP
daily stock file (PERMNO, date, SHRCD, EXCHCD, TICKER, PRC, VOL, RET, SHROUT, CFACPR, CFACSHR,
OPENPRC, BIDLO, ASKHI, DLSTCD, DLRET). The data is licensed: it is read where the user keeps
it and the built panel is written next to it or under lab_data/, never into the repository.

Universe: common stocks (SHRCD 10, 11) on NYSE, AMEX and Nasdaq (EXCHCD 1, 2, 3). At each
year-end the TOP_N by market value (|PRC| x SHROUT) are the entry candidates of the following
year ("eligible"). A stock that drops out may still be held until its exit rule fires.

Prices: total-return adjusted like yfinance's Adj Close. The chain prod(1 + RET) is anchored so
that the last price equals |PRC| / CFACPR; open, high and low are scaled by the same factor.
Volume is VOL x CFACPR so that close x volume stays the day's dollar volume. Days without a
trade (PRC < 0, a bid/ask midpoint) get high = low = close.

Raw prices (DECISIONS 98): extra_raw_close / extra_raw_volume beside the panel hold the day's CRSP
|PRC| (a bid/ask midpoint on a day without a trade) and VOL on the panel's dates and symbols
(build_raw). The adjusted close is anchored at the panel's last date, so a price floor or a dollar
volume on it depends on later splits and dividends; on the "raw" basis the hygiene screens and the
engine's min_price / min_dollar_volume read the raw series instead (lab/data.level_close,
level_dollar_volume). load_panel(basis=...) chooses: "adjusted" never loads them (the definitions
of Stages C-Q), "raw" loads them when they exist. The default is DEFAULT_BASIS ("raw" since
Stage R; a panel folder without the raw files still loads as before), which the environment variable
LAB_PRICE_BASIS (e.g. "adjusted" to rebuild a Stage C-Q table) overrides for any runner and its
worker processes. Runners that read a stored eligible_daily.parquet or stored signal tables keep the
basis those files were made on.

Delisting: on the trading day after a stock's last CRSP row with a delisting code, one
synthetic bar is added at last close x (1 + DLRET), so the engine's forced "delist" exit sells
at that price. A missing DLRET is -30% for performance delistings (codes 500, 520-584,
Shumway 1997) and 0 otherwise. The last two bars are never entry candidates. Empty rows after the
delisting row are dropped first (drop_empty_tail, G137); panels built before 2026-12-24 miss most
delisting returns and codes (lab/delist_fix.py corrects them). The user's parquet files hold 0 where
the csv has no DLRET (letters and blanks were filled when they were converted), so the -30% rule never fires
on them: take the 'standard' prices of lab/delist_fix.py, which read from the csv which zeros are real.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .data import BASES, BENCHMARK, FIELDS, RAW_CLOSE, RAW_VOLUME, Panel

SPY_PERMNO = "84398"
COMMON_SHRCD = {"10", "11"}
EXCHANGES = {"1", "2", "3"}
COLUMNS = ["PERMNO", "date", "SHRCD", "EXCHCD", "TICKER", "SICCD", "PRC", "VOL", "RET", "RETX", "SHROUT", "CFACPR",
           "OPENPRC", "BIDLO", "ASKHI", "DLSTCD", "DLRET"]
EXTRA = ("cap", "dividend")  # per-symbol series beyond OHLCV: market value ($M) and daily dividend yield
TOP_N = 1000
DAILY_CAP_WINDOW = 21  # sessions of market value averaged for the daily universe (DECISIONS 81)
RAW_EXTRA = (RAW_CLOSE, RAW_VOLUME)
# raw since Stage R (DECISIONS 98): the corrected definition. LAB_PRICE_BASIS=adjusted reproduces Stages C-Q.
DEFAULT_BASIS = os.environ.get("LAB_PRICE_BASIS", "raw")


def source_files(src: Path) -> list[Path]:
    files = sorted(src.glob("CRSP_*.parquet"))
    if not files:
        files = sorted(src.glob("CRSP_*.csv"))
    if not files:
        raise FileNotFoundError(f"CRSP_*.parquet 또는 CRSP_*.csv 파일이 없습니다: {src}")
    return files


def read_block(path: Path, permnos: set[str] | None = None, columns: list[str] = COLUMNS) -> pd.DataFrame:
    """One 5-year file, common stocks on the three exchanges plus SPY, optionally only `permnos`."""
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        have = set(pq.ParquetFile(path).schema_arrow.names)
        df = pq.read_table(path, columns=[c for c in columns if c in have]).to_pandas()
    else:
        df = pd.read_csv(path, usecols=columns, dtype={"PERMNO": str, "SHRCD": str, "EXCHCD": str, "TICKER": str},
                         na_values=["", "A", "B", "C", "P", "S", "T"], low_memory=False)
    for c in ("PERMNO", "SHRCD", "EXCHCD"):
        df[c] = df[c].astype(str).str.replace(r"\.0$", "", regex=True)
    keep = (df["SHRCD"].isin(COMMON_SHRCD) & df["EXCHCD"].isin(EXCHANGES)) | (df["PERMNO"] == SPY_PERMNO)
    if permnos is not None:
        keep &= df["PERMNO"].isin(permnos)
    df = df.loc[keep, [c for c in columns if c in df.columns]].copy()
    df["date"] = pd.to_datetime(df["date"])
    for c in ("PRC", "VOL", "RET", "RETX", "SHROUT", "CFACPR", "OPENPRC", "BIDLO", "ASKHI", "DLSTCD", "DLRET"):
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float64")
    return df


def year_end_caps(files: list[Path]) -> pd.DataFrame:
    """Market value (|PRC| x SHROUT, $ thousands) of every common stock at each year-end."""
    parts = []
    for f in files:
        df = read_block(f, columns=["PERMNO", "date", "SHRCD", "EXCHCD", "PRC", "SHROUT"])
        df = df[df["PERMNO"] != SPY_PERMNO]
        df["year"] = df["date"].dt.year
        last = df.sort_values("date").groupby(["PERMNO", "year"], sort=False).tail(1)
        last = last[last["date"].dt.month == 12]  # must still be listed in December
        last["cap"] = last["PRC"].abs() * last["SHROUT"]
        parts.append(last[["PERMNO", "year", "cap"]])
    return pd.concat(parts, ignore_index=True).dropna()


def membership(caps: pd.DataFrame, top_n: int) -> dict[int, list[str]]:
    """{year: PERMNOs eligible to be bought during that year} = top_n of the previous year-end."""
    out = {}
    for year, g in caps.groupby("year"):
        out[int(year) + 1] = g.nlargest(top_n, "cap")["PERMNO"].tolist()
    return out


def drop_empty_tail(df: pd.DataFrame) -> pd.DataFrame:
    """Without the rows after a name's delisting row (DLSTCD >= 200) when none of them has a price (G137): the export puts an
    empty row there, and the code and DLRET were read from the last row only. Names that trade again keep every row."""
    coded = df["date"].where(df["DLSTCD"] >= 200).groupby(df["PERMNO"]).transform("max")
    after = df["date"] > coded                                 # False where a name has no code
    again = (after & df["PRC"].notna()).groupby(df["PERMNO"]).transform("any")
    return df[~after | again]


def adjust(df: pd.DataFrame) -> pd.DataFrame:
    """Total-return adjusted OHLCV per PERMNO (long form) plus the delisting bar."""
    df = drop_empty_tail(df).sort_values(["PERMNO", "date"]).reset_index(drop=True)
    price = df["PRC"].abs()
    split_close = price / df["CFACPR"]
    ret = df["RET"].fillna(0.0)
    chain = (1.0 + ret).groupby(df["PERMNO"]).cumprod()
    last_chain = chain.groupby(df["PERMNO"]).transform("last")
    last_split = split_close.groupby(df["PERMNO"]).transform("last")
    adj_close = chain / last_chain * last_split
    factor = adj_close / split_close
    traded = df["PRC"] > 0
    out = pd.DataFrame({
        "symbol": df["PERMNO"], "date": df["date"],
        "close": adj_close,
        "open": (df["OPENPRC"] / df["CFACPR"] * factor).where(traded),
        "high": (df["ASKHI"] / df["CFACPR"] * factor).where(traded, adj_close),
        "low": (df["BIDLO"] / df["CFACPR"] * factor).where(traded, adj_close),
        "volume": (df["VOL"] * df["CFACPR"]).fillna(0.0),
        "cap": price * df["SHROUT"] / 1000.0,  # SHROUT is in thousands -> $M
        # RET includes distributions, RETX does not: the difference is the day's dividend yield
        "dividend": (df["RET"] - df["RETX"]).fillna(0.0).clip(lower=0.0) if "RETX" in df else 0.0,
    })
    out["open"] = out["open"].fillna(out["close"].where(~traded))  # untraded day: open = midpoint
    # delisting bar
    last_rows = df.groupby("PERMNO").tail(1)
    delisted = last_rows[last_rows["DLSTCD"].notna() & (last_rows["DLSTCD"] >= 200)]
    if len(delisted):
        code = delisted["DLSTCD"]
        perf = (code == 500) | ((code >= 520) & (code <= 584))
        dlret = delisted["DLRET"].where(delisted["DLRET"].notna(), np.where(perf, -0.30, 0.0))
        px = out.loc[delisted.index, "close"].to_numpy() * (1.0 + dlret.to_numpy())
        bars = pd.DataFrame({"symbol": delisted["PERMNO"].to_numpy(), "date": pd.NaT, "close": px, "open": px,
                             "high": px, "low": px, "volume": 0.0, "cap": np.nan, "dividend": 0.0,
                             "_after": delisted["date"].to_numpy()})
        out = pd.concat([out, bars], ignore_index=True)
    return out


def daily_caps(files: list[Path], years: tuple[int, int] | None = None) -> pd.DataFrame:
    """Market value (|PRC| x SHROUT, $M) of every common stock on every trading day (dates x PERMNO)."""
    parts = []
    for f in files:
        df = read_block(f, columns=["PERMNO", "date", "SHRCD", "EXCHCD", "PRC", "SHROUT"])
        df = df[df["PERMNO"] != SPY_PERMNO]
        if years:
            df = df[(df["date"].dt.year >= years[0] - 1) & (df["date"].dt.year <= years[1])]
        df["cap"] = (df["PRC"].abs() * df["SHROUT"] / 1000.0).astype("float32")
        parts.append(df[["date", "PERMNO", "cap"]])
    long = pd.concat(parts, ignore_index=True).dropna()
    long = long.drop_duplicates(["date", "PERMNO"], keep="last")
    return long.pivot(index="date", columns="PERMNO", values="cap").sort_index()


def daily_membership(caps: pd.DataFrame, top_n: int, window: int = DAILY_CAP_WINDOW) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(member, rank): on each trading day t the top_n by the window-day average market value over
    days up to t (DECISIONS 81). The engine reads the mask on the signal day t and buys at the t+1
    open, so a purchase on day t+1 uses market values up to day t only. rank 1 = largest."""
    avg = caps.rolling(window, min_periods=window).mean()
    avg = avg.where(caps.notna())  # not listed today: not a member
    rank = avg.rank(axis=1, ascending=False, method="first")
    return (rank <= top_n), rank.astype("float32")


def build_panel(src: Path, top_n: int = TOP_N, years: tuple[int, int] | None = None,
                files: list[Path] | None = None, log=print, daily: bool = False) -> tuple[Panel, pd.DataFrame, dict]:
    """Build the point-in-time panel. Returns (panel without cash, info, meta).
    daily=False: members are the top_n of the previous year-end (DECISIONS 70).
    daily=True: members are the top_n of each day by the 21-day average market value (DECISIONS 81);
    the panel then also carries extra["cap_rank"]."""
    files = files or source_files(src)
    rank = None
    if daily:
        log(f"[1/3] 일별 시가총액 계산: 파일 {len(files)}개")
        caps = daily_caps(files, years)
        member, rank = daily_membership(caps, top_n)
        wanted = set(member.columns[member.any(axis=0).to_numpy()]) | {SPY_PERMNO}
        del caps
        log(f"[2/3] 가격 읽기: 누적 {len(wanted) - 1}개 종목 (일별 상위 {top_n})")
    else:
        log(f"[1/3] 연말 시가총액 계산: 파일 {len(files)}개")
        caps = year_end_caps(files)
        if years:
            caps = caps[(caps["year"] >= years[0] - 1) & (caps["year"] <= years[1])]
        members = membership(caps, top_n)
        wanted = {p for ps in members.values() for p in ps} | {SPY_PERMNO}
        log(f"[2/3] 가격 읽기: 누적 {len(wanted) - 1}개 종목 (연도별 상위 {top_n})")
    long = pd.concat([read_block(f, wanted) for f in files], ignore_index=True)
    if years:
        long = long[(long["date"].dt.year >= years[0]) & (long["date"].dt.year <= years[1])]
    long = drop_empty_tail(long)
    tickers = long.sort_values("date").groupby("PERMNO")["TICKER"].last()
    sic = (long.sort_values("date").groupby("PERMNO")["SICCD"].last() if "SICCD" in long
           else pd.Series(dtype=object))
    dl = long.sort_values("date").groupby("PERMNO").tail(1).set_index("PERMNO")["DLSTCD"]
    dl = dl.where(dl >= 200)  # 100 = still listed
    adj = adjust(long)
    calendar = pd.DatetimeIndex(sorted(adj["date"].dropna().unique()))
    bars = adj["date"].isna()
    if bars.any():  # place each delisting bar on the next calendar day
        pos = np.searchsorted(calendar.values, adj.loc[bars, "_after"].to_numpy(), side="right")
        ok = pos < len(calendar)
        adj.loc[bars[bars].index[ok], "date"] = calendar[pos[ok]]
        adj = adj[adj["date"].notna()]
    adj = adj.drop(columns="_after", errors="ignore")
    log("[3/3] 표 만들기")
    tables = {f: adj.pivot(index="date", columns="symbol", values=f).sort_index().astype("float32") for f in FIELDS}
    extra = {f: adj.pivot(index="date", columns="symbol", values=f).sort_index().astype("float32") for f in EXTRA}
    symbols = list(tables["close"].columns)
    close = tables["close"]
    if daily:
        eligible = member.reindex(index=close.index, columns=symbols, fill_value=False).astype(bool)
        extra["cap_rank"] = rank.reindex(index=close.index, columns=symbols).astype("float32")
        del member, rank
    else:
        eligible = pd.DataFrame(False, index=close.index, columns=symbols)
        yrs = close.index.year
        for year, ps in members.items():
            cols = [p for p in ps if p in eligible.columns]
            eligible.loc[yrs == year, cols] = True
    eligible &= close.notna()
    # a symbol whose series ends before the data does: never buy on its last two bars (the
    # delisting bar and the day before it)
    has = close.notna()
    n_after = has.iloc[::-1].cumsum().iloc[::-1]  # bars remaining incl. today
    ends_early = has.iloc[::-1].idxmax() < close.index[-1]
    eligible &= (n_after > 2) | ~ends_early
    eligible[SPY_PERMNO] = False
    info = pd.DataFrame({"symbol": symbols, "name": [tickers.get(s, "") for s in symbols], "asset_group": "주식",
                         "delist_code": [dl.get(s, np.nan) for s in symbols],
                         "sic": [pd.to_numeric(sic.get(s, np.nan), errors="coerce") for s in symbols]})
    meta = {"top_n": top_n, "years": sorted(set(close.index.year.tolist())) if daily else sorted(members),
            "files": [f.name for f in files], "symbols": len(symbols) - 1,
            "first": str(close.index[0].date()), "last": str(close.index[-1].date())}
    if daily:
        meta["universe"] = f"daily top {top_n} by {DAILY_CAP_WINDOW}-day average market value"
    panel = Panel(**tables, info=info, source=f"CRSP 시점별 시가총액 상위 {top_n} (보통주)", tradable=[s for s in symbols if s != SPY_PERMNO],
                  kind="crsp", eligible=eligible, delist_exit=True, extra=extra)
    panel = rename_benchmark(panel)
    return panel, info, meta


def rename_benchmark(panel: Panel) -> Panel:
    """The engine looks for the column named SPY."""
    for f in FIELDS:
        getattr(panel, f).rename(columns={SPY_PERMNO: BENCHMARK}, inplace=True)
    if panel.eligible is not None:
        panel.eligible.rename(columns={SPY_PERMNO: BENCHMARK}, inplace=True)
    for v in panel.extra.values():
        v.rename(columns={SPY_PERMNO: BENCHMARK}, inplace=True)
    panel.info.loc[panel.info["symbol"] == SPY_PERMNO, "symbol"] = BENCHMARK
    return panel


def save_panel(panel: Panel, info: pd.DataFrame, meta: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for f in FIELDS:
        getattr(panel, f).to_parquet(out / f"{f}.parquet")
    panel.eligible.to_parquet(out / "eligible.parquet")
    for k, v in panel.extra.items():
        v.to_parquet(out / f"extra_{k}.parquet")
    info.to_csv(out / "info.csv", index=False, encoding="utf-8")
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")


def resolve_basis(basis: str | None) -> str:
    basis = basis or DEFAULT_BASIS
    if basis not in BASES:
        raise ValueError(f"가격 기준은 {BASES} 중 하나입니다: {basis}")
    return basis


def load_panel(out: Path, basis: str | None = None) -> Panel:
    """basis 'raw' adds the raw price and volume series when the folder has them (DECISIONS 98)."""
    basis = resolve_basis(basis)
    tables = {f: pd.read_parquet(out / f"{f}.parquet") for f in FIELDS}
    eligible = pd.read_parquet(out / "eligible.parquet")
    info = pd.read_csv(out / "info.csv", dtype={"symbol": str, "name": str})
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    symbols = list(tables["close"].columns)
    keys = EXTRA + ("cap_rank",) + (RAW_EXTRA if basis == "raw" else ())
    extra = {k: pd.read_parquet(out / f"extra_{k}.parquet") for k in keys if (out / f"extra_{k}.parquet").exists()}
    if basis == "raw" and not all(k in extra for k in RAW_EXTRA):  # both or neither
        extra = {k: v for k, v in extra.items() if k not in RAW_EXTRA}
    return Panel(**tables, info=info, source=f"CRSP 시점별 시가총액 상위 {meta['top_n']} (보통주)",
                 tradable=[s for s in symbols if s != BENCHMARK], kind="crsp", eligible=eligible, delist_exit=True,
                 extra=extra)


def raw_series(files: list[Path], symbols: list[str], dates: pd.DatetimeIndex, log=print) -> dict[str, pd.DataFrame]:
    """The day's CRSP |PRC| (raw_close), VOL (raw_volume) and |PRC| x SHROUT / 1000 (cap, a check of the
    alignment against the panel's extra_cap) on a panel's dates and symbols (SPY = PERMNO 84398), from
    the same rows the panel was built from (read_block). NaN where CRSP has no value."""
    permno = {s: (SPY_PERMNO if s == BENCHMARK else s) for s in symbols}
    wanted = set(permno.values())
    parts = []
    for f in files:
        df = read_block(f, wanted, columns=["PERMNO", "date", "SHRCD", "EXCHCD", "PRC", "VOL", "SHROUT"])
        parts.append(df[["PERMNO", "date", "PRC", "VOL", "SHROUT"]])
        log(f"  {f.name}: {len(df):,}행")
    long = pd.concat(parts, ignore_index=True)
    long = long[long["date"].isin(dates)]
    long["raw_close"] = long["PRC"].abs()
    long["cap"] = long["PRC"].abs() * long["SHROUT"] / 1000.0
    back = {v: k for k, v in permno.items()}
    long["symbol"] = long["PERMNO"].map(back)
    out = {}
    for key, col in (("raw_close", "raw_close"), ("raw_volume", "VOL"), ("cap", "cap")):
        out[key] = long.pivot(index="date", columns="symbol", values=col).reindex(index=dates, columns=symbols).astype("float32")
    return out


def build_raw(src: Path, panel_dir: Path, log=print) -> dict:
    """Write extra_raw_close / extra_raw_volume beside a built panel (its other files untouched) and
    return the alignment check: the raw |PRC| x SHROUT against the panel's market value."""
    close = pd.read_parquet(panel_dir / "close.parquet")
    meta = json.loads((panel_dir / "meta.json").read_text(encoding="utf-8"))
    files = [src / f for f in meta["files"]] if meta.get("files") else source_files(src)
    raw = raw_series(files, list(close.columns), close.index, log)
    cap = pd.read_parquet(panel_dir / "extra_cap.parquet").reindex(index=close.index, columns=close.columns)
    both = cap.notna().to_numpy() & raw["cap"].notna().to_numpy()
    diff = np.abs(cap.to_numpy(dtype="float64") - raw["cap"].to_numpy(dtype="float64"))[both]
    has_close = close.notna().to_numpy()
    check = {"cells_with_cap": int(both.sum()), "cap_max_abs_diff": float(diff.max()) if diff.size else np.nan,
             "cap_mismatch": int((diff > 0).sum()),
             "cap_only_panel": int((cap.notna().to_numpy() & ~raw["cap"].notna().to_numpy()).sum()),
             "listed_cells": int(has_close.sum()), "raw_close_on_listed": float(raw["raw_close"].notna().to_numpy()[has_close].mean()),
             "raw_close_off_listed": int((raw["raw_close"].notna().to_numpy() & ~has_close).sum())}
    for k in RAW_EXTRA:
        tmp = panel_dir / f"extra_{k}.tmp"
        raw[k].to_parquet(tmp)
        tmp.replace(panel_dir / f"extra_{k}.parquet")
    return check


def main(argv: list[str]) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--src", required=True, help="CRSP_*.parquet 파일이 있는 폴더")
    ap.add_argument("--out", required=True, help="패널을 저장할 폴더 (저장소 밖)")
    ap.add_argument("--top", type=int, default=TOP_N)
    ap.add_argument("--years", type=int, nargs=2, metavar=("FIRST", "LAST"), default=None)
    ap.add_argument("--daily", action="store_true", help="일별 상위 N (21일 평균 시가총액, 결정 81)")
    a = ap.parse_args(argv)
    panel, info, meta = build_panel(Path(a.src), a.top, tuple(a.years) if a.years else None, daily=a.daily)
    save_panel(panel, info, meta, Path(a.out))
    print(f"저장: {a.out} · 종목 {meta['symbols']} · {meta['first']} – {meta['last']}")


if __name__ == "__main__":
    main(sys.argv[1:])
