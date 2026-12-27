"""Correct the delisting bar of a built CRSP panel without rebuilding it (G137, C-11).

The source has, for most delisted names, one empty row after the row that carries the delisting code. crsp.build_panel read
the code from the last row only, so these names lost the code and their last bar pays 0% instead of DLRET.

    python -m lab.delist_fix extract --src DIR --panel DIR --work DIR     # tail rows of the coded names, private
    python -m lab.delist_fix table   --panel DIR --work DIR               # one row per coded name: what is corrected and why not

Nothing after 2023-12-31 is used. The panel is only read. Every file written holds single names: private.
"""
from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import bigmove_study as bm
from . import crsp

CUT = pd.Timestamp(bm.END)
TAIL = ["PERMNO", "date", "SHRCD", "EXCHCD", "PRC", "VOL", "RET", "RETX", "SHROUT", "CFACPR", "DLSTCD", "DLRET"]
FULL = [c for c in crsp.COLUMNS if c not in ("TICKER", "SICCD")]
BACK = 15                                                     # calendar days before the coded row


def coded_rows(f: Path) -> pd.DataFrame:
    import pyarrow.parquet as pq
    x = pq.read_table(f, columns=["PERMNO", "date", "DLSTCD"], filters=[("DLSTCD", ">=", 200), ("date", "<=", CUT)], use_threads=False).to_pandas()
    x["PERMNO"] = x["PERMNO"].astype(str).str.replace(r"\.0$", "", regex=True)
    return x


def tail_rows(job: tuple) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(rows from BACK days before the last coded row on, whole history of the coded names of group 0) of one file."""
    import pyarrow.parquet as pq
    f, since, zero = job
    tails, whole = [], []
    for b in pq.ParquetFile(f).iter_batches(batch_size=1_000_000, columns=FULL, use_threads=False):
        x = b.to_pandas()
        x["PERMNO"] = x["PERMNO"].astype(str).str.replace(r"\.0$", "", regex=True)
        x["date"] = pd.to_datetime(x["date"])
        x = x[x["date"] <= CUT]
        at = x["PERMNO"].map(since)
        tails.append(x.loc[x["date"] >= at, TAIL])            # NaT compares False
        whole.append(x[x["PERMNO"].isin(zero)])
    return pd.concat(tails), pd.concat(whole)


def extract(src: Path, panel: Path, work: Path, log=print) -> None:
    t0, files = time.time(), crsp.source_files(src)
    known = {s for s in bm.columns_of(panel / "close.parquet") if s != bm.BENCHMARK}
    with ProcessPoolExecutor(3) as ex:
        x = pd.concat(ex.map(coded_rows, files))
        x = x[x["PERMNO"].isin(known)]
        since = (x.groupby("PERMNO")["date"].max() - pd.Timedelta(days=BACK)).to_dict()
        zero = {s for s in since if bm.group_of(s) == 0}
        log(f"[{time.time() - t0:.0f}s] coded names {len(since)}, group 0 {len(zero)}, coded rows {len(x)}")
        a, b = zip(*ex.map(tail_rows, [(f, since, zero) for f in files]))
    pd.concat(a, ignore_index=True).to_parquet(work / "tails.parquet")
    pd.concat(b, ignore_index=True).to_parquet(work / "group0_rows.parquet")
    log(f"[{time.time() - t0:.0f}s] tail rows {sum(map(len, a)):,}, group 0 rows {sum(map(len, b)):,}")


def performance(code: pd.Series) -> pd.Series:
    return (code == 500) | code.between(520, 584)


def make_table(tails: pd.DataFrame, close: pd.DataFrame, open_: pd.DataFrame, volume: pd.DataFrame, codes: pd.Series) -> pd.DataFrame:
    """One row per name with a delisting code up to CUT. `how`: normal (already right), replace (the bar of the next session
    gets the new price), add (there is no bar that day), or none (`why` says it). `clear` = later empty bars that are removed,
    otherwise they would stand after the corrected bar and overwrite it. close/open/volume = the panel, cut at CUT."""
    r = tails.copy()
    for c in ("PRC", "DLSTCD", "DLRET"):
        r[c] = pd.to_numeric(r[c], errors="coerce").astype("float64")
    kept = r["SHRCD"].astype(str).str.replace(r"\.0$", "", regex=True).isin(crsp.COMMON_SHRCD) & r["EXCHCD"].astype(str).str.replace(r"\.0$", "", regex=True).isin(crsp.EXCHANGES)
    r = r.assign(kept=kept).sort_values(["PERMNO", "date"])
    r["K"] = r["date"].where(r["DLSTCD"] >= 200).groupby(r["PERMNO"]).transform("max")
    k = r[r["date"] == r["K"]]
    twice = k["PERMNO"][k.duplicated("PERMNO")].unique()
    k = k.drop_duplicates("PERMNO", keep="last").set_index("PERMNO")
    again = r[(r["date"] > r["K"]) & r["PRC"].notna()]["PERMNO"].unique()
    T, rows = close.index, []
    for s, x in k.iterrows():
        c, o, v = (t[s].to_numpy("float64") for t in (close, open_, volume))
        i, fin = T.get_indexer([x["K"]])[0], np.flatnonzero(np.isfinite(c))
        last = fin[-1] if len(fin) else -1
        later = fin[fin > i]
        empty = bool(np.all((v[later] == 0) & (o[later] == c[later]))) if len(later) else True
        good = bool(x["kept"] and i >= 0 and np.isfinite(c[i]) and x["PRC"] != 0)
        why = ("" if not pd.isna(codes.get(s, np.nan)) else
               "상장폐지 때 보통주 · 세 거래소 조건 밖" if not x["kept"] else
               "상장폐지 뒤 가격이 다시 있음" if s in again else
               "같은 날 행이 둘" if s in twice else
               "상장폐지 행의 가격이 패널에 없음" if not good else
               "막대가 2024년에 놓임" if i + 1 >= len(T) else
               "뒤에 거래된 막대가 있음" if not empty else
               "뒤 막대의 값이 0%가 아님" if len(later) and not np.all(np.abs(c[later] / c[i] - 1) < 1e-6) else
               "상장폐지 수익률이 빈칸이거나 −100% 미만" if not x["DLRET"] >= -1 else "")
        normal = not pd.isna(codes.get(s, np.nan))
        how = "normal" if normal else "none" if why else "replace" if i + 1 < len(T) and np.isfinite(c[i + 1]) else "add"
        rows.append({"symbol": s, "how": how, "why": why, "code": int(x["DLSTCD"]), "dlret": x["DLRET"], "at": i, "last": last, "clear": int((later > i + 1).sum()) if how in ("replace", "add") else 0,
                     "base": c[i] if good else np.nan, "old": c[i + 1] if good and i + 1 < len(T) else np.nan})
    d = pd.DataFrame(rows)
    d["bad"] = performance(d["code"]) & (d["dlret"] == 0)     # 0 where the performance rule would use -30%
    d["main"], d["low"] = d["base"] * (1 + d["dlret"]), d["base"] * (1 + np.where(d["bad"], -.30, d["dlret"]))
    return d


def patch(tables: dict, symbols, table: pd.DataFrame, scenario: str) -> tuple[dict, list]:
    """Copies of {field: sessions x symbols, float32} with the corrected bars, and [(session, column)] of the bars set.
    scenario 'main' = DLRET as the source has it; 'low' = also -30% for performance delistings with exactly 0, normal names
    included. The price comes from the last trading day, so patching twice changes nothing more."""
    assert scenario in ("main", "low")
    where = {s: j for j, s in enumerate(symbols)}
    out, done = {f: x.copy() for f, x in tables.items()}, []
    use = table[table["how"].isin(["replace", "add"]) | ((scenario == "low") & (table["how"] == "normal") & table["bad"])]
    for x in use.itertuples():
        j = where.get(x.symbol)
        if j is None:
            continue
        for a in out.values():
            a[x.at + 1, j] = getattr(x, scenario)
            if x.how != "normal":
                a[x.at + 2:, j] = np.nan
        done.append((x.at + 1, j))
    return out, done


def table(panel: Path, work: Path, log=print) -> pd.DataFrame:
    tails = pd.read_parquet(work / "tails.parquet")
    names = sorted(tails["PERMNO"].unique())
    get = lambda f: bm.read_wide(panel / f"{f}.parquet", names)
    codes = pd.read_csv(panel / "info.csv", dtype={"symbol": str}).set_index("symbol")["delist_code"]
    d = make_table(tails, get("close"), get("open"), get("volume"), codes)
    d["group0"] = [bm.group_of(s) == 0 for s in d["symbol"]]
    d.to_parquet(work / "table.parquet")
    log(d.groupby(["how", "why"]).agg(names=("symbol", "size"), group0=("group0", "sum"), names_with_later_bars_removed=("clear", lambda x: int((x > 0).sum()))).to_string())
    return d


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="상장폐지 막대 보정표 (G137)")
    ap.add_argument("what", choices=("extract", "table"))
    ap.add_argument("--src", type=Path)
    ap.add_argument("--panel", type=Path, required=True)
    ap.add_argument("--work", type=Path, required=True)
    a = ap.parse_args(argv)
    a.work.mkdir(parents=True, exist_ok=True)
    extract(a.src, a.panel, a.work) if a.what == "extract" else table(a.panel, a.work)


if __name__ == "__main__":
    main()
