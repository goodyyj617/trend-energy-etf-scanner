"""A47: the user's portfolio in two real accounts, opening balance 5,000만 원, no deposits, quarterly rebalancing
(redesign round 1, design: Drive 'Claude 설계안 R6' B; approved 2026-12-16).

Two accounts valued as one portfolio: an ISA holding the ETFs and a KRX 금현물 계좌 holding gold. Gold can always be
sold. Nothing moves between the accounts (the approved default), so:

- gold account: when gold is above its target share of the combined value it is sold down to the target and the money
  stays in the gold account as cash (0 % interest, assumed); when gold is below target and the gold account has cash,
  that cash buys gold;
- ISA: always fully invested, the ETFs rebalanced to their target ratios among themselves.

Decisions at the last trading day of a quarter (close), trades at the next trading day's close (as `aa_engine`).
Modes: "full" (every quarter), "band" (only when some asset's share of the combined value is more than 5 %p off
target), "none" (never). Costs: each trade pays the product's fee + half spread on the amount traded (gross, both the
sells and the buys). Tax: the ISA is taxed once at the end (만기 연장 가정): 서민형 400만 원 of net gain tax-free, 9.9 %
above; gold gains are tax-free. This module does not touch `aa_accounts`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .aa_accounts import BAND_PP, GOLD, ISA_LOW, PRODUCT_FEES
from .aa_engine import TRADING_DAYS, decision_rows

START_KRW = 50_000_000.0
WEIGHTS = {"379800": 30.0, "251350": 15.0, "291890": 10.0, "484790": 10.0, "0091C0": 25.0, GOLD: 10.0}
NAMES = {"379800": "S&P500", "251350": "선진국", "291890": "신흥국(H)", "484790": "미국30년채(H)",
         "0091C0": "미국10년채(H)", GOLD: "KRX 금현물"}
MODES = {"full": "① 매 분기 전체 복원", "band": "② 5%p 벗어날 때만 복원", "none": "③ 리밸런싱 없음"}
STARTS = ["2000-09-01"] + [f"{y}-01-01" for y in range(2001, 2016)]
HELP_MIN, HELP_MAX = 12, 4  # of 16 start dates: ≥ 12 → 도움, ≤ 4 → 도움 안 됨 (fixed before the run)


def cost_rates(codes: list[str]) -> np.ndarray:
    """One-way cost per product as a fraction of the amount traded (fee + half spread)."""
    return np.array([(PRODUCT_FEES[c]["fee"] + PRODUCT_FEES[c]["half_spread"]) / 1e4 for c in codes])


def simulate(rets: np.ndarray, dates: pd.DatetimeIndex, codes: list[str], weights: np.ndarray, mode: str = "full",
             start_krw: float = START_KRW, costs: np.ndarray | None = None, band_pp: float = BAND_PP) -> dict:
    """Daily combined value of the two accounts. rets: T × N daily returns (row 0 is ignored: the opening balance is
    held from the close of day 0). Returns value, shares, the trade log totals and the ISA / gold end balances."""
    if mode not in MODES:
        raise ValueError(f"mode {tuple(MODES)}")
    R = np.nan_to_num(np.asarray(rets, float), nan=0.0)
    T, N = R.shape
    w = np.asarray(weights, float) / np.sum(weights)
    gi = codes.index(GOLD)
    cv = cost_rates(codes) if costs is None else np.asarray(costs, float)
    isa_w = w.copy()
    isa_w[gi] = 0.0
    isa_w = isa_w / isa_w.sum()
    h = w * start_krw  # h[gi] is the gold in the gold account
    isa0 = float(h.sum() - h[gi])
    gcash = 0.0
    dec = set(int(i) for i in decision_rows(dates, "Q") if i < T - 1)
    V = np.empty(T)
    off = np.zeros(T, bool)
    traded = cost = 0.0
    events = 0
    pending = False
    V[0] = h.sum()
    for t in range(1, T):
        h = h * (1.0 + R[t])
        if pending:
            v = h.sum() + gcash
            if mode == "full" or (mode == "band" and np.abs(h / v - w).max() > band_pp / 100.0):
                events += 1
                gap = w[gi] * v - h[gi]
                if gap < 0:  # sell gold down to target; the money stays in the gold account
                    s = -gap
                    c = s * cv[gi]
                    h[gi] -= s
                    gcash += s - c
                    traded += s
                    cost += c
                elif gcash > 0:  # buy gold with the gold account's own cash
                    b = min(gcash, gap * (1.0 + cv[gi]))
                    c = b * cv[gi] / (1.0 + cv[gi])
                    h[gi] += b - c
                    gcash -= b
                    traded += b - c
                    cost += c
                isa = h.copy()
                isa[gi] = 0.0
                iv = isa.sum()
                d = isa_w * iv - isa
                c = float(np.abs(d) @ cv)
                new = isa_w * (iv - c)
                traded += float(np.abs(d).sum())
                cost += c
                keep = h[gi]
                h = new
                h[gi] = keep
            pending = False
        if t in dec:
            pending = True
        V[t] = h.sum() + gcash
        off[t] = np.abs(h / V[t] - w).max() > band_pp / 100.0
    isa_end = float(h.sum() - h[gi])
    tax = ISA_LOW.tax(isa_end - isa0)
    years = (T - 1) / TRADING_DAYS
    return {"value": V, "final": float(V[-1]), "final_after_tax": float(V[-1] - tax), "tax": float(tax),
            "cost": float(cost), "events": events, "turnover": float(traded / V.mean() / max(years, 1e-9)),
            "off_share": float(off[1:].mean()) if T > 1 else 0.0, "gold_cash_end": float(gcash),
            "isa_end": isa_end, "gold_end": float(h[gi]), "years": years, "shares_end": h / V[-1]}


def five_metrics(value: np.ndarray, dates: pd.DatetimeIndex, cash: np.ndarray) -> dict:
    """Net CAGR, daily MDD, annualised volatility, Sharpe and Sortino (monthly returns, excess over cash)."""
    v = pd.Series(np.asarray(value, float), index=dates)
    years = (len(v) - 1) / TRADING_DAYS
    cagr = float((v.iloc[-1] / v.iloc[0]) ** (1.0 / max(years, 1e-9)) - 1.0)
    mdd = float((v / v.cummax() - 1.0).min())
    m = v.groupby(dates.to_period("M")).last()
    mr = m.pct_change().dropna()
    ci = pd.Series(np.cumprod(1.0 + np.nan_to_num(np.asarray(cash, float))), index=dates)
    cr = ci.groupby(dates.to_period("M")).last().pct_change().reindex(mr.index).fillna(0.0)
    ex = mr - cr
    vol = float(mr.std(ddof=1) * np.sqrt(12)) if len(mr) > 1 else np.nan
    down = float(np.sqrt((np.minimum(ex, 0.0) ** 2).mean()) * np.sqrt(12)) if len(ex) else np.nan
    mean = float(ex.mean() * 12) if len(ex) else np.nan
    return {"CAGR": cagr, "MDD": mdd, "변동성": vol, "Sharpe": mean / vol if vol and vol > 0 else np.nan,
            "Sortino": mean / down if down and down > 0 else np.nan}


def reading(a: pd.DataFrame, b: pd.DataFrame) -> tuple[int, str]:
    """How many start dates have a's Sharpe above b's AND a's MDD shallower; and the fixed reading."""
    wins = int(((a["Sharpe"].to_numpy() > b["Sharpe"].to_numpy()) & (a["MDD"].to_numpy() > b["MDD"].to_numpy())).sum())
    n = len(a)
    hi, lo = int(np.ceil(HELP_MIN / 16 * n)), int(np.floor(HELP_MAX / 16 * n))
    return wins, "도움" if wins >= hi else ("도움 안 됨" if wins <= lo else "뚜렷하지 않음")


def gap_stats(real: pd.Series, model: pd.Series) -> dict:
    """Real vs proxy over their common dates: CAGR and MDD of each, and the tracking error of monthly returns."""
    df = pd.concat([real, model], axis=1, keys=["r", "m"]).dropna()
    if len(df) < 2:
        return {"일수": len(df)}
    df = df / df.iloc[0]
    years = (len(df) - 1) / TRADING_DAYS
    out = {"시작": df.index[0].date(), "끝": df.index[-1].date(), "일수": len(df), "년": round(years, 2)}
    for k, lab in (("r", "실제"), ("m", "대용")):
        s = df[k]
        out[f"{lab} CAGR"] = float(s.iloc[-1] ** (1.0 / max(years, 1e-9)) - 1.0)
        out[f"{lab} MDD"] = float((s / s.cummax() - 1.0).min())
    mon = df.groupby(df.index.to_period("M")).last().pct_change().dropna()
    out["추적오차(연)"] = float((mon["r"] - mon["m"]).std(ddof=1) * np.sqrt(12)) if len(mon) > 2 else np.nan
    return out


__all__ = ["START_KRW", "WEIGHTS", "NAMES", "MODES", "STARTS", "cost_rates", "simulate", "five_metrics", "reading",
           "gap_stats"]
