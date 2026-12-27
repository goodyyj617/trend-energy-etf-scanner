"""One account, one repetition, one session at a time: a slow second implementation of the settings of C-12
(docs/research/lab/2026-12-28_capital_01_settings.md) that lab/capital_study.py is checked against.

It never looks at a session later than the one it stands on, so equality also shows that the fast engine uses no later price."""
from math import exp, floor

import numpy as np


def walk(m, sig, rule, seen, prio, s, plan=None, leader=None):
    """rule = ("F", 250) / ("L", 5) / ("T", 8) / ("S", 20); plan = planned day per signal instead of a rule;
    leader = [(signal, slot, session of release)] of the hold account that a locked account follows."""
    t, col, sigma = (sig[c].to_numpy() for c in ("t", "col", "sigma"))
    today = {}
    for i in range(len(t)):
        today.setdefault(t[i], []).append(i)
    follow = {i: (k, free) for i, k, free in leader} if leader is not None else None
    cash, slot, curve, done = s.start, [None] * s.slots, [], []
    gain, owed, due, quiet = 0.0, 0.0, 0.0, np.zeros(m.close.shape[1], int)
    free_tax = s.exempt
    for d in range(m.s0, m.s1 + 1):
        quiet = np.where(m.has[d], 0, quiet + 1)
        if d > m.s0:
            for k, x in enumerate(slot):                                    # orders of yesterday's close
                if x and x["state"] == "order":
                    j = x["col"]
                    if not m.normal[d, j]:
                        x["state"] = "failed"
                        continue
                    price, c = float(m.open[d, j]), float(m.cost[d - 1, j]) * s.cost
                    spend = x["money"]
                    if s.whole:
                        raw = price * float(m.raw[d, j]) / float(m.close[d, j])
                        n = min(x["shares"], floor(x["money"] / (raw * (1 + c)) + 1e-9))
                        spend = n * raw * (1 + c)
                    x |= {"state": "held", "units": spend / (1 + c) / price, "entry": price, "spend": spend, "peak": 1.0, "sell": False}
                    cash -= spend
            cash *= 1 + m.rf[d]
            for x in slot:
                if x and x["state"] == "locked":
                    x["value"] *= 1 + m.rf[d]
            for k, x in enumerate(slot):
                if not x:
                    continue
                j, back = x["col"], None
                if x["state"] == "held" and d > x["t"] + 1:
                    if m.event[j] == d:
                        x |= {"state": "transit", "value": x["units"] * float(m.close[d, j]), "until": d + s.delay}
                        gain += x["value"] - x["spend"]
                    elif x["sell"] and m.normal[d, j]:
                        c = float(m.cost[x["sell"], j]) * s.cost * (s.rule_cost if x["early"] else 1)
                        back = x["units"] * float(m.open[d, j]) * (1 - c)
                    elif quiet[j] == s.quiet:
                        back = x["units"] * float(m.close[d, j]) * s.stale
                    if back is not None:
                        gain += back - x["spend"]
                        x |= {"state": "locked", "value": back, "until": d if follow is None else follow[x["i"]][1]}
                if x["state"] in ("transit", "locked") and d >= x["until"]:
                    cash += x["value"]
                    done.append((x["i"], x["spend"], x["value"]))
                    slot[k] = None
                if x["state"] == "failed":
                    slot[k] = None
        worth = sum(x["units"] * float(m.close[d, x["col"]]) if x["state"] == "held" else x["value"] if x["state"] in ("transit", "locked") else 0 for x in slot if x)
        if s.tax:
            if d == m.s1 or m.dates[d + 1].year != m.dates[d].year:
                owed += .22 * max(gain - free_tax, 0)
                gain = 0.0
            if m.dates[d].month == 5 and m.dates[d + 1].month == 6:
                due, owed = due + owed, 0.0
            pay = min(cash, due)
            cash, due = cash - pay, due - pay
        equity = cash + worth - owed - due
        curve.append(equity)
        for x in slot:                                                       # rules on today's close
            if x and x["state"] == "held" and not x["sell"]:
                day, j = d - x["t"], x["col"]
                now, hit = float(m.close[d, j]) / x["entry"], False
                if plan is not None:
                    hit = day == plan[x["i"]]
                    early = plan[x["i"]] < 250 and rule[0] != "F"
                else:
                    if m.has[d, j] and m.volume[d, j] > 0:
                        x["peak"] = max(x["peak"], now)
                        sd = float(sigma[x["i"]])
                        if rule[0] == "L":
                            hit = now <= exp(-rule[1] * sd)
                        elif rule[0] == "T":
                            hit = now <= x["peak"] * exp(-rule[1] * sd)
                        elif rule[0] == "S" and day >= rule[1] and not x.get("looked"):
                            x["looked"], hit = True, now <= 1
                    early = hit and day < 250 and rule[0] != "F"
                    hit = hit or day == (rule[1] if rule[0] == "F" else 250)
                if hit:
                    x["sell"], x["early"] = d, early
        if d == m.s1:
            break
        free = cash - owed - due
        for i in sorted((i for i in today.get(d, []) if (seen[i] if follow is None else i in follow)), key=lambda i: prio[i]):
            if follow is None:
                if any(x and x["col"] == col[i] for x in slot) or all(slot):
                    continue
                k = next(k for k, x in enumerate(slot) if x is None)
            else:
                k = follow[i][0]
                assert slot[k] is None
            want = equity * sig["weight"].to_numpy()[i] if s.inverse else equity / s.slots
            money = max(min(want, free), 0.0)
            if follow is None and (money < .1 * want or money <= 0):
                continue
            x = {"i": i, "col": col[i], "t": d, "state": "order", "money": money}
            if s.whole:
                raw, c = float(m.raw[d, col[i]]), float(m.cost[d, col[i]]) * s.cost
                n = min(floor(money / (raw * (1 + c)) + 1e-9), floor(.01 * float(m.adv[d, col[i]]) / raw + 1e-9)) if raw > 0 else 0
                if n < 1 or n * raw < .1 * want:
                    continue
                x["shares"] = n
            slot[k] = x
            free -= money
        assert free + owed + due >= -1e-9 and cash >= -1e-9
    return np.array(curve), done
