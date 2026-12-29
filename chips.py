"""Do rising chip inventories warn of falling margins? Run: python chips.py [--site index.html]"""
import argparse, json, re
import numpy as np, pandas as pd
from chip_data import *

def table(text, micron=False, checks=None, name=""):
    rows = {int(p[0]): [None if v == "-" else float(v) for v in p[1:]] for p in (l.split() for l in text.strip().splitlines())}
    q = {(y, i + 1): r[i] for y, r in rows.items() for i in range(4)}; total = {y: r[4] for y, r in rows.items()}
    for y, t in total.items():
        if t is None: continue
        ks = [(y - 1, 4), (y, 1), (y, 2), (y, 3)] if micron else [(y, i) for i in range(1, 5)]
        gaps = [k for k in ks if q.get(k) is None]
        if len(gaps) == 1: q[gaps[0]] = t - sum(q[k] for k in ks if k != gaps[0])
        elif not gaps: checks.append((name, y, sum(q[k] for k in ks) - t))
    s = pd.Series({pd.Period(year=y, quarter=i, freq="Q"): v for (y, i), v in q.items() if v is not None}).sort_index()
    return s, pd.Series(total).dropna()

def build():
    checks, out, year = [], {}, {}
    for t in GP:
        gp, gpy = table(GP[t], t == "MU", checks, t + " gross profit"); cost, cy = table(COST[t], t == "MU", checks, t + " cost")
        if t == "TXN":
            rev, ry = table(TXN_REVENUE, False, checks, "TXN revenue")
            for p in cost.index.intersection(rev.index): checks.append(("TXN cost+GP=revenue", str(p), cost[p] + gp[p] - rev[p]))
            derived = rev - gp
            for (y, i), v in TXN_COST_CHECK.items(): checks.append(("TXN derived cost", f"{y}Q{i}", derived[pd.Period(year=y, quarter=i, freq="Q")] - v))
            cost = pd.concat([cost, derived[derived.index > cost.index[-1]]]); cy = pd.concat([cy, (ry - gpy)[lambda s: s.index > 2017]]).dropna()
        start, vals = INV[t]; vals = [np.nan if v == "-" else float(v) for v in vals.split()]
        inv = pd.Series(vals, index=pd.period_range(start, periods=len(vals), freq="Q"))
        d = pd.DataFrame({"gp": gp, "cost": cost, "inv": inv}).loc["2009Q1":]
        d["rev"] = d.gp + d.cost; d["margin"] = d.gp / d.rev; d["days"] = d.inv / d.cost * 91
        out[t] = d
        if t in CAPEX:
            y0 = 2021 if t == "NVDA" else 2009; c = pd.Series(CAPEX[t], index=range(y0, y0 + len(CAPEX[t]))); year[t] = pd.DataFrame({"capex": c, "rev": gpy + cy, "gp": gpy}).dropna()
    return out, year, checks

def pooled(X, y, when, lags):
    """OLS with errors robust to correlation across companies and over time (Driscoll-Kraay)."""
    b = np.linalg.solve(X.T @ X, X.T @ y); u = y - X @ b; s = pd.DataFrame(X * u[:, None]).groupby(np.asarray(when)).sum().sort_index().values
    S = s.T @ s
    for k in range(1, lags + 1): G = s[k:].T @ s[:-k]; S += (1 - k / (lags + 1)) * (G + G.T)
    A = np.linalg.inv(X.T @ X); return b, b / np.sqrt(np.diag(A @ S @ A))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--site"); args = ap.parse_args()
    D, Y, checks = build()
    r = lambda v, n: [None if pd.isna(x) else round(float(x), n) for x in v]
    span = pd.period_range("2009Q1", max(d.margin.last_valid_index() for d in D.values()), freq="Q")
    blob = {"start": 2009, "co": {t: {"margin": r(d.margin.reindex(span), 4), "days": r(d.days.reindex(span), 2)} for t, d in D.items()}}
    for t, d in Y.items(): blob["co"][t].update(from_=int(d.index[0]), capex=r(d.capex / d.rev, 4), year=r(d.gp / d.rev, 4))
    json.dump(blob, open("chips.json", "w"), separators=(",", ":"))
    if args.site:
        page = open(args.site, encoding="utf-8").read(); text = json.dumps(blob, separators=(",", ":"))
        page, n = re.subn(r'(<script type="application/json" id="chip-data">).*?(</script>)', lambda m: m[1] + text + m[2], page, flags=re.S)
        assert n == 1, "data block not found"; open(args.site, "w", encoding="utf-8").write(page)
    bad = [c for c in checks if abs(c[2]) > 1.5]; print(len(checks), "cross-checks, failures:", bad)
    for t, d in D.items():
        print(t, len(d), "quarters to", d.margin.last_valid_index(), "| margin min/median/max", d.margin.min().round(3), d.margin.idxmin(), d.margin.median().round(3), d.margin.max().round(3), d.margin.idxmax(), "| days min/median/max/now", *d.days.agg(["min", "median", "max"]).round(0), d.days.dropna().iloc[-1].round(0), "sd qtr margin", d.margin.std().round(3))
    for back in (2, 4):
        for ahead in (2, 4):
            fr = []
            for t, d in D.items():
                f = pd.DataFrame({"x": d.days.pct_change(back, fill_method=None), "past": d.margin.diff(back), "y": d.margin.shift(-ahead) - d.margin, "lvl": d.margin}).dropna(); f["t"] = t; fr.append(f)
            P = pd.concat(fr); G = P.groupby("t"); W = P.copy()
            for c in ("x", "past", "y", "lvl"): W[c] = P[c] - G[c].transform("mean")
            when = W.index.astype(str)
            b, tt = pooled(W[["x"]].values, W.y.values, when, ahead + 1); b2, t2 = pooled(W[["x", "past", "lvl"]].values, W.y.values, when, ahead + 1)
            print(f"back {back} ahead {ahead} n={len(P)} pooled b={b[0]:.3f} t={tt[0]:.1f} | with past change and level: b={b2.round(3)} t={t2.round(1)} | corr", G.apply(lambda f: round(f.x.corr(f.y), 2), include_groups=False).to_dict(),
                  "| same-time corr", {t: round(d.days.pct_change(back, fill_method=None).corr(d.margin.diff(back)), 2) for t, d in D.items()},
                  "| up>20%:", G.apply(lambda f: (round(f.y[f.x > .2].mean(), 3), int((f.x > .2).sum()), round((f.y[f.x > .2] < 0).mean(), 2), round((f.y[f.x <= .2] < 0).mean(), 2)), include_groups=False).to_dict())
    for skip in GP:   # does one company drive the result?
        W = pd.concat([pd.DataFrame({"x": d.days.pct_change(2, fill_method=None), "y": d.margin.shift(-2) - d.margin}).dropna().pipe(lambda f: f - f.mean()) for t, d in D.items() if t != skip])
        b, tt = pooled(W[["x"]].values, W.y.values, W.index.astype(str), 3); print("without", skip, f"b={b[0]:.3f} t={tt[0]:.1f}")
    F = {t: pd.DataFrame({"x": d.days.pct_change(2, fill_method=None), "y": d.margin.shift(-2) - d.margin}).dropna() for t, d in D.items()}
    for name, keep in (("all quarters", lambda i: i.year > 0), ("without the 2022-23 downturn", lambda i: (i < pd.Period("2022Q1", "Q")) | (i > pd.Period("2023Q2", "Q")))):
        for group in (["MU", "NVDA", "INTC", "TXN"], ["MU"], ["NVDA"], ["INTC"], ["TXN"], ["NVDA", "INTC", "TXN"]):
            W = pd.concat([(lambda f: f - f.mean())(F[t][keep(F[t].index)]) for t in group]); b, tt = pooled(W[["x"]].values, W.y.values, W.index.astype(str), 3)
            print(name, group, f"n={len(W)} b={b[0]:.3f} t={tt[0]:.1f}")
    for t, d in Y.items():
        d["int"] = d.capex / d.rev; d["m"] = d.gp / d.rev
        print(t, "capex/rev", d.int.round(2).to_dict()); print("   margin", d.m.round(2).to_dict(), "corr capex growth vs margin change next yr", round(d.capex.pct_change().corr(d.m.shift(-1) - d.m), 2), "vs revenue growth same yr", round(d.capex.pct_change().corr(d.rev.pct_change()), 2), "prev yr", round(d.capex.pct_change().corr(d.rev.pct_change().shift(1)), 2))
