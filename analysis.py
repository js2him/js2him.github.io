"""Research behind the two market studies on Jason Shim's site.

Data: Robert Shiller's monthly US stock market dataset (1871 on), as tidied by
https://github.com/datasets/s-and-p-500. Run with:  python analysis.py
It downloads the latest data, prints every headline result and writes data.json.
Add --site index.html to refresh the numbers inside the website too.
"""
import argparse, json, re
import numpy as np, pandas as pd

URL = "https://raw.githubusercontent.com/datasets/s-and-p-500/main/data/data.csv"

def load(src=URL):
    d = pd.read_csv(src, parse_dates=["Date"]).set_index("Date")
    d.columns = ["price", "div", "earn", "cpi", "rate", "rprice", "realdiv", "rearn", "cape"]
    d.attrs["last_div"] = d["div"].last_valid_index()
    # Dividends are published late: carry the last known figure forward
    d["div"], d["realdiv"] = d["div"].ffill(), d["realdiv"].ffill()
    return d

# ---------- 1. Do high valuations predict low returns? ----------
def forward_returns(d, years):
    """Annualised real total return over the following `years`, dividends reinvested monthly."""
    growth = (d.rprice + d.realdiv / 12) / d.rprice.shift(1)
    index = growth.fillna(1).cumprod()
    return (index.shift(-12 * years) / index) ** (1 / years) - 1

def newey_west(x, y, lags):
    """OLS slope with a standard error that allows for overlapping windows."""
    X = np.column_stack([np.ones_like(x), x]); XtX = np.linalg.inv(X.T @ X)
    b = XtX @ X.T @ y; u = y - X @ b; Z = X * u[:, None]; S = Z.T @ Z
    for k in range(1, lags + 1):
        G = Z[k:].T @ Z[:-k]; S += (1 - k / (lags + 1)) * (G + G.T)
    se = np.sqrt(np.diag(XtX @ S @ XtX))
    return b, se, 1 - (u @ u) / ((y - y.mean()) @ (y - y.mean()))

def out_of_sample(x, y, h, start):
    """Forecast each month using only windows already finished by then, against the running average."""
    err_m, err_a = [], []
    for t in range(start, len(x)):
        n = t - h + 1                       # windows that have fully played out by month t
        b = np.polyfit(x[:n], y[:n], 1)
        err_m.append(y[t] - np.polyval(b, x[t])); err_a.append(y[t] - y[:n].mean())
    return 1 - np.square(err_m).sum() / np.square(err_a).sum(), np.array(err_m), np.array(err_a)

# ---------- 2. When do bonds protect stocks? ----------
def asset_returns(d, start="1953-04-01"):
    """Monthly nominal returns. Bonds: buy a 10-year par bond, reprice it a month later at the new yield."""
    stock = (d.price + d["div"] / 12) / d.price.shift(1) - 1
    c, y = d.rate.shift(1) / 100, d.rate / 100
    n = 2 * (10 - 1 / 12)
    price = c / y + (1 - c / y) * (1 + y / 2) ** -n
    bond = price - 1 + c / 12               # price change plus one month of coupon
    infl = d.cpi / d.cpi.shift(12) - 1
    return pd.DataFrame({"stock": stock, "bond": bond, "infl": infl}).loc[start:]

def export(d):
    """The small set of monthly series that the website's charts compute from."""
    growth = (d.rprice + d.realdiv / 12) / d.rprice.shift(1)
    a = asset_returns(d); r = lambda s, n: [None if pd.isna(v) else round(float(v), n) for v in s]
    return {"last": d.index[-1].strftime("%B %Y"), "index": [float(f"{v:.6g}") for v in growth.fillna(1).cumprod()],
            "cape": r(d.cape, 2), "stock": r(a.stock, 5), "bond": r(a.bond, 5), "infl": r(a.infl, 5)}

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data", default=URL); ap.add_argument("--site"); args = ap.parse_args()
    d = load(args.data)
    blob = json.dumps(export(d), separators=(",", ":")); open("data.json", "w").write(blob)
    if args.site:
        page = open(args.site, encoding="utf-8").read()
        page, n = re.subn(r'(<script type="application/json" id="data">).*?(</script>)', lambda m: m[1] + blob + m[2], page, flags=re.S)
        assert n == 1, "data block not found"; open(args.site, "w", encoding="utf-8").write(page)
    print("last dividend", d.attrs["last_div"].date(), "| last row", d.index[-1].date(), "| CAPE now", d.cape.iloc[-1], "| CAPE percentile", round((d.cape.dropna() < d.cape.iloc[-1]).mean() * 100, 1))
    print("\n1. VALUATION")
    for h in (1, 5, 10, 15):
        f = pd.DataFrame({"x": np.log(d.cape), "y": forward_returns(d, h)}).dropna()
        b, se, r2 = newey_west(f.x.values, f.y.values, 12 * h)
        row = [f"{h}y n={len(f)} indep={len(f)/12/h:.0f} R2={r2:.2f} slope={b[1]:.3f} t={b[1]/se[1]:.1f} fit@now={b[0]+b[1]*np.log(d.cape.iloc[-1]):.3f}"]
        for s in ("1926-01-01", "1990-01-01"):
            o = f.index.get_loc(pd.Timestamp(s)); q, em, ea = out_of_sample(f.x.values, f.y.values, 12 * h, o)
            row.append(f"OOS R2 from {s[:4]}={q:.2f} mean err={em.mean():.3f}")
        print(" | ".join(row))
    f = pd.DataFrame({"c": d.cape, "y": forward_returns(d, 10)}).dropna()
    f["b"] = pd.cut(f.c, [0, 10, 15, 20, 25, 30, 100]); print(f.groupby("b", observed=True).y.describe(percentiles=[.1, .5, .9]).round(3)); print("mean", f.y.mean())
    hi = f[f.c > 30]; print("months >30:", hi.index.min().date(), hi.index.max().date(), hi.groupby(hi.index.year).y.mean().round(3).to_dict())

    print("\n2. STOCKS AND BONDS")
    a = asset_returns(d); print(a.describe().round(4)); print("annual bond ret", ((1 + a.bond).prod() ** (12 / len(a)) - 1).round(4))
    for y in (1994, 2008, 2022): z = a.loc[str(y)]; print(y, "stock", round((1 + z.stock).prod() - 1, 3), "bond", round((1 + z.bond).prod() - 1, 3))
    for w in (36, 60):
        c = a.stock.rolling(w).corr(a.bond); m = a.infl.rolling(w).mean(); g = pd.DataFrame({"c": c, "m": m}).dropna()
        b, se, r2 = newey_west(g.m.values, g.c.values, w)
        print(w, "now", round(c.iloc[-1], 2), "| infl>3:", round(g.c[g.m > .03].mean(), 2), "share pos", round((g.c[g.m > .03] > 0).mean(), 2), "| <=3:", round(g.c[g.m <= .03].mean(), 2), "share pos", round((g.c[g.m <= .03] > 0).mean(), 2), "| slope t", round(b[1] / se[1], 1), "R2", round(r2, 2))
        print(c.iloc[w::24].round(2).to_dict().__repr__().replace("Timestamp", "")[:1800] if w == 36 else "")
    for lo, hi in (("1953", "1965"), ("1966", "1999"), ("2000", "2020"), ("2021", "2026")): z = a.loc[lo:hi]; print(lo, hi, "corr", round(z.stock.corr(z.bond), 2), "infl", round(z.infl.mean(), 3))
