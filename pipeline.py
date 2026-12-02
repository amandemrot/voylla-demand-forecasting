"""
Demand Forecasting & Pricing Analytics pipeline (e-commerce jewellery).

IMPORTANT: the sales data is SIMULATED. No real company data is used.
The simulation encodes festive / wedding seasonality, discounts and category
price elasticities so the methods can be demonstrated end to end.
Replace `simulate_sales()` with a real sales export to use real data.

Run:  python pipeline.py

Steps
 1. Simulate daily sales and store them in a SQLite database
 2. Aggregate to weekly category sales with a SQL query
 3. Build features (lags, rolling mean, calendar events, discount)
 4. Train a Random Forest forecaster and compare with naive baselines
 5. Estimate price elasticity per category (log-log regression)
 6. Find the profit-maximising discount per category
 7. Save results to the outputs/ folder (used by the Streamlit dashboard)
"""
import json
import sqlite3
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression

SEED = 42
OUT = Path("outputs")
DB_PATH = "sales.db"
START, END = "2024-01-01", "2025-12-31"
TEST_WEEKS = 12            # last 12 weeks are held out for testing
UNIT_COST_RATIO = 0.30     # ASSUMPTION: unit cost = 30% of MRP

# category: (average MRP in Rs, base daily units, true elasticity used in the simulation)
CATEGORIES = {
    "Earrings": (1099, 38, -1.9),
    "Necklace Sets": (2499, 22, -1.6),
    "Rings": (799, 30, -2.0),
    "Bangles & Bracelets": (1299, 20, -1.7),
    "Pendants": (899, 26, -1.8),
    "Watches": (3499, 8, -1.3),
}

# Event dates and the window (days before, days after) around each event
EVENTS = {
    "diwali": (["2024-11-01", "2025-10-20"], 10, 2),
    "rakhi": (["2024-08-19", "2025-08-09"], 7, 0),
    "valentine": (["2024-02-14", "2025-02-14"], 7, 0),
    "akshaya": (["2024-05-10", "2025-04-30"], 5, 0),
}
EVENT_LIFT = {"diwali": 1.7, "rakhi": 1.35, "valentine": 1.3, "akshaya": 1.3}


def event_windows():
    wins = {}
    for name, (dates, before, after) in EVENTS.items():
        wins[name] = [(pd.Timestamp(d) - pd.Timedelta(days=before),
                       pd.Timestamp(d) + pd.Timedelta(days=after)) for d in dates]
    return wins


WINDOWS = event_windows()


def in_event(day, name):
    return any(s <= day <= e for s, e in WINDOWS[name])


# ----------------------------------------------------------------------------
# 1. Simulate daily sales and store them in SQLite
# ----------------------------------------------------------------------------
def simulate_sales(rng):
    days = pd.date_range(START, END, freq="D")
    week_start = days - pd.to_timedelta(days.dayofweek, unit="D")
    weeks = sorted(set(week_start))
    rows = []
    for cat, (mrp, base, elasticity) in CATEGORIES.items():
        # one discount level and one random demand shock per week
        disc, shock = {}, {}
        for w in weeks:
            d = rng.choice([0.0, 0.1, 0.2, 0.3], p=[0.35, 0.30, 0.25, 0.10])
            if in_event(w + pd.Timedelta(days=3), "diwali"):
                d = rng.choice([0.3, 0.4])
            if (w.month == 1 and w.day >= 15) or (w.month == 7 and w.day <= 14):
                d = 0.4  # end-of-season sale
            disc[w] = d
            shock[w] = rng.lognormal(0, 0.12)
        for i, (day, w) in enumerate(zip(days, week_start)):
            d = disc[w]
            trend = 1 + 0.25 * i / len(days)
            weekend = 1.1 if day.dayofweek >= 5 else 1.0
            season = 1.25 if day.month in (11, 12, 1, 2) else 1.0
            for ev, lift in EVENT_LIFT.items():
                if in_event(day, ev):
                    season *= lift
            rate = base * trend * weekend * season * shock[w] * (1 - d) ** elasticity
            units = int(rng.poisson(rate))
            rows.append((day.strftime("%Y-%m-%d"), cat, mrp, d, units,
                         round(units * mrp * (1 - d), 2)))
    return pd.DataFrame(rows, columns=["date", "category", "mrp", "discount", "units", "revenue"])


def store_in_sqlite(df):
    con = sqlite3.connect(DB_PATH)
    df.to_sql("sales", con, if_exists="replace", index=False)
    con.close()


# ----------------------------------------------------------------------------
# 2. Weekly aggregation with SQL
# ----------------------------------------------------------------------------
WEEKLY_SQL = """
SELECT date(date, 'weekday 0', '-6 days') AS week_start,
       category,
       SUM(units)    AS units,
       SUM(revenue)  AS revenue,
       AVG(discount) AS avg_discount,
       AVG(mrp)      AS mrp
FROM sales
GROUP BY week_start, category
HAVING COUNT(*) = 7
ORDER BY category, week_start
"""


def load_weekly():
    con = sqlite3.connect(DB_PATH)
    weekly = pd.read_sql(WEEKLY_SQL, con, parse_dates=["week_start"])
    con.close()
    return weekly


# ----------------------------------------------------------------------------
# 3. Features
# ----------------------------------------------------------------------------
def add_calendar_flags(df):
    for name in EVENTS:
        df[name] = [int(any(w <= e and w + pd.Timedelta(days=6) >= s
                            for s, e in WINDOWS[name])) for w in df["week_start"]]
    df["wedding_season"] = df["week_start"].dt.month.isin([11, 12, 1, 2]).astype(int)
    df["week_of_year"] = df["week_start"].dt.isocalendar().week.astype(int)
    df["month"] = df["week_start"].dt.month
    return df


def build_features(weekly):
    df = weekly.sort_values(["category", "week_start"]).copy()
    g = df.groupby("category")["units"]
    df["lag_1"] = g.shift(1)
    df["lag_2"] = g.shift(2)
    df["lag_4"] = g.shift(4)
    df["roll_4"] = g.transform(lambda s: s.shift(1).rolling(4).mean())
    df["lag_52"] = g.shift(52)   # same week last year (used only as a baseline)
    df = add_calendar_flags(df)
    return df.dropna(subset=["lag_1", "lag_2", "lag_4", "roll_4"]).reset_index(drop=True)


FEATURES = ["lag_1", "lag_2", "lag_4", "roll_4", "avg_discount", "diwali", "rakhi",
            "valentine", "akshaya", "wedding_season", "week_of_year", "month"]


def wape(actual, pred):
    return float(np.abs(actual - pred).sum() / actual.sum() * 100)


# ----------------------------------------------------------------------------
# 4. Forecasting
# ----------------------------------------------------------------------------
def run_forecast(df):
    test_start = df["week_start"].max() - pd.Timedelta(weeks=TEST_WEEKS - 1)
    train = df[df["week_start"] < test_start]
    test = df[df["week_start"] >= test_start].copy()

    X_train = pd.get_dummies(train[FEATURES + ["category"]], columns=["category"])
    X_test = pd.get_dummies(test[FEATURES + ["category"]], columns=["category"])
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

    model = RandomForestRegressor(n_estimators=300, random_state=SEED, n_jobs=-1)
    model.fit(X_train, train["units"])
    test["predicted"] = model.predict(X_test)
    test["naive_last_week"] = test["lag_1"]
    test["naive_last_year"] = test["lag_52"]

    metrics = {
        "test_weeks": TEST_WEEKS,
        "test_start": str(test_start.date()),
        "model_wape_pct": wape(test["units"], test["predicted"]),
        "naive_last_week_wape_pct": wape(test["units"], test["naive_last_week"]),
        "per_category_wape_pct": {
            c: wape(t["units"], t["predicted"]) for c, t in test.groupby("category")
        },
    }
    ly = test.dropna(subset=["naive_last_year"])
    if len(ly) == len(test):
        metrics["naive_last_year_wape_pct"] = wape(test["units"], test["naive_last_year"])
    imp = pd.Series(model.feature_importances_, index=X_train.columns).sort_values(ascending=False)
    metrics["top_features"] = {k: round(float(v), 3) for k, v in imp.head(6).items()}
    return test, metrics


# ----------------------------------------------------------------------------
# 5. Price elasticity (log-log regression)
# ----------------------------------------------------------------------------
def estimate_elasticity(weekly):
    df = add_calendar_flags(weekly.copy())
    rows = []
    for cat, g in df.groupby("category"):
        g = g.sort_values("week_start")
        X = pd.DataFrame({
            "log_price_factor": np.log(1 - g["avg_discount"]),
            "diwali": g["diwali"], "rakhi": g["rakhi"], "valentine": g["valentine"],
            "akshaya": g["akshaya"], "wedding_season": g["wedding_season"],
            "trend": np.arange(len(g)),
        })
        reg = LinearRegression().fit(X, np.log(g["units"]))
        rows.append({
            "category": cat,
            "estimated_elasticity": round(float(reg.coef_[0]), 2),
            "true_elasticity_in_simulation": CATEGORIES[cat][2],
            "r2": round(float(reg.score(X, np.log(g["units"]))), 3),
            "avg_discount_pct": round(float(g["avg_discount"].mean() * 100), 1),
        })
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 6. Discount optimisation
# ----------------------------------------------------------------------------
def optimise_discounts(elasticity_df):
    curves, best = [], []
    grid = np.round(np.arange(0, 0.501, 0.01), 2)
    for _, r in elasticity_df.iterrows():
        e = r["estimated_elasticity"]
        mrp = CATEGORIES[r["category"]][0]
        cost = UNIT_COST_RATIO * mrp
        demand = (1 - grid) ** e                       # demand relative to no discount
        revenue = demand * mrp * (1 - grid)
        profit = demand * (mrp * (1 - grid) - cost)
        for d, rv, pf in zip(grid, revenue / revenue[0], profit / profit[0]):
            curves.append({"category": r["category"], "discount_pct": int(round(d * 100)),
                           "revenue_index": round(float(rv), 3), "profit_index": round(float(pf), 3)})
        k = int(np.argmax(profit))
        best.append({"category": r["category"],
                     "current_avg_discount_pct": r["avg_discount_pct"],
                     "recommended_discount_pct": int(round(grid[k] * 100)),
                     "profit_index_at_recommended": round(float(profit[k] / profit[0]), 3)})
    return pd.DataFrame(curves), pd.DataFrame(best)


# ----------------------------------------------------------------------------
# 7. Main
# ----------------------------------------------------------------------------
def main():
    OUT.mkdir(exist_ok=True)
    rng = np.random.default_rng(SEED)

    print("1/6 Simulating daily sales and storing them in SQLite ...")
    sales = simulate_sales(rng)
    store_in_sqlite(sales)
    print(f"    {len(sales):,} daily rows -> {DB_PATH}")

    print("2/6 Aggregating weekly sales with SQL ...")
    weekly = load_weekly()
    weekly.to_csv(OUT / "weekly_sales.csv", index=False)
    print(f"    {len(weekly):,} weekly rows")

    print("3/6 Building features ...")
    feats = build_features(weekly)

    print("4/6 Training forecast model and baselines ...")
    test, metrics = run_forecast(feats)
    keep = ["week_start", "category", "units", "predicted", "naive_last_week", "avg_discount"]
    out = test[keep].rename(columns={"units": "actual"})
    out[["predicted", "naive_last_week"]] = out[["predicted", "naive_last_week"]].round(1)
    out.to_csv(OUT / "forecast_vs_actual.csv", index=False)

    print("5/6 Estimating price elasticity ...")
    elast = estimate_elasticity(weekly)
    elast.to_csv(OUT / "elasticity.csv", index=False)

    print("6/6 Optimising discounts ...")
    curves, best = optimise_discounts(elast)
    curves.to_csv(OUT / "discount_curves.csv", index=False)
    best.to_csv(OUT / "recommended_discounts.csv", index=False)

    metrics["assumed_unit_cost_ratio"] = UNIT_COST_RATIO
    metrics["data"] = "simulated"
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # example chart
    top_cat = weekly.groupby("category")["units"].sum().idxmax()
    t = test[test["category"] == top_cat]
    plt.figure(figsize=(8, 4))
    plt.plot(t["week_start"], t["units"], marker="o", label="Actual")
    plt.plot(t["week_start"], t["predicted"], marker="s", label="Forecast")
    plt.title(f"{top_cat}: one-week-ahead forecast (test period, simulated data)")
    plt.ylabel("Weekly units"); plt.legend(); plt.xticks(rotation=30); plt.tight_layout()
    plt.savefig(OUT / "forecast_example.png", dpi=120)
    plt.close()

    improvement = (1 - metrics["model_wape_pct"] / metrics["naive_last_week_wape_pct"]) * 100
    lines = [
        f"Test period: last {TEST_WEEKS} weeks from {metrics['test_start']} (simulated data)",
        f"Random Forest forecast error (WAPE): {metrics['model_wape_pct']:.1f}%",
        f"Naive 'same as last week' error (WAPE): {metrics['naive_last_week_wape_pct']:.1f}%",
    ]
    if "naive_last_year_wape_pct" in metrics:
        lines.append(f"Naive 'same week last year' error (WAPE): {metrics['naive_last_year_wape_pct']:.1f}%")
    lines += [
        f"Error reduction vs last-week baseline: {improvement:.0f}%",
        f"Top features: {metrics['top_features']}",
        "",
        "Price elasticity by category:",
        elast.to_string(index=False),
        "",
        "Recommended discounts (assumed unit cost = 30% of MRP):",
        best.to_string(index=False),
    ]
    summary = "\n".join(lines)
    (OUT / "RESULTS.md").write_text("```\n" + summary + "\n```\n")
    print("\n================ RESULTS (copy these) ================")
    print(summary)
    print("======================================================")


if __name__ == "__main__":
    main()