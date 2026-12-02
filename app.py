"""Streamlit dashboard for the demand forecasting & pricing project.
Run `python pipeline.py` first, then: streamlit run app.py
Data is SIMULATED (no real company data)."""
import json
from pathlib import Path

import pandas as pd
import streamlit as st

OUT = Path("outputs")
st.set_page_config(page_title="Demand Forecasting & Pricing", layout="wide")
st.title("Demand Forecasting & Pricing Analytics")
st.caption("E-commerce jewellery | SIMULATED data for demonstration, not real company data")

if not (OUT / "metrics.json").exists():
    st.error("Outputs not found. Run `python pipeline.py` first.")
    st.stop()

metrics = json.loads((OUT / "metrics.json").read_text())
weekly = pd.read_csv(OUT / "weekly_sales.csv", parse_dates=["week_start"])
fc = pd.read_csv(OUT / "forecast_vs_actual.csv", parse_dates=["week_start"])
elast = pd.read_csv(OUT / "elasticity.csv")
curves = pd.read_csv(OUT / "discount_curves.csv")
best = pd.read_csv(OUT / "recommended_discounts.csv")

tab1, tab2, tab3 = st.tabs(["Sales overview", "Demand forecast", "Pricing & discounts"])

with tab1:
    c1, c2, c3 = st.columns(3)
    c1.metric("Total units sold", f"{int(weekly['units'].sum()):,}")
    c2.metric("Total revenue (Rs)", f"{weekly['revenue'].sum():,.0f}")
    c3.metric("Average discount", f"{weekly['avg_discount'].mean() * 100:.1f}%")
    metric = st.radio("Show weekly", ["units", "revenue"], horizontal=True)
    pivot = weekly.pivot(index="week_start", columns="category", values=metric)
    st.line_chart(pivot)

with tab2:
    c1, c2, c3 = st.columns(3)
    c1.metric("Random Forest error (WAPE)", f"{metrics['model_wape_pct']:.1f}%")
    c2.metric("Naive last-week error", f"{metrics['naive_last_week_wape_pct']:.1f}%")
    gain = (1 - metrics["model_wape_pct"] / metrics["naive_last_week_wape_pct"]) * 100
    c3.metric("Error reduction", f"{gain:.0f}%")
    cat = st.selectbox("Category", sorted(fc["category"].unique()))
    sub = fc[fc["category"] == cat].set_index("week_start")[["actual", "predicted", "naive_last_week"]]
    st.line_chart(sub)
    st.caption(f"One-week-ahead forecasts for the last {metrics['test_weeks']} weeks "
               f"(from {metrics['test_start']}), held out from training.")
    st.write("Most important features:", metrics["top_features"])

with tab3:
    st.subheader("Price elasticity by category")
    st.dataframe(elast)
    st.subheader("Recommended discount (profit-maximising)")
    st.caption(f"Assumes unit cost = {metrics['assumed_unit_cost_ratio'] * 100:.0f}% of MRP.")
    st.dataframe(best)
    cat2 = st.selectbox("Category for discount curve", sorted(curves["category"].unique()), key="c2")
    cv = curves[curves["category"] == cat2].set_index("discount_pct")[["revenue_index", "profit_index"]]
    st.line_chart(cv)
    st.caption("Index = value relative to no discount (1.0).")