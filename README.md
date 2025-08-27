# Synthetic Credit-Card Portfolio Simulator

This repo builds a *fully synthetic* but behaviorally plausible credit-card
portfolio, fits ML models for spend, default, and churn, embeds them inside a
Mesa agent-based environment, and exposes an interactive Streamlit dashboard
for policy exploration.

## Quick Start

python data_generation.py # customers.parquet

python modeling.py # trains & saves 3 models

streamlit run app.py # interactive dashboard


## How the pieces fit

| Layer | Purpose | Key Tech |
|-------|---------|----------|
| Data fabrication | Create statistically coherent customer base | SDV CTGAN, Faker |
| Predictive ML | Estimate monthly spend, default odds, churn odds | scikit-learn GBDT |
| Agent-based simulation | Heterogeneous customers act & learn each month | Mesa |
| Scenario engine | Apply arbitrary policy levers; compare KPIs | custom |
| Dashboard | Real-time what-if sliders & plots | Streamlit + Plotly |


