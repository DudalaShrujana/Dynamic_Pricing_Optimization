# Dynamic Pricing Optimization

A Machine Learning and data analytics project that analyzes retail pricing, customer demand (`qty`), competitor signals, monthly revenue/demand trends, and revenue-maximizing price points on a 50,000-row retail dataset (`data/retail_price_data.csv`).

## Project Overview

This project combines exploratory data analysis, leak-free supervised regression, price optimization, monthly time-series forecasting, product clustering, and model explainability:

- **Exploratory Data Analysis (EDA):** Inspects distributions, monthly revenue/quantity trends, top-revenue products, lagged competitor price gaps, and feature correlations.
- **Leak-Free Price & Demand Modeling:** Trains regression models to predict `unit_price` and a Random Forest model to predict `qty` using a chronological train/test split and training-only preprocessing.
- **Price Optimization:** Evaluates candidate prices around a product's current `unit_price` using the trained demand model to identify revenue-maximizing price points.
- **Time-Series Forecasting & Segmentation:** Forecasts monthly revenue and demand (`SARIMAX` when sufficient history is present, with a moving-average fallback) and segments products into clusters with `KMeans`.
- **Model Explainability:** Computes permutation feature importance on the held-out test set.

## Tech Stack

- **Language:** Python 3.11+
- **Data & Scientific Computing:** `pandas`, `numpy`, `scipy`
- **Visualization:** `matplotlib`
- **Machine Learning & Forecasting:** `scikit-learn`, `xgboost`, `statsmodels`
- **Tooling:** VS Code, Git, GitHub

## Project Structure

```text
Dynamic_Pricing/
├── data/
│   └── retail_price_data.csv
├── screenshots/
│   ├── correlation_heatmap.png
│   ├── unit_price_distribution.png
│   ├── total_price_distribution.png
│   ├── qty_distribution.png
│   ├── monthly_revenue_trend.png
│   └── model_comparison.png
├── src/
│   └── dynamic_pricing.py
├── requirements.txt
├── README.md
└── .gitignore
```

## Dataset & Feature Engineering

- **Dataset Shape:** `50,000` rows and `30` raw columns (`0` duplicate rows after deduplication).
- **Core Columns:** `unit_price`, `qty`, `total_price`, `comp_1`, `comp_2`, `comp_3`, `fp1`, `fp2`, `fp3`, `customers`, `holiday`, `weekend`, and date/product fields.
- **Leakage & Split Hygiene:**
  - Splits data chronologically (`month_year_dt`, 80% train / 20% test) rather than randomly shuffling rows across time.
  - Computes IQR outlier caps, lag/rolling fallbacks, and category elasticity from training data to avoid data leakage.
  - Excludes target-derived same-row fields (`revenue`, `total_price`, `qty`) from the `unit_price` feature set (`X`) and excludes `revenue` / `total_price` from the `qty` feature set (`Xd`).

## Workflow & Key Outputs

1. **Data Loading & Cleaning:** Standardizes column names, removes duplicates, coerces numeric types, imputes missing values, parses dates, and applies train-fitted IQR bounds.
2. **EDA:** Generates price/quantity histograms, monthly revenue and demand trend lines, top-15 revenue products, lagged competitor price gap distributions, a numeric correlation heatmap, and top-1% revenue share (`0.010` / 1.0% by definition of the 99th percentile).
3. **Price Prediction (`target = unit_price`):** Compares `Random Forest`, `XGBoost`, `Linear Regression`, and `Ridge Regression` on the held-out test set:

| Model | MAE | RMSE | R² |
| :--- | :---: | :---: | :---: |
| **Random Forest** | `1.2561` | `1.7001` | `0.9992` |
| **XGBoost** | `1.4847` | `1.9749` | `0.9989` |
| **Linear Regression** | `7.6998` | `10.3098` | `0.9696` |
| **Ridge Regression** | `7.6999` | `10.3098` | `0.9696` |

- **Best Price Model:** `Random Forest` (lowest held-out MAE and RMSE).

4. **Demand Model (`target = qty`):** Random Forest achieves `MAE: 0.2522`, `RMSE: 0.6804`, and `R2: 0.9962` on the held-out test set.
5. **Price Optimization:** Evaluates a ±25% price grid around a sample product's current price (`102.27`) and suggests `127.84` (`pred_qty: 6.50`, `pred_revenue: 830.61`) under the fitted demand model.
6. **Time-Series Forecasting & Clustering:** Forecasts 6 monthly steps for `revenue` and `qty`, and groups products into 4 `KMeans` clusters (`1`: 22, `0`: 14, `3`: 14, `2`: 2).
7. **Explainability:** Evaluates top feature drivers using `permutation_importance` (`n_jobs=1` on Windows for reliable execution).

## Limitations & Future Work

- **Observational Data Caveat:** Historical retail data reflects past pricing and demand patterns; optimal price suggestions depend on model assumptions and do not replace controlled A/B pricing experiments or inventory/margin constraints.
- **Potential Extensions:** Package reusable training/inference functions into modular scripts, add unit tests, and wrap the pricing simulator in a Streamlit or FastAPI interface.

## How to Run Locally

```bash
git clone [https://github.com/DudalaShrujana/Dynamic_Pricing_Optimization.git](https://github.com/DudalaShrujana/Dynamic_Pricing_Optimization.git)
cd Dynamic_Pricing_Optimization
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python src/dynamic_pricing.py
```

*(On macOS/Linux, activate the virtual environment with `source .venv/bin/activate`.)*

## Author

**Dudala Shrujana**  
GitHub: [https://github.com/DudalaShrujana](https://github.com/DudalaShrujana)
