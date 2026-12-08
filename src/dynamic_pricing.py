"""
Dynamic Pricing Optimization
Dataset: data/retail_price_data.csv
"""

from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from statsmodels.tsa.statespace.sarimax import SARIMAX
from xgboost import XGBRegressor

try:
    import shap

    SHAP_AVAILABLE = True
except Exception:
    SHAP_AVAILABLE = False


# ------------------------------
# Helper functions
# ------------------------------


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = (
        df.columns.astype(str)
        .str.strip()
        .str.lower()
        .str.replace(r"\s+", "_", regex=True)
    )
    return df


def compute_iqr_bounds(s: pd.Series) -> tuple[float, float]:
    s = pd.to_numeric(s, errors="coerce")
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    return float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)


def apply_iqr_bounds(s: pd.Series, low: float, high: float) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").clip(low, high)


def safe_to_datetime(series: pd.Series, fmt: str = "%d-%m-%Y") -> pd.Series:
    return pd.to_datetime(series, format=fmt, errors="coerce")


def chronological_split(
    df: pd.DataFrame, date_col: str = "month_year_dt", train_frac: float = 0.8
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split chronologically by date when available; fallback to positional split."""
    if date_col in df.columns and df[date_col].notna().any():
        unique_dates = np.sort(df[date_col].dropna().unique())
        if len(unique_dates) >= 5:
            cutoff_idx = max(1, int(len(unique_dates) * train_frac))
            cutoff_date = unique_dates[cutoff_idx - 1]
            train_df = df[df[date_col] <= cutoff_date].copy()
            test_df = df[df[date_col] > cutoff_date].copy()
            if len(train_df) > 0 and len(test_df) > 0:
                return train_df, test_df

    split_idx = int(len(df) * train_frac)
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


# ------------------------------
# 1. Load data
# ------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "retail_price_data.csv"
if not DATA_PATH.exists():
    DATA_PATH = Path("data/retail_price_data.csv")

df = pd.read_csv(DATA_PATH)
print("Shape :", df.shape)

df = standardize_columns(df)


# ------------------------------
# 2. Basic Cleaning
# ------------------------------

dup = df.duplicated().sum()
print("Duplicate rows:", dup)
df = df.drop_duplicates().reset_index(drop=True)

cat_cols = df.select_dtypes(include=["object"]).columns.tolist()
num_cols = [c for c in df.columns if c not in cat_cols]

for c in num_cols:
    df[c] = pd.to_numeric(df[c], errors="coerce")

for c in num_cols:
    if df[c].isna().sum() > 0:
        df[c] = df[c].fillna(df[c].median())

for c in cat_cols:
    if df[c].isna().sum() > 0:
        df[c] = df[c].fillna(df[c].mode().iloc[0])

if "month_year" in df.columns:
    dt = safe_to_datetime(df["month_year"])
    if dt.isna().sum() > 0 and "month" in df.columns and "year" in df.columns:
        dt2 = pd.to_datetime(
            df["year"].astype(int).astype(str)
            + "-"
            + df["month"].astype(int).astype(str)
            + "-01",
            errors="coerce",
        )
        dt = dt.fillna(dt2)

    df["month_year_dt"] = dt
    df["month"] = df["month_year_dt"].dt.month.astype(int)
    df["year"] = df["month_year_dt"].dt.year.astype(int)


# ------------------------------
# 3. Train/Test Split (Before Target-Dependent Preprocessing)
# ------------------------------

sort_cols = [c for c in ["product_id", "month_year_dt"] if c in df.columns]
if sort_cols:
    df = df.sort_values(sort_cols).reset_index(drop=True)

# Compute strictly historical lags/rolling features per product before splitting
if "product_id" in df.columns:
    df["qty_lag1"] = df.groupby("product_id")["qty"].shift(1)
    df["price_lag1"] = df.groupby("product_id")["unit_price"].shift(1)
    # Use shifted series so rolling averages only look at past observations
    df["qty_roll3"] = (
        df.groupby("product_id")["qty"]
        .shift(1)
        .rolling(window=3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    df["price_roll3"] = (
        df.groupby("product_id")["unit_price"]
        .shift(1)
        .rolling(window=3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )

# Calendar indicators (leak-free)
if "month" in df.columns:
    df["is_q1"] = df["month"].isin([1, 2, 3]).astype(int)
    df["is_q4"] = df["month"].isin([10, 11, 12]).astype(int)

df["is_festive_proxy"] = (
    (df.get("holiday", 0) == 1) | (df.get("weekend", 0) > 0)
).astype(int)

# Historical competitor differences using lagged unit_price (no current-row target leakage)
for i in [1, 2, 3]:
    ccol = f"comp_{i}"
    if ccol in df.columns and "price_lag1" in df.columns:
        df[f"lag_comp{i}_diff"] = df["price_lag1"] - df[ccol]

    fcol = f"fp{i}"
    if fcol in df.columns and "freight_price" in df.columns:
        df[f"fp{i}_diff"] = df["freight_price"] - df[fcol]

# Observed revenue for EDA & time-series reporting only (never used as an ML feature)
df["revenue"] = df["unit_price"] * df["qty"]

train_df, test_df = chronological_split(df, date_col="month_year_dt", train_frac=0.8)

# Fit IQR capping bounds on train_df only, then apply to both train and test
for col in ["unit_price", "total_price", "qty", "freight_price", "customers", "volume"]:
    if col in train_df.columns:
        low, high = compute_iqr_bounds(train_df[col])
        train_df[col] = apply_iqr_bounds(train_df[col], low, high)
        test_df[col] = apply_iqr_bounds(test_df[col], low, high)

# Recompute observed revenue on capped values for EDA consistency
train_df["revenue"] = train_df["unit_price"] * train_df["qty"]
test_df["revenue"] = test_df["unit_price"] * test_df["qty"]

# Fill lag NaNs using training medians only
for lag_col, base_col in [
    ("qty_lag1", "qty"),
    ("qty_roll3", "qty"),
    ("price_lag1", "unit_price"),
    ("price_roll3", "unit_price"),
]:
    if lag_col in train_df.columns and base_col in train_df.columns:
        med = train_df[base_col].median()
        train_df[lag_col] = train_df[lag_col].fillna(med)
        test_df[lag_col] = test_df[lag_col].fillna(med)

# Fit category price elasticity on train_df only (used for clustering/EDA)
train_df["elasticity_cat"] = np.nan
test_df["elasticity_cat"] = np.nan
if "product_category_name" in train_df.columns:
    cat_elasticity = {}
    for cat, g in train_df.groupby("product_category_name"):
        if g.shape[0] >= 20:
            x = np.log(g["unit_price"].clip(lower=1e-6))
            y = np.log(g["qty"].clip(lower=1e-6))
            b = np.cov(x, y)[0, 1] / (np.var(x) + 1e-9)
            cat_elasticity[cat] = b

    train_df["elasticity_cat"] = train_df["product_category_name"].map(cat_elasticity)
    test_df["elasticity_cat"] = test_df["product_category_name"].map(cat_elasticity)
    med_el = train_df["elasticity_cat"].median()
    train_df["elasticity_cat"] = train_df["elasticity_cat"].fillna(med_el)
    test_df["elasticity_cat"] = test_df["elasticity_cat"].fillna(med_el)

# Combine for EDA & clustering views while preserving train/test alignment
df_clean = pd.concat([train_df, test_df], axis=0).sort_index()

if "product_category_name" in train_df.columns:
    train_df = pd.get_dummies(train_df, columns=["product_category_name"], drop_first=True)
    test_df = pd.get_dummies(test_df, columns=["product_category_name"], drop_first=True)
    test_df = test_df.reindex(columns=train_df.columns, fill_value=0)


# ------------------------------
# 4. EDA
# ------------------------------

print("\n--- EDA ---")

for col in ["unit_price", "total_price", "qty"]:
    if col in df_clean.columns:
        plt.figure()
        plt.hist(df_clean[col], bins=30)
        plt.title(f"Distribution: {col}")
        plt.xlabel(col)
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.show()
        plt.close()

monthly = (
    df_clean.groupby("month_year_dt")
    .agg(
        {
            "revenue": "sum",
            "qty": "sum",
            "customers": "sum",
            "unit_price": "mean",
        }
    )
    .reset_index()
    .sort_values("month_year_dt")
)

plt.figure()
plt.plot(monthly["month_year_dt"], monthly["revenue"])
plt.title("Monthly Revenue Trend")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.tight_layout()
plt.show()
plt.close()

plt.figure()
plt.plot(monthly["month_year_dt"], monthly["qty"])
plt.title("Monthly Demand (Qty) Trend")
plt.xlabel("Month")
plt.ylabel("Quantity")
plt.tight_layout()
plt.show()
plt.close()

if "product_id" in df_clean.columns:
    prod_rev = (
        df_clean.groupby("product_id")["revenue"]
        .sum()
        .sort_values(ascending=False)
        .head(15)
    )
    plt.figure(figsize=(10, 4))
    prod_rev.plot(kind="bar")
    plt.title("Top 15 Products by Revenue")
    plt.xlabel("product_id")
    plt.ylabel("Revenue")
    plt.tight_layout()
    plt.show()
    plt.close()

for i in [1, 2, 3]:
    c = f"lag_comp{i}_diff"
    if c in df_clean.columns:
        plt.figure()
        plt.hist(df_clean[c].dropna(), bins=30)
        plt.title(f"Competitor {i} Lagged Price Gap (price_lag1 - comp_{i})")
        plt.xlabel(c)
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.show()
        plt.close()

num_cols2 = df_clean.select_dtypes(include=[np.number]).columns
corr = df_clean[num_cols2].corr()

plt.figure(figsize=(11, 7))
plt.imshow(corr, aspect="auto")
plt.colorbar()
plt.title("Correlation Heatmap (Numeric Features)")
plt.xticks(range(len(corr.columns)), corr.columns, rotation=90, fontsize=6)
plt.yticks(range(len(corr.index)), corr.index, fontsize=6)
plt.tight_layout()
plt.show()
plt.close()

thr = df_clean["revenue"].quantile(0.99)
spikes = (df_clean["revenue"] >= thr).mean()
print(f"Share of rows in top 1% revenue: {spikes:.3f}")


# ------------------------------
# 5. ML: Price Prediction (Regression — Leak-Free)
# ------------------------------

print("\n--- ML: Price Prediction (target = unit_price) ---")

# Exclude target and any same-row target derivatives (total_price, revenue, qty)
price_exclude = {
    "unit_price",
    "total_price",
    "revenue",
    "qty",
    "customers",
    "volume",
    "month_year",
    "month_year_dt",
    "elasticity_cat",
}

price_features = [
    c
    for c in train_df.select_dtypes(include=[np.number, "bool"]).columns
    if c not in price_exclude
]

X_train = train_df[price_features].astype(float).replace([np.inf, -np.inf], np.nan)
X_test = test_df[price_features].astype(float).replace([np.inf, -np.inf], np.nan)

train_medians = X_train.median()
X_train = X_train.fillna(train_medians)
X_test = X_test.fillna(train_medians)

y_train = train_df["unit_price"].copy()
y_test = test_df["unit_price"].copy()

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc = scaler.transform(X_test)

models = [
    ("Linear Regression", LinearRegression(), X_train_sc, X_test_sc),
    ("Ridge Regression", Ridge(alpha=1.0), X_train_sc, X_test_sc),
    (
        "Random Forest",
        RandomForestRegressor(n_estimators=300, random_state=42, n_jobs=-1),
        X_train,
        X_test,
    ),
    (
        "XGBoost",
        XGBRegressor(
            n_estimators=500,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.9,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=-1,
        ),
        X_train,
        X_test,
    ),
]

results = []
trained_models = {}

for name, model, Xtr, Xte in models:
    model.fit(Xtr, y_train)
    pred = model.predict(Xte)

    mae = mean_absolute_error(y_test, pred)
    rmse = float(np.sqrt(mean_squared_error(y_test, pred)))
    r2 = r2_score(y_test, pred)

    results.append({"Model": name, "MAE": mae, "RMSE": rmse, "R2": r2})
    trained_models[name] = model

results_df = pd.DataFrame(results).sort_values("RMSE").reset_index(drop=True)

print("\nModel comparison (Price prediction - held-out test set):")
print(results_df.to_string(index=False))

best_price_model_name = results_df.loc[0, "Model"]
best_price_model = trained_models[best_price_model_name]
print("\nBest price model:", best_price_model_name)


# ------------------------------
# 6. ML: Demand Model (target = qty — Leak-Free)
# ------------------------------

print("\n--- ML: Demand Model (target = qty) ---")

# Include unit_price and competitor signals, but exclude revenue/total_price/elasticity_cat
demand_exclude = {
    "qty",
    "total_price",
    "revenue",
    "month_year",
    "month_year_dt",
    "elasticity_cat",
}

demand_features = [
    c
    for c in train_df.select_dtypes(include=[np.number, "bool"]).columns
    if c not in demand_exclude
]

Xd_train = train_df[demand_features].astype(float).replace([np.inf, -np.inf], np.nan)
Xd_test = test_df[demand_features].astype(float).replace([np.inf, -np.inf], np.nan)

demand_medians = Xd_train.median()
Xd_train = Xd_train.fillna(demand_medians)
Xd_test = Xd_test.fillna(demand_medians)

yd_train = train_df["qty"].copy()
yd_test = test_df["qty"].copy()

demand_model = RandomForestRegressor(n_estimators=400, random_state=42, n_jobs=-1)
demand_model.fit(Xd_train, yd_train)
yd_pred = demand_model.predict(Xd_test)

print(
    f"Demand RF -> MAE: {mean_absolute_error(yd_test, yd_pred):.4f}, "
    f"RMSE: {np.sqrt(mean_squared_error(yd_test, yd_pred)):.4f}, "
    f"R2: {r2_score(yd_test, yd_pred):.4f}"
)


# ------------------------------
# 7. Optimization: Suggest Optimal Price for a Sample Row
# ------------------------------

print("\n--- Price Optimization (revenue maximization) ---")


def suggest_optimal_price(
    row_numeric: dict,
    price_col: str = "unit_price",
    pct_range: float = 0.25,
    steps: int = 25,
) -> dict:
    """
    Vary unit_price within +/- pct_range and pick the price that maximizes
    predicted revenue (price * predicted_qty).
    """
    base_price = float(row_numeric.get(price_col, 0.0))
    if base_price <= 0:
        base_price = float(train_df["unit_price"].median())

    lo = base_price * (1 - pct_range)
    hi = base_price * (1 + pct_range)
    grid = np.linspace(lo, hi, steps)

    best = {"price": base_price, "pred_qty": None, "pred_revenue": -1.0}

    for p in grid:
        rr = row_numeric.copy()
        rr[price_col] = p

        xvec = pd.DataFrame([rr])[Xd_train.columns].astype(float)
        xvec = xvec.replace([np.inf, -np.inf], np.nan).fillna(demand_medians)

        qhat = float(demand_model.predict(xvec)[0])
        rev = p * max(qhat, 0.0)

        if rev > best["pred_revenue"]:
            best = {
                "price": float(p),
                "pred_qty": float(qhat),
                "pred_revenue": float(rev),
            }

    return best


sample_row = test_df.sample(1, random_state=7).iloc[0]
row_dict = sample_row.to_dict()
row_numeric = {k: row_dict.get(k, 0.0) for k in Xd_train.columns}

opt = suggest_optimal_price(row_numeric)
print("Sample current price:", round(float(sample_row["unit_price"]), 2))
print(
    f"Suggested price: {opt['price']:.2f} | "
    f"Pred qty: {opt['pred_qty']:.2f} | "
    f"Pred revenue: {opt['pred_revenue']:.2f}"
)


# ------------------------------
# 8. Time-Series Forecasting (Monthly Revenue + Qty)
# ------------------------------

print("\n--- Time-Series Forecasting (Monthly) ---")

ts = monthly.set_index("month_year_dt")[["revenue", "qty"]].asfreq("MS").ffill()


def forecast_series(series: pd.Series, steps: int = 6) -> pd.Series:
    """Forecast using SARIMAX if >= 24 monthly points; otherwise rolling average."""
    if series.dropna().shape[0] >= 24:
        model = SARIMAX(
            series,
            order=(1, 1, 1),
            seasonal_order=(1, 1, 1, 12),
            enforce_stationarity=False,
            enforce_invertibility=False,
        )
        res = model.fit(disp=False)
        return res.forecast(steps=steps)

    last = series.iloc[-6:].mean()
    idx = pd.date_range(
        series.index.max() + pd.offsets.MonthBegin(1), periods=steps, freq="MS"
    )
    return pd.Series([last] * steps, index=idx)


rev_fc = forecast_series(ts["revenue"], steps=6)
qty_fc = forecast_series(ts["qty"], steps=6)

plt.figure()
plt.plot(ts.index, ts["revenue"], label="history")
plt.plot(rev_fc.index, rev_fc.values, label="forecast")
plt.title("Revenue Forecast (Next 6 months)")
plt.xlabel("Month")
plt.ylabel("Revenue")
plt.legend()
plt.tight_layout()
plt.show()
plt.close()

plt.figure()
plt.plot(ts.index, ts["qty"], label="history")
plt.plot(qty_fc.index, qty_fc.values, label="forecast")
plt.title("Demand Forecast (Next 6 months)")
plt.xlabel("Month")
plt.ylabel("Quantity")
plt.legend()
plt.tight_layout()
plt.show()
plt.close()


# ------------------------------
# 9. Clustering (KMeans Product Segmentation)
# ------------------------------

print("\n--- Clustering (KMeans) ---")

if "product_id" in df_clean.columns:
    agg_dict = {
        "unit_price": "mean",
        "qty": "mean",
        "revenue": "sum",
        "customers": "mean",
    }
    if "elasticity_cat" in df_clean.columns:
        agg_dict["elasticity_cat"] = "mean"

    prod = df_clean.groupby("product_id").agg(agg_dict).reset_index()

    for c in prod.columns:
        if c != "product_id":
            prod[c] = pd.to_numeric(prod[c], errors="coerce").fillna(prod[c].median())

    cluster_cols = [
        c
        for c in ["unit_price", "qty", "customers", "elasticity_cat"]
        if c in prod.columns
    ]
    Xc = prod[cluster_cols].copy()
    sc = StandardScaler()
    Xc_sc = sc.fit_transform(Xc)

    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    prod["cluster"] = kmeans.fit_predict(Xc_sc)

    print("Cluster counts:\n", prod["cluster"].value_counts())

    plt.figure()
    plt.scatter(prod["unit_price"], prod["qty"], c=prod["cluster"], s=12)
    plt.title("Product Segments: Mean Price vs Mean Qty")
    plt.xlabel("Mean unit_price")
    plt.ylabel("Mean qty")
    plt.tight_layout()
    plt.show()
    plt.close()


# ------------------------------
# 10. Explainability (SHAP / Permutation Importance)
# ------------------------------

print("\n--- Explainability ---")

explain_model = best_price_model
tree_like = ("Forest" in best_price_model_name) or ("XGBoost" in best_price_model_name)

if tree_like and SHAP_AVAILABLE:
    try:
        explainer = shap.TreeExplainer(explain_model)
        shap_values = explainer.shap_values(X_test)

        shap.summary_plot(shap_values, X_test, show=False)
        plt.title("SHAP Summary (Price Model)")
        plt.tight_layout()
        plt.show()
        plt.close()

        print("SHAP summary plotted.")
    except Exception as e:
        print("SHAP failed:", e)
        tree_like = False
else:
    tree_like = False

if not tree_like:
    base_model = trained_models.get("Random Forest")
    if base_model is not None:
        imp = permutation_importance(
            base_model, X_test, y_test, n_repeats=5, random_state=42, n_jobs=-1
        )
        imp_df = (
            pd.DataFrame(
                {"feature": X_test.columns, "importance": imp.importances_mean}
            )
            .sort_values("importance", ascending=False)
            .head(15)
        )

        plt.figure(figsize=(10, 4))
        plt.bar(imp_df["feature"], imp_df["importance"])
        plt.title("Top 15 Feature Importances (Permutation)")
        plt.xticks(rotation=90)
        plt.tight_layout()
        plt.show()
        plt.close()

        print("Permutation importances plotted.")
    else:
        print("Neither SHAP nor permutation importance available in this environment.")
