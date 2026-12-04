
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Project folders
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

# Load clean subscriber data
subscribers = pd.read_csv(DATA_DIR / "subscribers.csv")

# Select features for clustering
features = [
    "tenure_months",
    "hours_watched_per_week",
    "monthly_recharge_inr"
]

X = subscribers[features].copy()

# Standardize the features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Test K values from 2 to 8
results = []

for k in range(2, 9):
    kmeans = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = kmeans.fit_predict(X_scaled)

    inertia = kmeans.inertia_
    silhouette = silhouette_score(X_scaled, labels)

    results.append({
        "K": k,
        "Inertia": round(inertia, 2),
        "Silhouette Score": round(silhouette, 3)
    })

# Display results
results_df = pd.DataFrame(results)

print("\n========== K-MEANS RESULTS ==========")
print(results_df.to_string(index=False))

# Save results
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
results_df.to_csv(OUTPUT_DIR / "kmeans_metrics.csv", index=False)

print("\nK-Means metrics saved successfully!")



# ==========================================
# TASK 2: CUSTOMER SEGMENT PROFILING
# ==========================================

# Fit final K-Means model with K=4
final_kmeans = KMeans(
    n_clusters=4,
    n_init=10,
    random_state=42
)

subscribers["segment_id"] = final_kmeans.fit_predict(X_scaled)

# Create segment profile
profile = subscribers.groupby("segment_id").agg(
    subscriber_count=("subscriber_id", "count"),
    mean_tenure=("tenure_months", "mean"),
    mean_weekly_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean")
).round(2)

profile["churn_rate"] = (profile["churn_rate"] * 100).round(2)

print("\n========== K=4 SEGMENT PROFILE ==========")
print(profile.to_string())

# ==========================================
# NEW SUBSCRIBER SEGMENT ASSIGNMENT
# ==========================================

new_subscriber = pd.DataFrame([{
    "tenure_months": 4,
    "hours_watched_per_week": 15,
    "monthly_recharge_inr": 520
}])

# Use the same fitted scaler
new_scaled = scaler.transform(new_subscriber[features])

# Calculate distance from each cluster centroid
distances = final_kmeans.transform(new_scaled)[0]

nearest_cluster = distances.argmin()

print("\n========== NEW SUBSCRIBER ASSIGNMENT ==========")
for cluster_id, distance in enumerate(distances):
    print(f"Cluster {cluster_id}: Distance = {distance:.3f}")

print("Nearest cluster:", nearest_cluster)
print("K-Means prediction:", final_kmeans.predict(new_scaled)[0])


# ==========================================
# SAVE CUSTOMER SEGMENTS
# ==========================================

segment_names = {
    0: "Casual Budget Viewers",
    1: "Regular Loyal Viewers",
    2: "Premium Engaged Viewers",
    3: "At-Risk New Subscribers"
}

subscribers["segment_name"] = subscribers["segment_id"].map(segment_names)

segments_output = subscribers[
    ["subscriber_id", "segment_id", "segment_name"]
]

segments_output.to_csv(
    OUTPUT_DIR / "segments.csv",
    index=False
)

print("\n========== SEGMENTS FILE ==========")
print("Total subscribers:", len(segments_output))
print("Saved: outputs/segments.csv")
print(segments_output.head(10).to_string(index=False))


# ==========================================
# TASK 3A: CORRELATION MATRIX
# ==========================================

correlation_features = [
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched"
]

correlation_matrix = subscribers[correlation_features].corr()

print("\n========== CORRELATION MATRIX ==========")
print(correlation_matrix.round(3).to_string())

print("\n========== HIGH CORRELATION PAIRS ==========")

for i in range(len(correlation_features)):
    for j in range(i + 1, len(correlation_features)):
        col1 = correlation_features[i]
        col2 = correlation_features[j]
        corr_value = correlation_matrix.loc[col1, col2]

        if abs(corr_value) > 0.9:
            print(f"{col1} <-> {col2}: {corr_value:.3f}")

# Save correlation matrix
correlation_matrix.to_csv(OUTPUT_DIR / "correlation_matrix.csv")

print("\nCorrelation matrix saved successfully!")



# ==========================================
# TASK 3B: SPEND PREDICTION MODELS
# ==========================================

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import numpy as np

spend_features = [
    "monthly_recharge_inr",
    "tenure_months",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d"
]

target = "next_cycle_recharge_inr"

# Use only customers who did not churn
spend_data = subscribers[subscribers["churned"] == 0].copy()

# Select input and target columns
spend_data = spend_data[spend_features + [target]].dropna()

X_spend = spend_data[spend_features]
y_spend = spend_data[target]

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X_spend,
    y_spend,
    test_size=0.2,
    random_state=42
)

print("\n========== SPEND DATA SPLIT ==========")
print("Training rows:", len(X_train))
print("Testing rows:", len(X_test))

# Alpha values for Ridge and Lasso
alpha_values = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

# Define pipelines
linear_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LinearRegression())
])

ridge_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Ridge())
])

lasso_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("model", Lasso(max_iter=10000))
])

# Train Linear Regression
linear_pipeline.fit(X_train, y_train)

# Tune Ridge
ridge_search = GridSearchCV(
    ridge_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)
ridge_search.fit(X_train, y_train)
best_ridge = ridge_search.best_estimator_

# Tune Lasso
lasso_search = GridSearchCV(
    lasso_pipeline,
    {"model__alpha": alpha_values},
    cv=5,
    scoring="r2"
)
lasso_search.fit(X_train, y_train)
best_lasso = lasso_search.best_estimator_

# Evaluate all models
models = {
    "Linear Regression": linear_pipeline,
    "Ridge Regression": best_ridge,
    "Lasso Regression": best_lasso
}

spend_results = []

for model_name, model in models.items():
    predictions = model.predict(X_test)

    spend_results.append({
        "Model": model_name,
        "Best Alpha": (
            model.named_steps["model"].alpha
            if model_name != "Linear Regression"
            else "N/A"
        ),
        "Test R2": round(r2_score(y_test, predictions), 4),
        "MAE": round(mean_absolute_error(y_test, predictions), 2),
        "RMSE": round(np.sqrt(mean_squared_error(y_test, predictions)), 2)
    })

spend_results_df = pd.DataFrame(spend_results)

print("\n========== SPEND MODEL RESULTS ==========")
print(spend_results_df.to_string(index=False))

print("\nRidge best alpha:", ridge_search.best_params_)
print("Ridge CV R2:", round(ridge_search.best_score_, 4))

print("\nLasso best alpha:", lasso_search.best_params_)
print("Lasso CV R2:", round(lasso_search.best_score_, 4))

# Save results
spend_results_df.to_csv(
    OUTPUT_DIR / "spend_model_results.csv",
    index=False
)

# Save best Ridge model for Task 4
import joblib

joblib.dump(best_ridge, OUTPUT_DIR / "best_ridge_model.joblib")

print("\nSpend model results and best Ridge model saved!")


# ==========================================
# TASK 3C: LASSO ZERO COEFFICIENTS
# ==========================================

lasso_coefficients = best_lasso.named_steps["model"].coef_

lasso_coefficient_table = pd.DataFrame({
    "Feature": spend_features,
    "Coefficient": lasso_coefficients
})

print("\n========== LASSO COEFFICIENTS ==========")
print(lasso_coefficient_table.to_string(index=False))

zero_features = lasso_coefficient_table[
    np.isclose(lasso_coefficient_table["Coefficient"], 0, atol=1e-8)
]["Feature"].tolist()

print("\nFeatures with zero coefficients:")
print(zero_features)

lasso_coefficient_table.to_csv(
    OUTPUT_DIR / "lasso_coefficients.csv",
    index=False
)


# ==========================================
# TASK 3D: MODEL STABILITY TEST
# ==========================================

linear_hour_coefficients = []
ridge_hour_coefficients = []

for random_state in range(5):

    # Random 80% sample from training data
    X_sample = X_train.sample(
        frac=0.8,
        random_state=random_state
    )

    y_sample = y_train.loc[X_sample.index]

    # Linear Regression
    linear_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    linear_stability.fit(X_sample, y_sample)

    hour_index = spend_features.index("hours_watched_per_week")

    linear_hour_coefficients.append(
        linear_stability.named_steps["model"].coef_[hour_index]
    )

    # Ridge Regression with alpha=30
    ridge_stability = Pipeline([
        ("scaler", StandardScaler()),
        ("model", Ridge(alpha=30))
    ])

    ridge_stability.fit(X_sample, y_sample)

    ridge_hour_coefficients.append(
        ridge_stability.named_steps["model"].coef_[hour_index]
    )

# Population standard deviation (ddof=0)
linear_std = np.std(linear_hour_coefficients, ddof=0)
ridge_std = np.std(ridge_hour_coefficients, ddof=0)

print("\n========== MODEL STABILITY ==========")
print("Linear Regression coefficients:", linear_hour_coefficients)
print("Ridge Regression coefficients:", ridge_hour_coefficients)

print("\nLinear Regression coefficient std:", round(linear_std, 4))
print("Ridge Regression coefficient std:", round(ridge_std, 4))

if ridge_std < linear_std:
    print("Ridge Regression is more stable.")
else:
    print("Linear Regression is more stable.")

stability_results = pd.DataFrame({
    "Model": ["Linear Regression", "Ridge Regression"],
    "Coefficient Std": [linear_std, ridge_std]
})

stability_results.to_csv(
    OUTPUT_DIR / "stability_results.csv",
    index=False
)



# ==========================================
# TASK 4: REVENUE AT RISK
# ==========================================

# Load Part B test predictions
test_scores = pd.read_csv(OUTPUT_DIR / "test_scores.csv")

# Keep subscriber ID and churn probability
retention_data = test_scores[
    ["subscriber_id", "churn_probability"]
].copy()

# Add subscriber features and actual churn status
retention_data = retention_data.merge(
    subscribers[["subscriber_id"] + spend_features + ["churned"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Add segment names
retention_data = retention_data.merge(
    segments_output[["subscriber_id", "segment_name"]],
    on="subscriber_id",
    how="left",
    validate="one_to_one"
)

# Check that all 480 test subscribers are present
if len(retention_data) != 480:
    raise ValueError("Expected 480 test subscribers.")

if retention_data[spend_features].isnull().any().any():
    raise ValueError("Missing spend model features in test subscribers.")

# Predict next-cycle recharge for all test subscribers
retention_data["predicted_next_recharge_inr"] = best_ridge.predict(
    retention_data[spend_features]
)

# Calculate revenue at risk
retention_data["revenue_at_risk_inr"] = (
    retention_data["churn_probability"]
    * retention_data["predicted_next_recharge_inr"]
)

# Select top 15 subscribers
retention_priority = retention_data.sort_values(
    by="revenue_at_risk_inr",
    ascending=False
).head(15)

# Select required output columns
retention_priority = retention_priority[
    [
        "subscriber_id",
        "churn_probability",
        "predicted_next_recharge_inr",
        "revenue_at_risk_inr",
        "segment_name",
        "churned"
    ]
]

# Save output
retention_priority.to_csv(
    OUTPUT_DIR / "retention_priority.csv",
    index=False
)

# Summary
total_revenue_at_risk = retention_priority[
    "revenue_at_risk_inr"
].sum()

actual_churned = retention_priority["churned"].sum()

print("\n========== TOP 15 REVENUE AT RISK ==========")
print(retention_priority.round(2).to_string(index=False))

print("\n========== REVENUE AT RISK SUMMARY ==========")
print("Top 15 revenue at risk: INR", round(total_revenue_at_risk, 2))
print("Actually churned among top 15:", int(actual_churned))
print("Total subscribers evaluated:", len(retention_data))

print("\nSaved: outputs/retention_priority.csv")





