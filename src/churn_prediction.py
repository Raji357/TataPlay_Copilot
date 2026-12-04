
import pandas as pd
from pathlib import Path

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from src.features import build_features


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent
CLEAN_DIR = BASE_DIR / "data" / "clean"
OUTPUT_DIR = BASE_DIR / "outputs"

# Assignment cutoff date
CUTOFF_DATE = pd.Timestamp("2026-03-31")

# Load clean datasets
subscribers = pd.read_csv(CLEAN_DIR / "subscribers.csv")
recharges = pd.read_csv(CLEAN_DIR / "recharges.csv")

# Build subscriber features using shared function
model_data = build_features(
    subscribers,
    recharges,
    cutoff_date=CUTOFF_DATE
)

# Subscribers with no recharge get count zero
model_data["n_success_6m"] = (
    model_data["n_success_6m"].fillna(0).astype(int)
)

model_data["n_failed_6m"] = (
    model_data["n_failed_6m"].fillna(0).astype(int)
)

# Calculate recency in days
model_data["recency_days"] = (
    CUTOFF_DATE - model_data["last_success_date"]
).dt.days

# Save modelling table
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

output_file = OUTPUT_DIR / "modelling_table.csv"
model_data.to_csv(output_file, index=False)


# Display verification
print("MODELLING TABLE CREATED")
print("Shape:", model_data.shape)

print("\nNew features:")
print(
    model_data[
        [
            "subscriber_id",
            "n_success_6m",
            "n_failed_6m",
            "recency_days"
        ]
    ].head()
)

print(
    "\nMissing recency values:",
    model_data["recency_days"].isna().sum()
)

print("\nChurn distribution:")
print(model_data["churned"].value_counts())

print("\nSaved to:", output_file)



# ==========================================
# TRAIN / VALIDATION / TEST SPLIT
# ==========================================

from sklearn.model_selection import train_test_split

# Separate features and target
# Remove leakage columns and identifiers
leakage_columns = [
    "closure_request_logged",
    "next_cycle_recharge_inr",
    "subscriber_id",
    "last_success_date"
]

X = model_data.drop(
    columns=leakage_columns + ["churned"]
)

y = model_data["churned"]

# First split: 80% train+validation, 20% test
X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Second split: 75% train, 25% validation
# This gives 60% train, 20% validation, 20% test overall
X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    stratify=y_train_val,
    random_state=42
)

# Display split results
print("\n========== DATA SPLIT RESULTS ==========")

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Test rows:", len(X_test))

print("\nTraining churn counts:")
print(y_train.value_counts().sort_index().to_dict())

print("\nValidation churn counts:")
print(y_val.value_counts().sort_index().to_dict())

print("\nTest churn counts:")
print(y_test.value_counts().sort_index().to_dict())

print("\nFeature columns:", X.columns.tolist())
print("Number of features:", X.shape[1])


# ==========================================
# PREPROCESSING PIPELINE
# ==========================================

# Numeric features
numeric_features = [
    "tenure_months",
    "age",
    "add_on_count",
    "monthly_recharge_inr",
    "hours_watched_per_week",
    "hd_hours_per_week",
    "sports_hours_per_week",
    "channels_watched",
    "support_calls_90d",
    "n_success_6m",
    "n_failed_6m",
    "recency_days"
]

# Categorical features
categorical_features = [
    "city",
    "plan_id",
    "payment_mode",
    "auto_renew"
]

# Numeric preprocessing
numeric_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ]
)

# Categorical preprocessing
categorical_transformer = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]
)

# Combine both preprocessors
preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ]
)

print("\n========== PREPROCESSING PIPELINE ==========")
print("Numeric features:", len(numeric_features))
print("Categorical features:", len(categorical_features))
print("Total input features:", len(numeric_features) + len(categorical_features))


# ==========================================
# FIT PREPROCESSOR ON TRAINING DATA ONLY
# ==========================================

X_train_processed = preprocessor.fit_transform(X_train)

X_val_processed = preprocessor.transform(X_val)

X_test_processed = preprocessor.transform(X_test)

print("\n========== TRANSFORMED DATA ==========")
print("Training transformed shape:", X_train_processed.shape)
print("Validation transformed shape:", X_val_processed.shape)
print("Test transformed shape:", X_test_processed.shape)

print("\nMissing values after preprocessing:")
print("Training:", X_train_processed.shape)
print("Validation:", X_val_processed.shape)
print("Test:", X_test_processed.shape)


# ==========================================
# MODEL TRAINING
# ==========================================

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

# Logistic Regression
lr_model = LogisticRegression(
    C=1,
    max_iter=1000,
    random_state=42
)

lr_model.fit(X_train_processed, y_train)

# Random Forest
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=5,
    max_features=5,
    random_state=42
)

rf_model.fit(X_train_processed, y_train)


# ==========================================
# VALIDATION PERFORMANCE
# ==========================================

def evaluate_model(model, X_data, y_data, model_name):

    predictions = model.predict(X_data)

    print(f"\n========== {model_name} ==========")

    print("Accuracy:", accuracy_score(y_data, predictions))
    print("Precision:", precision_score(y_data, predictions))
    print("Recall:", recall_score(y_data, predictions))
    print("F1 Score:", f1_score(y_data, predictions))


evaluate_model(
    lr_model,
    X_val_processed,
    y_val,
    "LOGISTIC REGRESSION"
)

evaluate_model(
    rf_model,
    X_val_processed,
    y_val,
    "RANDOM FOREST"
)


# ==========================================
# HYPERPARAMETER TUNING
# ==========================================

# 5-fold Stratified Cross Validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# Logistic Regression Pipeline
lr_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(max_iter=1000, random_state=42))
    ]
)

lr_param_grid = {
    "classifier__C": [0.01, 0.1, 1, 10, 100]
}

lr_grid = GridSearchCV(
    estimator=lr_pipeline,
    param_grid=lr_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

print("\n========== LOGISTIC REGRESSION TUNING ==========")

lr_grid.fit(X_train, y_train)

print("Best parameters:", lr_grid.best_params_)
print("Best CV F1 Score:", lr_grid.best_score_)


# Random Forest Pipeline
rf_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(random_state=42))
    ]
)

rf_param_grid = {
    "classifier__n_estimators": [50, 100, 150],
    "classifier__max_depth": [3, 4, 5, 6, 8],
    "classifier__max_features": [3, 4, 5]
}

rf_grid = GridSearchCV(
    estimator=rf_pipeline,
    param_grid=rf_param_grid,
    scoring="f1",
    cv=cv,
    n_jobs=-1
)

print("\n========== RANDOM FOREST TUNING ==========")

rf_grid.fit(X_train, y_train)

print("Best parameters:", rf_grid.best_params_)
print("Best CV F1 Score:", rf_grid.best_score_)


# ==========================================
# THRESHOLD AND BUSINESS COST OPTIMIZATION
# ==========================================

from sklearn.metrics import confusion_matrix

def find_best_threshold(model, X_validation, y_validation, model_name):

    probabilities = model.predict_proba(X_validation)[:, 1]

    results = []

    thresholds = [
        0.10, 0.15, 0.20, 0.25, 0.30,
        0.35, 0.40, 0.45, 0.50, 0.55,
        0.60, 0.65, 0.70, 0.75, 0.80,
        0.85, 0.90
    ]

    for threshold in thresholds:

        predictions = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_validation,
            predictions,
            labels=[0, 1]
        ).ravel()

        cost = (1200 * fn) + (300 * fp)

        results.append({
            "threshold": threshold,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp,
            "cost": cost
        })

    best_result = min(results, key=lambda x: x["cost"])

    print(f"\n========== {model_name} THRESHOLD RESULTS ==========")

    for result in results:
        print(result)

    print("\nBest threshold:", best_result["threshold"])
    print("Minimum validation cost: INR", best_result["cost"])

    return best_result


lr_best = find_best_threshold(
    lr_grid.best_estimator_,
    X_val,
    y_val,
    "LOGISTIC REGRESSION"
)

rf_best = find_best_threshold(
    rf_grid.best_estimator_,
    X_val,
    y_val,
    "RANDOM FOREST"
)

print("\n========== MODEL SELECTION ==========")

if lr_best["cost"] < rf_best["cost"]:
    selected_model = lr_grid.best_estimator_
    selected_threshold = lr_best["threshold"]
    selected_model_name = "Logistic Regression"

else:
    selected_model = rf_grid.best_estimator_
    selected_threshold = rf_best["threshold"]
    selected_model_name = "Random Forest"

print("Selected model:", selected_model_name)
print("Selected threshold:", selected_threshold)
print("Validation cost:", min(lr_best["cost"], rf_best["cost"]))



# ==========================================
# FINAL TEST EVALUATION
# ==========================================

print("\n========== FINAL TEST EVALUATION ==========")

# Predict churn probabilities on untouched test data
test_probabilities = selected_model.predict_proba(X_test)[:, 1]

# Apply the threshold selected using validation data
test_predictions = (
    test_probabilities >= selected_threshold
).astype(int)

# Confusion matrix
tn, fp, fn, tp = confusion_matrix(
    y_test,
    test_predictions,
    labels=[0, 1]
).ravel()

# Calculate metrics
test_accuracy = accuracy_score(y_test, test_predictions)
test_precision = precision_score(
    y_test, test_predictions, zero_division=0
)
test_recall = recall_score(
    y_test, test_predictions, zero_division=0
)
test_f1 = f1_score(
    y_test, test_predictions, zero_division=0
)

# Business cost
test_cost = (1200 * fn) + (300 * fp)

print("Selected model:", selected_model_name)
print("Selected threshold:", selected_threshold)

print("\nConfusion Matrix:")
print("TN:", tn)
print("FP:", fp)
print("FN:", fn)
print("TP:", tp)

print("\nTest Metrics:")
print("Accuracy:", test_accuracy)
print("Precision:", test_precision)
print("Recall:", test_recall)
print("F1 Score:", test_f1)

print("\nBusiness Cost:")
print("Test cost: INR", test_cost)

# Compare against simple business baselines
no_action_cost = 1200 * int(y_test.sum())
offer_all_cost = 300 * int((y_test == 0).sum())

print("\nBaseline costs:")
print("No action cost: INR", no_action_cost)
print("Offer all customers cost: INR", offer_all_cost)

print("\nAssignment acceptance checks:")
print("Cost <= 74160:", test_cost <= 74160)
print("Recall >= 0.55:", test_recall >= 0.55)
print("F1 >= 0.50:", test_f1 >= 0.50)




# ==========================================
# FEATURE IMPORTANCE - RANDOM FOREST
# ==========================================

print("\n========== RANDOM FOREST FEATURE IMPORTANCE ==========")

feature_names = selected_model.named_steps[
    "preprocessor"
].get_feature_names_out()

rf_importances = selected_model.named_steps[
    "classifier"
].feature_importances_

importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": rf_importances
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print("\nTop 5 Important Features:")
print(importance_df.head(5).to_string(index=False))


# ==========================================
# LOGISTIC REGRESSION COEFFICIENTS
# ==========================================

print("\n========== LOGISTIC REGRESSION COEFFICIENTS ==========")

lr_pipeline_best = lr_grid.best_estimator_

lr_feature_names = lr_pipeline_best.named_steps[
    "preprocessor"
].get_feature_names_out()

lr_coefficients = lr_pipeline_best.named_steps[
    "classifier"
].coef_[0]

coefficient_df = pd.DataFrame({
    "feature": lr_feature_names,
    "coefficient": lr_coefficients
})

print("\nTop positive coefficients:")
print(
    coefficient_df.sort_values(
        by="coefficient",
        ascending=False
    ).head(5).to_string(index=False)
)

print("\nTop negative coefficients:")
print(
    coefficient_df.sort_values(
        by="coefficient",
        ascending=True
    ).head(5).to_string(index=False)
)


# ==========================================
# SAVE MODEL
# ==========================================

import joblib

output_dir = Path("outputs")
output_dir.mkdir(exist_ok=True)

model_path = output_dir / "churn_model.joblib"

joblib.dump(selected_model, model_path)

print("\nModel saved to:", model_path)


# ==========================================
# RELOAD AND VERIFY MODEL
# ==========================================

loaded_model = joblib.load(model_path)

reloaded_probabilities = loaded_model.predict_proba(X_test)[:, 1]

reloaded_predictions = (
    reloaded_probabilities >= selected_threshold
).astype(int)

print("\n========== MODEL RELOAD VERIFICATION ==========")

print(
    "Predictions identical:",
    all(reloaded_predictions == test_predictions)
)


# ==========================================
# SAVE TEST SCORES
# ==========================================

test_scores = pd.DataFrame({
    "subscriber_id": model_data.loc[X_test.index, "subscriber_id"].values,
    "churn_probability": test_probabilities,
    "churned": y_test.values
})

scores_path = output_dir / "test_scores.csv"

test_scores.to_csv(scores_path, index=False)

print("\nTest scores saved to:", scores_path)
print("Test scores shape:", test_scores.shape)
print("\nFirst 5 test scores:")
print(test_scores.head())










