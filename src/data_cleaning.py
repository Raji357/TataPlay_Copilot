
import pandas as pd
from pathlib import Path
import sqlite3

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

RAW_DIR = BASE_DIR / "data" / "raw"
CLEAN_DIR = BASE_DIR / "data" / "clean"

CLEAN_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD RAW DATA
# --------------------------------------------------

subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")
recharges = pd.read_csv(RAW_DIR / "recharges.csv")
plans = pd.read_csv(RAW_DIR / "plans.csv")

print("\n========== RAW DATA LOADED ==========")
print("Subscribers:", subscribers.shape)
print("Recharges:", recharges.shape)
print("Plans:", plans.shape)

# --------------------------------------------------
# 3. AUDIT FUNCTION
# --------------------------------------------------

def audit_data(df, name):
    print(f"\n========== {name} AUDIT ==========")

    print("\nShape:")
    print(df.shape)

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    missing_count = df.isnull().sum()
    missing_percent = (missing_count / len(df)) * 100

    audit = pd.DataFrame({
        "missing_count": missing_count,
        "missing_percentage": missing_percent.round(2)
    })

    print(audit)


audit_data(subscribers, "SUBSCRIBERS")
audit_data(recharges, "RECHARGES")

# --------------------------------------------------
# 3A. ADDITIONAL RAW DATA AUDIT
# --------------------------------------------------

print("\n========== ADDITIONAL RAW AUDIT ==========")

print("\nSUBSCRIBERS AUDIT DETAILS")

print("Exact duplicate rows:",
      pd.read_csv(RAW_DIR / "subscribers.csv").duplicated().sum())

print("Distinct subscriber IDs:",
      subscribers["subscriber_id"].nunique())

print("Raw city spellings:",
      pd.read_csv(RAW_DIR / "subscribers.csv")["city"].nunique())

print("Raw auto_renew spellings:",
      pd.read_csv(RAW_DIR / "subscribers.csv")["auto_renew"].nunique())

print("Invalid ages outside 10-100:",
      ((pd.to_numeric(
          pd.read_csv(RAW_DIR / "subscribers.csv")["age"],
          errors="coerce"
      ) < 10) |
       (pd.to_numeric(
          pd.read_csv(RAW_DIR / "subscribers.csv")["age"],
          errors="coerce"
      ) > 100)).sum())

print("\nRECHARGES AUDIT DETAILS")

raw_recharges = pd.read_csv(RAW_DIR / "recharges.csv")
raw_subscribers = pd.read_csv(RAW_DIR / "subscribers.csv")

print("Exact duplicate rows:",
      raw_recharges.duplicated().sum())

print("Distinct recharge IDs:",
      raw_recharges["recharge_id"].nunique())

print("Non-numeric recharge amounts:",
      pd.to_numeric(
          raw_recharges["amount_inr"],
          errors="coerce"
      ).isna().sum())

print("Raw status spellings:",
      raw_recharges["status"].nunique())

print("Orphan subscriber IDs:",
      (~raw_recharges["subscriber_id"].isin(
          raw_subscribers["subscriber_id"]
      )).sum())

# --------------------------------------------------
# 4. CLEAN SUBSCRIBERS
# --------------------------------------------------

print("\n========== CLEANING SUBSCRIBERS ==========")

# Remove exact duplicate rows
before = len(subscribers)

subscribers = subscribers.drop_duplicates().copy()

print("Duplicate subscriber rows removed:", before - len(subscribers))

# Standardise city names
city_mapping = {
    "bangalore": "Bengaluru",
    "bombay": "Mumbai",
    "madras": "Chennai",
    "calcutta": "Kolkata",
    "new delhi": "Delhi",
    "hyd": "Hyderabad"
}

subscribers["city"] = (
    subscribers["city"]
    .astype("string")
    .str.strip()
    .str.lower()
    .replace(city_mapping)
    .str.title()
)

# Correct Bengaluru capitalization
subscribers["city"] = subscribers["city"].replace({
    "Bengaluru": "Bengaluru"
})

# Standardise auto_renew
subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .astype("string")
    .str.strip()
    .str.lower()
    .map({
        "yes": "Yes",
        "y": "Yes",
        "no": "No",
        "n": "No"
    })
)

# Convert age to numeric
subscribers["age"] = pd.to_numeric(
    subscribers["age"],
    errors="coerce"
)

# Invalid ages become missing values
invalid_age = (
    (subscribers["age"] < 10) |
    (subscribers["age"] > 100)
)

print("Invalid ages changed to missing:", invalid_age.sum())

subscribers.loc[invalid_age, "age"] = pd.NA

# Do not fill missing values in Part A

print("\nClean subscribers shape:", subscribers.shape)
print("\nCity counts:")
print(subscribers["city"].value_counts())

print("\nAuto renew counts:")
print(subscribers["auto_renew"].value_counts())

print("\nMissing age:", subscribers["age"].isna().sum())
print("Missing payment mode:", subscribers["payment_mode"].isna().sum())
print("Churned subscribers:", subscribers["churned"].sum())

# --------------------------------------------------
# 5. CLEAN RECHARGES
# --------------------------------------------------

print("\n========== CLEANING RECHARGES ==========")

# Remove exact duplicate recharge rows
before = len(recharges)

recharges = recharges.drop_duplicates().copy()

print("Duplicate recharge rows removed:", before - len(recharges))

# Remove recharge rows with unknown subscribers
valid_ids = set(subscribers["subscriber_id"])

before = len(recharges)

recharges = recharges[
    recharges["subscriber_id"].isin(valid_ids)
].copy()

print("Orphan recharge rows removed:", before - len(recharges))

# Standardise status
recharges["status"] = (
    recharges["status"]
    .astype("string")
    .str.strip()
    .str.lower()
)

# Convert recharge amount to numeric
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

# Rebuild amounts that could not be converted
monthly_amounts = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

bad_amounts = recharges["amount_inr"].isna()

print("Recharge amounts to rebuild:", bad_amounts.sum())

recharges.loc[bad_amounts, "amount_inr"] = (
    recharges.loc[bad_amounts, "subscriber_id"]
    .map(monthly_amounts)
)

# Parse recharge date
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

# --------------------------------------------------
# 6. SAVE CLEAN CSV FILES
# --------------------------------------------------

subscribers.to_csv(
    CLEAN_DIR / "subscribers.csv",
    index=False
)

recharges.to_csv(
    CLEAN_DIR / "recharges.csv",
    index=False
)

plans.to_csv(
    CLEAN_DIR / "plans.csv",
    index=False
)

print("\n========== CLEAN FILES SAVED ==========")

print("Subscribers:", len(subscribers))
print("Recharges:", len(recharges))
print("Plans:", len(plans))

print("\nRecharge status counts:")
print(recharges["status"].value_counts())

successful_total = recharges.loc[
    recharges["status"] == "success",
    "amount_inr"
].sum()

print("\nTotal successful recharge amount:", successful_total)

# --------------------------------------------------
# 7. CREATE SQLITE DATABASE
# --------------------------------------------------

DB_PATH = BASE_DIR / "data" / "tataplay.db"

with sqlite3.connect(DB_PATH) as connection:

    subscribers.to_sql(
        "subscribers",
        connection,
        if_exists="replace",
        index=False
    )

    recharges.to_sql(
        "recharges",
        connection,
        if_exists="replace",
        index=False
    )

    plans.to_sql(
        "plans",
        connection,
        if_exists="replace",
        index=False
    )

print("\n========== DATABASE CREATED ==========")
print(DB_PATH)

print("\nPART A DATA CLEANING COMPLETED SUCCESSFULLY!")
