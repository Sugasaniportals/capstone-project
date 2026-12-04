"""part_a.py -- Part A: Data Foundation (Audit, Clean, Store, Query)."""
import os
import shutil
import sqlite3
import pandas as pd

RAW_DIR = os.path.join("data", "raw")
CLEAN_DIR = os.path.join("data", "clean")
DB_PATH = os.path.join("data", "tataplay.db")
SQL_PATH = os.path.join("sql", "queries.sql")

CITY_MAP = {
    "chennai": "Chennai",
    "madras": "Chennai",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
}

AUTO_RENEW_MAP = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No",
}


def audit_dataframe(df: pd.DataFrame, name: str) -> None:
    """Print shape, dtypes, and missing counts/percentages for a raw dataframe."""
    print(f"\n=== RAW AUDIT: {name} ===")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} cols")
    print("\nColumn types & missing values:")
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing_count": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    print(summary.to_string())


def main() -> None:
    os.makedirs(CLEAN_DIR, exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load and audit raw tables (keep_default_na=True treats "" as NaN)
    # ------------------------------------------------------------------
    subs_raw = pd.read_csv(os.path.join(RAW_DIR, "subscribers.csv"))
    rech_raw = pd.read_csv(os.path.join(RAW_DIR, "recharges.csv"))
    plans_raw = pd.read_csv(os.path.join(RAW_DIR, "plans.csv"))

    audit_dataframe(subs_raw, "subscribers.csv")
    audit_dataframe(rech_raw, "recharges.csv")

    sub_dups = int(subs_raw.duplicated().sum())
    sub_distinct_ids = int(subs_raw["subscriber_id"].nunique())
    age_blank = int(subs_raw["age"].isna().sum())
    age_out = int(((subs_raw["age"] < 10) | (subs_raw["age"] > 100)).sum())
    pay_blank = int(subs_raw["payment_mode"].isna().sum())
    city_raw_distinct = int(subs_raw["city"].nunique(dropna=True))
    auto_raw_distinct = int(subs_raw["auto_renew"].nunique(dropna=True))
    nxt_blank = int(subs_raw["next_cycle_recharge_inr"].isna().sum())

    print("\n--- Subscribers Audit Checkpoints ---")
    print(f"Rows: {len(subs_raw)}")
    print(f"Exact duplicate rows: {sub_dups}")
    print(f"Distinct subscriber_id: {sub_distinct_ids}")
    print(f"Blank age: {age_blank}")
    print(f"Age outside 10-100: {age_out}")
    print(f"Blank payment_mode: {pay_blank}")
    print(f"Distinct raw city spellings: {city_raw_distinct}")
    print(f"Distinct raw auto_renew spellings: {auto_raw_distinct}")
    print(f"Blank next_cycle_recharge_inr: {nxt_blank}")

    rech_dups = int(rech_raw.duplicated().sum())
    rech_distinct_ids = int(rech_raw["recharge_id"].nunique())
    amt_numeric_raw = pd.to_numeric(rech_raw["amount_inr"], errors="coerce")
    amt_non_numeric = int(amt_numeric_raw.isna().sum())
    status_raw_distinct = int(rech_raw["status"].nunique(dropna=True))
    valid_sids = set(subs_raw["subscriber_id"].dropna())
    orphan_recharges = int((~rech_raw["subscriber_id"].isin(valid_sids)).sum())

    print("\n--- Recharges Audit Checkpoints ---")
    print(f"Rows: {len(rech_raw)}")
    print(f"Exact duplicate rows: {rech_dups}")
    print(f"Distinct recharge_id: {rech_distinct_ids}")
    print(f"Non-numeric amount_inr: {amt_non_numeric}")
    print(f"Distinct raw status spellings: {status_raw_distinct}")
    print(f"Rows with unknown subscriber_id: {orphan_recharges}")

    # ------------------------------------------------------------------
    # 2. Clean subscribers (do NOT fill missing values)
    # ------------------------------------------------------------------
    subs = subs_raw.drop_duplicates().copy()
    subs_dedup_removed = len(subs_raw) - len(subs)

    city_before = subs["city"].copy()
    subs["city"] = subs["city"].astype(str).str.strip().str.lower().map(CITY_MAP)
    assert subs["city"].isna().sum() == 0, "Unmapped city found"
    city_changed = int((city_before != subs["city"]).sum())

    auto_before = subs["auto_renew"].copy()
    subs["auto_renew"] = subs["auto_renew"].astype(str).str.strip().str.lower().map(AUTO_RENEW_MAP)
    assert subs["auto_renew"].isna().sum() == 0, "Unmapped auto_renew found"
    auto_changed = int((auto_before != subs["auto_renew"]).sum())

    out_of_range_mask = (subs["age"] < 10) | (subs["age"] > 100)
    age_nulled = int(out_of_range_mask.sum())
    subs.loc[out_of_range_mask, "age"] = pd.NA

    print("\n=== CLEAN SUBSCRIBERS ===")
    print(f"Removed exact duplicates: {subs_dedup_removed} (remaining: {len(subs)})")
    print(f"City spellings standardized: {city_changed} rows changed")
    print("City distribution:")
    print(subs["city"].value_counts().to_string())
    print(f"auto_renew standardized: {auto_changed} rows changed")
    print("auto_renew distribution:")
    print(subs["auto_renew"].value_counts().to_string())
    print(f"Age values outside 10-100 set to NaN: {age_nulled}")
    print(f"Missing age remaining: {int(subs['age'].isna().sum())}")
    print(f"Missing payment_mode remaining: {int(subs['payment_mode'].isna().sum())}")
    churn_count = int(subs["churned"].sum())
    print(f"Churned subscribers: {churn_count} ({churn_count / len(subs) * 100:.2f}%)")

    # ------------------------------------------------------------------
    # 3. Clean recharges
    # ------------------------------------------------------------------
    rech = rech_raw.drop_duplicates().copy()
    rech_dedup_removed = len(rech_raw) - len(rech)

    clean_sids = set(subs["subscriber_id"])
    orphan_mask = ~rech["subscriber_id"].isin(clean_sids)
    rech_orphan_removed = int(orphan_mask.sum())
    rech = rech[~orphan_mask].copy()

    status_before = rech["status"].copy()
    rech["status"] = rech["status"].astype(str).str.strip().str.lower()
    status_changed = int((status_before != rech["status"]).sum())

    parsed_amt = pd.to_numeric(rech["amount_inr"], errors="coerce")
    bad_amt_mask = parsed_amt.isna()
    rebuilt_count = int(bad_amt_mask.sum())
    sub_monthly = subs.set_index("subscriber_id")["monthly_recharge_inr"]
    parsed_amt.loc[bad_amt_mask] = rech.loc[bad_amt_mask, "subscriber_id"].map(sub_monthly)
    assert parsed_amt.isna().sum() == 0, "Failed to rebuild some amount_inr values"
    rech["amount_inr"] = parsed_amt.astype(int)

    parsed_dates = pd.to_datetime(rech["recharge_date"], format="%Y-%m-%d", errors="raise")
    rech["recharge_date"] = parsed_dates.dt.strftime("%Y-%m-%d")

    print("\n=== CLEAN RECHARGES ===")
    print(f"Removed exact duplicates: {rech_dedup_removed}")
    print(f"Removed orphan subscriber rows: {rech_orphan_removed} (remaining: {len(rech)})")
    print(f"Status lower-cased: {status_changed} rows changed")
    print("Status distribution:")
    print(rech["status"].value_counts().to_string())
    print(f"Amounts rebuilt from monthly_recharge_inr: {rebuilt_count}")
    total_success_amt = int(rech.loc[rech["status"] == "success", "amount_inr"].sum())
    print(f"Total successful recharge amount: INR {total_success_amt:,}")

    # Save clean CSVs
    subs.to_csv(os.path.join(CLEAN_DIR, "subscribers.csv"), index=False)
    rech.to_csv(os.path.join(CLEAN_DIR, "recharges.csv"), index=False)
    shutil.copyfile(os.path.join(RAW_DIR, "plans.csv"), os.path.join(CLEAN_DIR, "plans.csv"))
    print(f"\nSaved clean CSVs to {CLEAN_DIR}/")

    # ------------------------------------------------------------------
    # 4. Store in SQLite & run sql/queries.sql
    # ------------------------------------------------------------------
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)
    with sqlite3.connect(DB_PATH) as conn:
        subs.to_sql("subscribers", conn, if_exists="replace", index=False)
        rech.to_sql("recharges", conn, if_exists="replace", index=False)
        plans_raw.to_sql("plans", conn, if_exists="replace", index=False)

        with open(SQL_PATH, "r", encoding="utf-8") as f:
            sql_text = f.read()

        statements = [stmt.strip() for stmt in sql_text.split(";") if stmt.strip()]
        assert len(statements) == 4, f"Expected 4 SQL queries, found {len(statements)}"

        q1 = pd.read_sql_query(statements[0], conn)
        q2 = pd.read_sql_query(statements[1], conn)
        q3 = pd.read_sql_query(statements[2], conn)
        q4 = pd.read_sql_query(statements[3], conn)

    print("\n=== SQL QUERY RESULTS ===")
    print("\n--- Q1: Revenue by plan ---")
    print(q1.to_string(index=False))

    # Confirm one row (Premium) with pandas groupby
    merged = (
        rech[rech["status"] == "success"]
        .merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id", how="inner")
        .merge(plans_raw[["plan_id", "plan_name"]], on="plan_id", how="inner")
    )
    pd_q1 = (
        merged.groupby("plan_name", as_index=False)
        .agg(
            total_revenue_inr=("amount_inr", "sum"),
            avg_recharge_inr=("amount_inr", "mean"),
            distinct_subscribers=("subscriber_id", "nunique"),
        )
        .sort_values("total_revenue_inr", ascending=False)
    )
    pd_q1["avg_recharge_inr"] = pd_q1["avg_recharge_inr"].round(2)
    print("\nPandas groupby confirmation (top row):")
    print(pd_q1.head(1).to_string(index=False))

    print("\n--- Q2: Subscribers who never successfully recharged ---")
    print(f"Total count: {len(q2)}")
    print(f"With tenure_months = 0: {int((q2['tenure_months'] == 0).sum())}")

    print("\n--- Q3: City rank = 1 counts ---")
    rank1_counts = q3[q3["rnk"] == 1].groupby("city")["subscriber_id"].count()
    print(rank1_counts.to_string())
    rownum1_counts = q3[q3["row_num"] == 1].groupby("city")["subscriber_id"].count()
    print("ROW_NUMBER() = 1 counts per city:")
    print(rownum1_counts.to_string())
    print("\nKolkata first 4 rows:")
    print(q3[q3["city"] == "Kolkata"].head(4).to_string(index=False))

    print("\n--- Q4: Running total for TP00010 ---")
    print(q4.to_string(index=False))


if __name__ == "__main__":
    main()
