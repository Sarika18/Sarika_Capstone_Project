import json
import os
import pandas as pd
import numpy as np

from helpers import load_csv, drop_exact_duplicates

# Paths
RAW_DATA_PATH = "data/restaurants_raw.csv"
CLEAN_DATA_PATH = "data/restaurants_clean.csv"
OUTPUTS_DIR = "outputs"
FINGERPRINT_PATH = os.path.join(OUTPUTS_DIR, "fingerprint.txt")
PART_A_SUMMARY_PATH = os.path.join(OUTPUTS_DIR, "part_a_summary.json")

# Pinned scope & standardisation mappings
TIER_1_CITIES = {
    "Mumbai",
    "Delhi",
    "Bengaluru",
    "Hyderabad",
    "Chennai",
    "Kolkata",
    "Pune",
    "Ahmedabad",
}

CITY_MAP = {
    # Tier-1 standardisations
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad",
    "chennai": "Chennai",
    "madras": "Chennai",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata",
    "pune": "Pune",
    "ahmedabad": "Ahmedabad",
    # Tier-2 (out-of-scope, kept until Step 6)
    "jaipur": "Jaipur",
    "lucknow": "Lucknow",
    "indore": "Indore",
    "kochi": "Kochi",
}

CUISINE_MAP = {
    "north indian": "North Indian",
    "north-indian": "North Indian",
    "south indian": "South Indian",
    "south-indian": "South Indian",
    "chinese": "Chinese",
    "fast food": "Fast Food",
    "fastfood": "Fast Food",
    "fast-food": "Fast Food",
    "biryani": "Biryani",
    "desserts": "Desserts",
    "dessert": "Desserts",
    "beverages": "Beverages",
    "street food": "Street Food",
    "street-food": "Street Food",
    "streetfood": "Street Food",
    "italian": "Italian",
    "continental": "Continental",
    "mexican": "Mexican",
    "bakery": "Bakery",
    "pizza": "Pizza",
    "burgers": "Burgers",
    "healthy": "Healthy",
}


def standardise_text(val: str) -> str:
    """Normalize whitespace and casing for dictionary lookup."""
    if pd.isna(val):
        return ""
    return " ".join(str(val).strip().lower().split())


def assign_price_tier(price: float) -> str:
    """Bucket price_for_two into the 4 pinned price tiers."""
    if price < 300:
        return "Budget"
    elif price < 600:
        return "Mid"
    elif price < 1000:
        return "Premium"
    else:
        return "Luxe"


def main():
    os.makedirs(OUTPUTS_DIR, exist_ok=True)

    # 1. Load raw CSV and record fingerprint before any changes
    df_raw = load_csv(RAW_DATA_PATH)
    raw_rows = len(df_raw)
    raw_sum_monthly_orders = int(pd.to_numeric(df_raw["monthly_orders"], errors="coerce").sum())
    raw_sum_price_for_two = int(pd.to_numeric(df_raw["price_for_two"], errors="coerce").sum())

    # Save fingerprint.txt
    fingerprint_text = (
        f"restaurants_raw.csv rows = {raw_rows}\n"
        f"sum of monthly_orders = {raw_sum_monthly_orders}\n"
        f"sum of price_for_two = {raw_sum_price_for_two}\n"
    )
    with open(FINGERPRINT_PATH, "w", encoding="utf-8") as f:
        f.write(fingerprint_text)

    # Drop exact duplicates (keep first)
    df = drop_exact_duplicates(df_raw).copy()
    dedup_rows = len(df)
    exact_duplicates_dropped = raw_rows - dedup_rows

    # Coerce numeric columns for audit & cleaning
    df["price_for_two"] = pd.to_numeric(df["price_for_two"], errors="coerce")
    df["rating"] = pd.to_numeric(df["rating"], errors="coerce")
    df["rating_count"] = pd.to_numeric(df["rating_count"], errors="coerce")
    df["monthly_orders"] = pd.to_numeric(df["monthly_orders"], errors="coerce")

    # 2. Count defects on the de-duplicated dataset (all cities)
    defect_counts = {
        "exact_duplicates_dropped": int(exact_duplicates_dropped),
        "blank_rating": int(df["rating"].isna().sum()),
        "rating_gt_5": int((df["rating"] > 5).sum()),
        "price_for_two_gt_3000": int((df["price_for_two"] > 3000).sum()),
        "monthly_orders_lt_0": int((df["monthly_orders"] < 0).sum()),
        "raw_distinct_city_spellings": int(df["city"].nunique(dropna=True)),
        "raw_distinct_cuisine_spellings": int(df["cuisine"].nunique(dropna=True)),
    }

    # 3. Standardise city, cuisine, and is_chain
    df["city"] = df["city"].apply(
        lambda x: CITY_MAP.get(standardise_text(x), str(x).strip().title())
    )
    df["cuisine"] = df["cuisine"].apply(
        lambda x: CUISINE_MAP.get(standardise_text(x), str(x).strip().title())
    )
    df["is_chain"] = df["is_chain"].apply(
        lambda x: 1 if standardise_text(x) in {"yes", "y"} else 0
    )

    distinct_cities_after = int(df["city"].nunique())
    distinct_cuisines_after = int(df["cuisine"].nunique())

    assert distinct_cities_after == 12, (
        f"Expected 12 distinct cities before filtering, got {distinct_cities_after}: "
        f"{sorted(df['city'].unique())}"
    )
    assert distinct_cuisines_after == 12, (
        f"Expected 12 distinct cuisines, got {distinct_cuisines_after}: "
        f"{sorted(df['cuisine'].unique())}"
    )

    # 4. Compute valid medians on de-duplicated table (all cities) & replace impossible values
    median_price_valid = float(df.loc[df["price_for_two"] <= 3000, "price_for_two"].median())
    median_rating_valid = float(df.loc[df["rating"] <= 5, "rating"].median())
    median_orders_valid = float(df.loc[df["monthly_orders"] >= 0, "monthly_orders"].median())

    df.loc[df["price_for_two"] > 3000, "price_for_two"] = median_price_valid
    df.loc[df["rating"] > 5, "rating"] = median_rating_valid
    df.loc[df["monthly_orders"] < 0, "monthly_orders"] = median_orders_valid

    # 5. Compute mean_rating_observed (after step 4) and fill blank ratings
    mean_rating_observed = float(df["rating"].mean())  # pandas mean skips NaN
    df["rating"] = df["rating"].fillna(mean_rating_observed)

    # 6. Filter to the 8 Tier-1 cities only
    rows_before_tier1_filter = len(df)
    df_clean = df[df["city"].isin(TIER_1_CITIES)].copy()
    out_of_scope_tier2_dropped = rows_before_tier1_filter - len(df_clean)

    # 7. Create price_tier column
    df_clean["price_tier"] = df_clean["price_for_two"].apply(assign_price_tier)

    # Save cleaned dataset
    df_clean.to_csv(CLEAN_DATA_PATH, index=False)

    # Save Part A summary JSON with all pinned audit keys
    summary = {
        "fingerprint": {
            "raw_rows": raw_rows,
            "sum_monthly_orders": raw_sum_monthly_orders,
            "sum_price_for_two": raw_sum_price_for_two,
        },
        "row_counts": {
            "raw_rows": raw_rows,
            "dedup_rows": dedup_rows,
            "out_of_scope_tier2_dropped": int(out_of_scope_tier2_dropped),
            "clean_tier1_rows": int(len(df_clean)),
        },
        "defects": defect_counts,
        "standardisation_checks": {
            "distinct_cities_all_scope": distinct_cities_after,
            "distinct_cuisines": distinct_cuisines_after,
            "distinct_cities_tier1": int(df_clean["city"].nunique()),
        },
        "imputation_values": {
            "median_price_for_two_valid": round(median_price_valid, 2),
            "median_rating_valid": round(median_rating_valid, 4),
            "median_monthly_orders_valid": round(median_orders_valid, 2),
            "mean_rating_observed": round(mean_rating_observed, 4),
        },
        "price_tier_counts": df_clean["price_tier"].value_counts().to_dict(),
    }

    with open(PART_A_SUMMARY_PATH, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("Part A completed successfully.")
    print(fingerprint_text.strip())
    print(f"Clean Tier-1 rows saved to {CLEAN_DATA_PATH}: {len(df_clean)}")
    print(f"Summary saved to {PART_A_SUMMARY_PATH}")


if __name__ == "__main__":
    main()
