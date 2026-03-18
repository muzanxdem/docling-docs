"""
Data cleaning script for data.csv.
Applies: fix types -> normalize dates -> standardize city -> handle missing
         -> detect outliers -> remove duplicates.
Output: data_cleaned.csv
"""
import json
import pandas as pd
from pathlib import Path

INPUT_PATH = Path(__file__).parent / "data.csv"
OUTPUT_PATH = Path(__file__).parent / "data_cleaned.csv"
DEBUG_LOG = Path(__file__).parent / ".cursor" / "debug-f66d51.log"

# Word-to-number for age (plan: map "thirty" -> 30)
AGE_WORDS = {"thirty": 30, "twenty": 20, "twenty-nine": 29, "forty": 40, "forty-five": 45, "thirty-four": 34}

# City standardization: KL and variants -> "Kuala Lumpur" (keys lowercase for lookup)
CITY_MAP = {
    "kl": "Kuala Lumpur",
    "kuala lumpur": "Kuala Lumpur",
}


def fix_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """Coerce age (word 'thirty' -> 30), ensure id and purchase_amount are numeric."""
    # #region agent log
    try:
        with open(DEBUG_LOG, "a") as f:
            f.write(json.dumps({"hypothesisId": "H1", "location": "fix_data_types:entry", "message": "raw age values", "data": {"age_raw": df["age"].astype(str).tolist(), "age_dtype": str(df["age"].dtype)}, "timestamp": pd.Timestamp.now().value // 10**6}) + "\n")
    except Exception:
        pass
    # #endregion
    # id: integer
    df["id"] = pd.to_numeric(df["id"], errors="coerce").astype("Int64")
    # age: replace word numbers then coerce to numeric
    age_series = df["age"].astype(str).str.strip().str.lower()
    for word, num in AGE_WORDS.items():
        age_series = age_series.replace(word, str(num))
    df["age"] = pd.to_numeric(age_series.replace("", pd.NA).replace("nan", pd.NA), errors="coerce")
    # purchase_amount: numeric
    df["purchase_amount"] = pd.to_numeric(df["purchase_amount"], errors="coerce")
    # #region agent log
    try:
        with open(DEBUG_LOG, "a") as f:
            f.write(json.dumps({"hypothesisId": "H1,H5", "location": "fix_data_types:exit", "message": "age after conversion", "data": {"age_dtype": str(df["age"].dtype), "age_values": df["age"].tolist(), "is_numeric": pd.api.types.is_numeric_dtype(df["age"])}, "timestamp": pd.Timestamp.now().value // 10**6}) + "\n")
    except Exception:
        pass
    # #endregion
    return df


def normalize_dates(df: pd.DataFrame) -> pd.DataFrame:
    """Parse signup_date from YYYY-MM-DD, YYYY/MM/DD, DD-MM-YYYY; output ISO YYYY-MM-DD."""
    raw = df["signup_date"].astype(str).str.strip()
    # Try formats in order: ISO, slash, then day-first (DD-MM-YYYY)
    parsed = pd.Series(pd.NaT, index=df.index)
    for fmt in ["%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y"]:
        mask = parsed.isna()
        if not mask.any():
            break
        parsed = parsed.fillna(pd.to_datetime(raw[mask], format=fmt, errors="coerce"))
    df["signup_date"] = parsed.dt.strftime("%Y-%m-%d")
    return df


def standardize_city(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Trim whitespace; map KL / Kuala lumpur variants to 'Kuala Lumpur'. Returns (df, n_standardized)."""
    df["city"] = df["city"].astype(str).str.strip()
    lower = df["city"].str.lower()
    standardized = lower.isin(CITY_MAP) & lower.notna()
    n_standardized = int(standardized.sum())
    df["city"] = lower.map(CITY_MAP).fillna(df["city"])
    df["city"] = df["city"].replace("nan", "")
    return df, n_standardized


def handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Impute age with median; set missing city to 'Unknown'."""
    # #region agent log
    try:
        with open(DEBUG_LOG, "a") as f:
            f.write(json.dumps({"hypothesisId": "H1", "location": "handle_missing:entry", "message": "age before median", "data": {"age_dtype": str(df["age"].dtype), "is_numeric": pd.api.types.is_numeric_dtype(df["age"])}, "timestamp": pd.Timestamp.now().value // 10**6}) + "\n")
    except Exception:
        pass
    # #endregion
    # Coerce age to numeric so text values (e.g. missed word forms) become NaN and median() does not raise
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    if df["age"].isna().any():
        median_age = df["age"].median()
        df["age"] = df["age"].fillna(median_age)
    df["city"] = df["city"].fillna("Unknown").replace("", "Unknown")
    return df


def detect_outliers_purchase_amount(df: pd.DataFrame) -> tuple[pd.DataFrame, list[tuple[int, float]]]:
    """Detect outliers in purchase_amount using IQR (outside Q1 - 1.5*IQR, Q3 + 1.5*IQR). Returns (df, [(id, amount), ...])."""
    amounts = df["purchase_amount"].dropna()
    if len(amounts) < 4:
        return df, []
    q1, q3 = amounts.quantile(0.25), amounts.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (df["purchase_amount"] < lower) | (df["purchase_amount"] > upper)
    outliers = [(int(df.loc[i, "id"]), float(df.loc[i, "purchase_amount"])) for i in df.index[mask]]
    return df, outliers


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate rows (name, age, city, signup_date, purchase_amount), keep first. Renumber id 1..N."""
    key_cols = ["name", "age", "city", "signup_date", "purchase_amount"]
    df = df.drop_duplicates(subset=key_cols, keep="first").reset_index(drop=True)
    df["id"] = range(1, len(df) + 1)
    return df


def main() -> None:
    df = pd.read_csv(INPUT_PATH)
    n_before = len(df)

    # Track stats for summary
    n_age_filled = int(df["age"].isna().sum())
    n_duplicates_removed = 0

    df = fix_data_types(df)
    df = normalize_dates(df)
    df, n_city_standardized = standardize_city(df)
    df = handle_missing(df)
    df = remove_duplicates(df)
    n_after = len(df)
    n_duplicates_removed = n_before - n_after

    # Detect outliers on final dataset so reported ids match output file
    df, purchase_outliers = detect_outliers_purchase_amount(df)

    df.to_csv(OUTPUT_PATH, index=False)

    # Cleaning summary report
    print("Data cleaning summary")
    print("-" * 40)
    print(f"  Rows:           {n_before} -> {n_after} ({n_duplicates_removed} duplicate(s) removed)")
    print(f"  Age:            {n_age_filled} missing value(s) filled with median")
    print(f"  City:           {n_city_standardized} name(s) standardized (e.g. KL -> Kuala Lumpur)")
    print(f"  Dates:          signup_date converted to ISO (YYYY-MM-DD)")
    if purchase_outliers:
        print(f"  Outliers:       {len(purchase_outliers)} in purchase_amount (IQR method):")
        for row_id, amount in purchase_outliers:
            print(f"                  - id {row_id}: {amount}")
    else:
        print(f"  Outliers:       none detected in purchase_amount")
    print(f"  Output:         {OUTPUT_PATH}")


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        # #region agent log
        import traceback
        try:
            with open(DEBUG_LOG, "a") as f:
                f.write(json.dumps({"hypothesisId": "H2,H3", "location": "main:exception", "message": str(e), "data": {"type": type(e).__name__, "traceback": traceback.format_exc()}, "timestamp": pd.Timestamp.now().value // 10**6}) + "\n")
        except Exception:
            pass
        # #endregion
        raise
