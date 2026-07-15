import pandas as pd
from typing import Tuple, List


def validate_telco_data(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """
    Validate Telco Customer Churn dataset before training.
    """

    print("🔍 Starting data validation...")

    failed_expectations = []

    # ========================================================
    # REQUIRED COLUMNS
    # ========================================================

    required_columns = [
        "customerID",
        "gender",
        "Partner",
        "Dependents",
        "PhoneService",
        "InternetService",
        "Contract",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
    ]

    print("   📋 Validating required columns...")

    for column in required_columns:
        if column not in df.columns:
            failed_expectations.append(
                f"missing_column:{column}"
            )

    # Stop deeper validation if columns are missing
    if failed_expectations:
        print(f"❌ Missing required columns: {failed_expectations}")
        return False, failed_expectations

    # ========================================================
    # NULL VALIDATION
    # ========================================================

    print("   🔎 Validating null values...")

    critical_columns = [
        "customerID",
        "tenure",
        "MonthlyCharges",
    ]

    for column in critical_columns:
        if df[column].isna().any():
            failed_expectations.append(
                f"null_values:{column}"
            )

    # ========================================================
    # CATEGORICAL VALIDATION
    # ========================================================

    print("   💼 Validating categorical values...")

    allowed_values = {
        "gender": {"Male", "Female"},
        "Partner": {"Yes", "No"},
        "Dependents": {"Yes", "No"},
        "PhoneService": {"Yes", "No"},
        "Contract": {
            "Month-to-month",
            "One year",
            "Two year",
        },
        "InternetService": {
            "DSL",
            "Fiber optic",
            "No",
        },
    }

    for column, allowed in allowed_values.items():

        actual_values = set(
            df[column].dropna().unique()
        )

        invalid_values = actual_values - allowed

        if invalid_values:
            failed_expectations.append(
                f"invalid_values:{column}:{invalid_values}"
            )

    # ========================================================
    # NUMERIC VALIDATION
    # ========================================================

    print("   📊 Validating numeric ranges...")

    tenure = pd.to_numeric(
        df["tenure"],
        errors="coerce"
    )

    monthly_charges = pd.to_numeric(
        df["MonthlyCharges"],
        errors="coerce"
    )

    total_charges = pd.to_numeric(
        df["TotalCharges"],
        errors="coerce"
    )

    if not tenure.between(0, 120).all():
        failed_expectations.append(
            "invalid_range:tenure"
        )

    if not monthly_charges.between(0, 200).all():
        failed_expectations.append(
            "invalid_range:MonthlyCharges"
        )

    # Ignore blank TotalCharges values because preprocessing handles them
    valid_total_charges = total_charges.dropna()

    if not valid_total_charges.ge(0).all():
        failed_expectations.append(
            "invalid_range:TotalCharges"
        )

    # ========================================================
    # DATA CONSISTENCY
    # ========================================================

    print("   🔗 Validating data consistency...")

    valid_rows = total_charges.notna()

    consistency_ratio = (
        total_charges[valid_rows]
        >= monthly_charges[valid_rows]
    ).mean()

    if consistency_ratio < 0.95:
        failed_expectations.append(
            "consistency:TotalCharges_vs_MonthlyCharges"
        )

    # ========================================================
    # RESULTS
    # ========================================================

    if failed_expectations:

        print(
            f"❌ Data validation FAILED: "
            f"{len(failed_expectations)} checks failed"
        )

        print(
            f"   Failed checks: {failed_expectations}"
        )

        return False, failed_expectations

    print("✅ Data validation PASSED")

    return True, []

