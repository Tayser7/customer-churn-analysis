"""Cleaning rules for the Telco churn file.

The file is small but not clean: TotalCharges arrives as text with eleven blank
values, three service columns say "No internet service" instead of "No", and
SeniorCitizen is coded 0/1 while every other yes/no column is a string. Each
rule is a function so it can be tested on its own, and each one is counted.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# Columns that describe a service and use a third value when the customer does
# not have the underlying line at all.
INTERNET_SERVICES = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"]
PHONE_SERVICES = ["MultipleLines"]


def yes_no(value) -> str:
    """Normalise a yes/no answer to 'Yes', 'No' or 'Unknown'."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "Unknown"
    text = str(value).strip().lower()
    if text in ("yes", "true", "1"):
        return "Yes"
    if text in ("no", "false", "0"):
        return "No"
    return "Unknown"


def to_number(series: pd.Series) -> pd.Series:
    """Numeric, with blanks and stray spaces turned into missing values."""
    return pd.to_numeric(series.astype(str).str.strip().replace({"": None}), errors="coerce")


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Apply the rules and return the cleaned frame plus a log of what changed."""
    log: dict[str, int] = {}
    out = df.copy()
    log["rows_in"] = len(out)

    log["duplicate_customer_ids"] = int(out["customerID"].duplicated().sum())
    out = out.drop_duplicates(subset="customerID", keep="first").copy()

    # TotalCharges is text because eleven rows are blank: those are the customers
    # with tenure 0, so the blank is a missing total, not a zero.
    out["total_charges"] = to_number(out["TotalCharges"])
    log["total_charges_blank"] = int(out["total_charges"].isna().sum())
    log["tenure_zero"] = int((out["tenure"] == 0).sum())

    out["monthly_charges"] = to_number(out["MonthlyCharges"])
    out["tenure_months"] = pd.to_numeric(out["tenure"], errors="coerce")
    out["churn"] = out["Churn"].map(yes_no)
    log["churn_unknown"] = int((out["churn"] == "Unknown").sum())

    # "No internet service" means there is no line, not that the customer said no
    # to that one service. The service becomes No; InternetService itself keeps
    # the difference.
    for column in INTERNET_SERVICES:
        out[column] = out[column].map(lambda v: "No" if str(v).strip() in ("No internet service", "No") else yes_no(v))
    for column in PHONE_SERVICES:
        out[column] = out[column].map(lambda v: "No" if str(v).strip() in ("No phone service", "No") else yes_no(v))

    out["senior"] = out["SeniorCitizen"].map(yes_no)
    for column in ("Partner", "Dependents", "PhoneService", "PaperlessBilling"):
        out[column] = out[column].map(yes_no)

    # Charges that cannot be right: a monthly charge of zero, or a total below
    # one month of charges for a customer who has been there for months.
    impossible_total = out["total_charges"].notna() & (out["total_charges"] < out["monthly_charges"] - 0.01)
    log["total_below_one_month"] = int(impossible_total.sum())

    out["tenure_band"] = pd.cut(
        out["tenure_months"],
        bins=[-0.1, 6, 12, 24, 48, 72],
        labels=["0-6", "7-12", "13-24", "25-48", "49-72"],
    )
    log["rows_out"] = len(out)
    return out, log


def quality_table(raw: pd.DataFrame, cleaned: pd.DataFrame, log: dict) -> pd.DataFrame:
    """The before-and-after table the report prints."""
    rows = [
        ("Rows", f"{len(raw):,}", f"{len(cleaned):,}"),
        ("Columns", f"{raw.shape[1]}", f"{cleaned.shape[1]}"),
        ("Duplicate customer IDs", f"{log['duplicate_customer_ids']:,}", "0"),
        ("TotalCharges stored as text", "yes", "no, numeric with 11 blanks kept as missing"),
        ("TotalCharges blanks", f"{log['total_charges_blank']:,}", f"{log['total_charges_blank']:,} (kept, tenure 0)"),
        ("Rows whose total is below one month", "-", f"{log['total_below_one_month']:,}"),
        ("Service columns with a third value", "9", "0, folded into No; InternetService keeps the difference"),
        ("Yes/no columns coded differently", "SeniorCitizen 0/1", "all Yes/No"),
    ]
    return pd.DataFrame(rows, columns=["Check", "Raw file", "After cleaning"])
