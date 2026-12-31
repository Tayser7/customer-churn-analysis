import pandas as pd
import pytest

import cleaning


def test_row_count_is_kept(cleaned):
    frame, log = cleaned
    assert log["rows_in"] == log["rows_out"] == len(frame) == 7043


def test_customer_id_is_unique(cleaned):
    frame, _ = cleaned
    assert frame["customerID"].is_unique


def test_blank_total_charges_stay_missing(cleaned):
    frame, log = cleaned
    assert log["total_charges_blank"] == 11
    assert frame["total_charges"].isna().sum() == 11
    assert set(frame.loc[frame["total_charges"].isna(), "tenure"]) == {0}


def test_charges_are_numbers(cleaned):
    frame, _ = cleaned
    assert pd.api.types.is_numeric_dtype(frame["total_charges"])
    assert pd.api.types.is_numeric_dtype(frame["monthly_charges"])
    assert frame["monthly_charges"].min() > 0


def test_no_total_is_below_one_month(cleaned):
    frame, log = cleaned
    assert log["total_below_one_month"] == 0
    known = frame.dropna(subset=["total_charges"])
    assert (known["total_charges"] >= known["monthly_charges"] - 0.01).all()


def test_churn_is_binary(cleaned):
    frame, log = cleaned
    assert log["churn_unknown"] == 0
    assert set(frame["churn"]) == {"Yes", "No"}
    assert int((frame["churn"] == "Yes").sum()) == 1869


def test_third_service_value_is_folded_into_no(cleaned):
    frame, _ = cleaned
    for column in cleaning.INTERNET_SERVICES + cleaning.PHONE_SERVICES:
        assert set(frame[column]) <= {"Yes", "No"}, column


def test_internet_service_keeps_the_difference(cleaned):
    frame, _ = cleaned
    assert set(frame["InternetService"]) == {"DSL", "Fiber optic", "No"}
    no_internet = frame["InternetService"] == "No"
    assert (frame.loc[no_internet, "OnlineSecurity"] == "No").all()


def test_tenure_bands_cover_everyone_once(cleaned):
    frame, _ = cleaned
    assert frame["tenure_band"].isna().sum() == 0
    counts = frame["tenure_band"].value_counts()
    assert counts.sum() == len(frame)
    assert set(counts.index.astype(str)) == {"0-6", "7-12", "13-24", "25-48", "49-72"}


def test_quality_table_has_a_row_per_check(raw, cleaned):
    frame, log = cleaned
    table = cleaning.quality_table(raw, frame, log)
    assert len(table) == 8
    assert list(table.columns) == ["Check", "Raw file", "After cleaning"]
    assert not table.isna().any().any()
