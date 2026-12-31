import numpy as np
import pandas as pd
import pytest

import model


@pytest.fixture(scope="module")
def fitted(cleaned):
    frame, _ = cleaned
    return frame, model.fit(frame)


def test_outcome_is_never_a_feature(cleaned):
    frame, _ = cleaned
    assert model.TARGET not in model.feature_frame(frame).columns
    assert "Churn" not in model.feature_frame(frame).columns
    assert "tenure" not in model.feature_frame(frame).columns


def test_split_keeps_the_churn_rate(fitted):
    frame, (_, X_train, y_train, X_test, y_test) = fitted
    assert len(X_train) + len(X_test) == len(frame)
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_predictions_are_probabilities(fitted):
    frame, (pipe, _, _, X_test, _) = fitted
    proba = pipe.predict_proba(X_test)[:, 1]
    assert len(proba) == len(X_test)
    assert ((proba >= 0) & (proba <= 1)).all()


def test_missing_total_charges_do_not_break_the_fit(fitted):
    frame, (pipe, _, _, X_test, _) = fitted
    row = X_test.iloc[[0]].copy()
    row["total_charges"] = np.nan
    assert 0 <= pipe.predict_proba(row)[0, 1] <= 1


def test_auc_beats_a_coin_flip(fitted):
    frame, (pipe, _, _, X_test, y_test) = fitted
    proba = pipe.predict_proba(X_test)[:, 1]
    assert model.auc(y_test, proba) > 0.80


def test_metrics_at_a_threshold_add_up(fitted):
    frame, (pipe, _, _, X_test, y_test) = fitted
    proba = pipe.predict_proba(X_test)[:, 1]
    result = model.metrics_at(y_test, proba, 0.5)
    assert result["targeted"] == result["true_positives"] + result["false_positives"]
    assert result["true_positives"] == int(((y_test == 1) & (proba >= 0.5)).sum())
    assert 0 <= result["precision"] <= 1
    assert 0 <= result["recall"] <= 1


def test_threshold_at_depth_flags_the_asked_share(fitted):
    frame, (pipe, _, _, X_test, y_test) = fitted
    proba = pipe.predict_proba(X_test)[:, 1]
    cut = model.threshold_at_depth(proba, 0.2)
    share = (proba >= cut).mean()
    assert 0.18 <= share <= 0.22


def test_deciles_are_ten_and_cover_the_sample(fitted):
    frame, (pipe, _, _, X_test, y_test) = fitted
    proba = pipe.predict_proba(X_test)[:, 1]
    table = model.decile_table(y_test, proba)
    assert len(table) == 10
    assert table["customers"].sum() == len(X_test)
    assert table["churners"].sum() == int((y_test == 1).sum())
    assert table["churn_rate_pct"].is_monotonic_decreasing
    assert table["cumulative_capture_pct"].iloc[-1] == pytest.approx(100.0, abs=0.2)


def test_coefficients_match_the_odds_ratio(fitted):
    frame, (pipe, _, _, _, _) = fitted
    table = model.coefficients(pipe)
    assert len(table) > 10
    assert np.allclose(table["odds_ratio"], np.exp(table["coefficient"]), rtol=0.02, atol=0.01)
    assert table["coefficient"].abs().is_monotonic_decreasing
