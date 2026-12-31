import pandas as pd
import pytest

import value


def test_one_customer_arithmetic():
    # 50 a month, 12 months, 30% accept, one month free
    assert value.value_per_customer(50) == pytest.approx(50 * 12 * 0.30 - 50)


def test_break_even_for_one_at_risk_customer():
    assert value.break_even_success_rate() == pytest.approx(1 / 12 * 100)


def test_only_churners_can_be_saved():
    targeted = pd.DataFrame({"monthly_charges": [100.0, 100.0], "churned": [True, False]})
    result = value.campaign(targeted)
    assert result["customers"] == 2
    assert result["churners"] == 1
    # the offer is paid for both customers, but only one can be kept
    assert result["campaign_cost"] == pytest.approx(200.0)
    assert result["churner_monthly_revenue"] == pytest.approx(100.0)
    assert result["expected_revenue_kept"] == pytest.approx(100.0 * 12 * 0.30)
    assert result["net_value"] == pytest.approx(100.0 * 12 * 0.30 - 200.0)


def test_a_loyal_customer_adds_no_saved_revenue():
    one = pd.DataFrame({"monthly_charges": [80.0], "churned": [True]})
    two = pd.DataFrame({"monthly_charges": [80.0, 80.0], "churned": [True, False]})
    assert value.campaign(two)["expected_revenue_kept"] == value.campaign(one)["expected_revenue_kept"]
    assert value.campaign(two)["net_value"] < value.campaign(one)["net_value"]


def test_list_break_even_matches_the_arithmetic():
    targeted = pd.DataFrame({"monthly_charges": [50.0, 150.0], "churned": [True, True]})
    result = value.campaign(targeted)
    cost = 200.0
    assert result["break_even_success_rate_pct"] == pytest.approx(cost / (200.0 * 12) * 100, abs=0.05)


def test_success_rate_moves_value_linearly():
    targeted = pd.DataFrame({"monthly_charges": [100.0], "churned": [True]})
    low = value.campaign(targeted, success_rate=0.1)["net_value"]
    high = value.campaign(targeted, success_rate=0.2)["net_value"]
    assert high - low == pytest.approx(100.0 * 12 * 0.1)


def test_compare_strategies_is_reproducible(cleaned):
    import model

    frame, _ = cleaned
    pipe, _, _, X_test, y_test = model.fit(frame)
    proba = pipe.predict_proba(X_test)[:, 1]
    assert value.compare_strategies(frame, y_test, proba) == value.compare_strategies(frame, y_test, proba)


def test_both_lists_hold_the_same_number_of_customers(cleaned):
    import model

    frame, _ = cleaned
    pipe, _, _, X_test, y_test = model.fit(frame)
    proba = pipe.predict_proba(X_test)[:, 1]
    result = value.compare_strategies(frame, y_test, proba)
    assert result["targeted"]["customers"] == result["random"]["customers"]
    assert result["targeted"]["customers"] == model.metrics_at(y_test, proba, model.threshold_at_depth(proba, 0.2))["targeted"]


def test_the_model_list_earns_more_per_dollar(cleaned):
    import model

    frame, _ = cleaned
    pipe, _, _, X_test, y_test = model.fit(frame)
    proba = pipe.predict_proba(X_test)[:, 1]
    result = value.compare_strategies(frame, y_test, proba)
    assert result["churners_caught_targeted"] > result["churners_caught_random"]
    assert result["targeted"]["net_value"] > result["random"]["net_value"]
    assert result["net_gain_vs_random"] > 0
    assert result["targeted"]["return_per_dollar"] > result["random"]["return_per_dollar"]
