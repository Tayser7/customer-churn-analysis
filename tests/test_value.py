import pandas as pd
import pytest

import value


def test_one_customer_arithmetic():
    # 50 a month, 12 months, 30% accept, one month free
    assert value.value_per_customer(50) == pytest.approx(50 * 12 * 0.30 - 50)


def test_break_even_is_one_month_over_the_horizon():
    assert value.break_even_success_rate() == pytest.approx(1 / 12 * 100)


def test_campaign_sums_the_list():
    targeted = pd.DataFrame({"monthly_charges": [40.0, 60.0, 80.0]})
    result = value.campaign(targeted)
    assert result["customers"] == 3
    assert result["monthly_revenue_at_risk"] == pytest.approx(180.0)
    assert result["campaign_cost"] == pytest.approx(180.0)
    assert result["expected_revenue_kept"] == pytest.approx(180.0 * 12 * 0.30)
    assert result["net_value"] == pytest.approx(180.0 * 12 * 0.30 - 180.0)


def test_success_rate_moves_value_linearly():
    targeted = pd.DataFrame({"monthly_charges": [100.0]})
    low = value.campaign(targeted, success_rate=0.1)["net_value"]
    high = value.campaign(targeted, success_rate=0.2)["net_value"]
    assert high - low == pytest.approx(100.0 * 12 * 0.1)


def test_compare_strategies_is_reproducible(cleaned):
    import model

    frame, _ = cleaned
    pipe, _, _, X_test, y_test = model.fit(frame)
    proba = pipe.predict_proba(X_test)[:, 1]
    first = value.compare_strategies(frame, y_test, proba)
    second = value.compare_strategies(frame, y_test, proba)
    assert first == second


def test_the_model_list_catches_more_churners(cleaned):
    import model

    frame, _ = cleaned
    pipe, _, _, X_test, y_test = model.fit(frame)
    proba = pipe.predict_proba(X_test)[:, 1]
    result = value.compare_strategies(frame, y_test, proba)
    assert result["targeted"]["customers"] == result["random"]["customers"]
    assert result["churners_caught_targeted"] > result["churners_caught_random"]
    assert result["net_gain_vs_random"] > 0
    assert result["assumptions"]["break_even_success_rate_pct"] == pytest.approx(8.3, abs=0.1)
