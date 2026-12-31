"""What a retention campaign is worth, with the assumptions written down.

The model ranks customers. This file turns a ranking into money, using four
assumptions that a reader can change: the offer, how long a saved customer
stays, the share of targeted customers who accept, and the fact that revenue is
used as a stand-in for margin.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# The offer: one month free, which costs one month of that customer's charges.
OFFER_MONTHS = 1.0
# If the customer stays, they stay for this long on average. Conservative next
# to the observed median tenure, and it is an assumption, not a measurement.
HORIZON_MONTHS = 12.0
# Share of targeted at-risk customers who accept the offer and stay.
SUCCESS_RATE = 0.30


def value_per_customer(monthly_charge: float, success_rate: float = SUCCESS_RATE,
                       horizon_months: float = HORIZON_MONTHS,
                       offer_months: float = OFFER_MONTHS) -> float:
    """Expected net revenue of offering one customer a retention deal."""
    saved = monthly_charge * horizon_months * success_rate
    cost = monthly_charge * offer_months
    return float(saved - cost)


def break_even_success_rate(horizon_months: float = HORIZON_MONTHS,
                            offer_months: float = OFFER_MONTHS) -> float:
    """The success rate at which the offer pays for itself, in per cent."""
    return float(offer_months / horizon_months * 100)


def campaign(targeted: pd.DataFrame, success_rate: float = SUCCESS_RATE,
             horizon_months: float = HORIZON_MONTHS, offer_months: float = OFFER_MONTHS) -> dict:
    """Cost, expected saved revenue and net value for one list of customers.

    Only the customers in the list who would have left can be saved. Everyone on
    the list costs the free month, but crediting the whole list with kept revenue
    would count loyal customers as revenue the offer recovered, which it never
    could have lost.
    """
    charges = targeted["monthly_charges"].astype(float)
    if "churned" in targeted.columns:
        churned = targeted["churned"].astype(bool)
    else:
        churned = pd.Series(False, index=targeted.index)
    cost = float(charges.sum() * offer_months)
    at_risk = float(charges[churned].sum())
    expected_saved = at_risk * horizon_months * success_rate
    return {
        "customers": int(len(targeted)),
        "churners": int(churned.sum()),
        "monthly_revenue_at_risk": round(float(charges.sum()), 2),
        "average_monthly_charge": round(float(charges.mean()), 2),
        "churner_monthly_revenue": round(at_risk, 2),
        "campaign_cost": round(cost, 2),
        "expected_revenue_kept": round(expected_saved, 2),
        "net_value": round(expected_saved - cost, 2),
        "return_per_dollar": round((expected_saved - cost) / cost, 2) if cost else float("nan"),
        "break_even_success_rate_pct": (
            round(cost / (at_risk * horizon_months) * 100, 1) if at_risk else float("nan")
        ),
    }


def compare_strategies(df: pd.DataFrame, y_true: pd.Series, proba: np.ndarray,
                       depth: float = 0.2, seed: int = 42) -> dict:
    """Targeted at the model's top share against the same number picked at random."""
    frame = df.loc[y_true.index].copy()
    frame["proba"] = proba
    frame["churned"] = y_true.values

    cut = float(np.quantile(proba, 1 - depth))
    targeted = frame[frame["proba"] >= cut]
    n = int(len(targeted))
    rng = np.random.default_rng(seed)
    random_pick = frame.sample(n=n, random_state=int(rng.integers(0, 10_000)))

    targeted_value = campaign(targeted)
    random_value = campaign(random_pick)

    churners_targeted = int(targeted["churned"].sum())
    churners_random = int(random_pick["churned"].sum())
    total_churners = int(frame["churned"].sum())

    return {
        "depth_pct": round(depth * 100, 1),
        "customers_in_sample": int(len(frame)),
        "churners_in_sample": total_churners,
        "targeted": targeted_value,
        "random": random_value,
        "churners_caught_targeted": churners_targeted,
        "churners_caught_random": churners_random,
        "capture_targeted_pct": round(churners_targeted / total_churners * 100, 1),
        "capture_random_pct": round(churners_random / total_churners * 100, 1),
        "net_gain_vs_random": round(targeted_value["net_value"] - random_value["net_value"], 2),
        "assumptions": {
            "offer_months": OFFER_MONTHS,
            "horizon_months": HORIZON_MONTHS,
            "success_rate": SUCCESS_RATE,
            "break_even_success_rate_one_customer_pct": round(break_even_success_rate(), 1),
            "revenue_used_as_margin": True,
        },
    }
