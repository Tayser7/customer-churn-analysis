"""Clean the Telco file, fit the churn model, price the campaign, draw the charts.

Every figure in the report is read from output/summary.json, which this script
writes. The cleaning rules live in cleaning.py, the model in model.py and the
money in value.py, so each part can be tested alone.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

import cleaning
import model
import value

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data" / "telco_churn.csv"
CHARTS = ROOT / "charts"
OUTPUT = ROOT / "output"

BLUE = "#1f4e79"
GOLD = "#B8860B"
DARK = "#1f2a37"
GREEN = "#2E7D32"
RED = "#C62828"

plt.rcParams.update(
    {
        "figure.dpi": 160,
        "savefig.dpi": 160,
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.alpha": 0.25,
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def json_safe(value):
    """NaN and NaT become null so the file is valid JSON for any reader."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [json_safe(item) for item in value]
    if isinstance(value, float) and value != value:
        return None
    if value is pd.NaT:
        return None
    return value


def rate_table(df: pd.DataFrame, column: str) -> pd.DataFrame:
    """Customers, churners and churn rate for one grouping."""
    table = (
        df.groupby(column, observed=True)
        .agg(customers=("customerID", "size"), churners=("churn", lambda s: int((s == "Yes").sum())))
        .reset_index()
    )
    table["churn_rate_pct"] = (table["churners"] / table["customers"] * 100).round(1)
    table["share_of_base_pct"] = (table["customers"] / len(df) * 100).round(1)
    return table.sort_values("churn_rate_pct", ascending=False).reset_index(drop=True)


def segment_table(df: pd.DataFrame, min_customers: int = 200) -> pd.DataFrame:
    """Contract x internet x payment, the three things a customer can be moved on."""
    frame = df.copy()
    frame["_revenue_lost"] = frame["monthly_charges"].where(frame["churn"] == "Yes", 0.0)
    table = (
        frame.groupby(["Contract", "InternetService", "PaymentMethod"], observed=True)
        .agg(
            customers=("customerID", "size"),
            churners=("churn", lambda s: int((s == "Yes").sum())),
            monthly_revenue=("monthly_charges", "sum"),
            monthly_revenue_lost=("_revenue_lost", "sum"),
        )
        .reset_index()
    )
    table["churn_rate_pct"] = (table["churners"] / table["customers"] * 100).round(1)
    table["monthly_revenue_lost"] = table["monthly_revenue_lost"].round(0)
    table = table[table["customers"] >= min_customers]
    table = table.sort_values(["churn_rate_pct", "customers"], ascending=[False, False])
    return table.reset_index(drop=True)


def chart_rate(table: pd.DataFrame, column: str, title: str, name: str, base_rate: float,
               order: list | None = None) -> Path:
    if order is None:
        data = table.sort_values(column)
    else:
        data = table.set_index(column).loc[order].reset_index()
    fig, ax = plt.subplots(figsize=(9.0, 3.4))
    ax.bar(data[column].astype(str), data["churn_rate_pct"], color=BLUE)
    ax.axhline(base_rate, color=RED, ls="--", lw=1)
    ax.annotate(f"all customers {base_rate:.1f}%", xy=(0.015, base_rate), xycoords=("axes fraction", "data"),
                xytext=(0, 5), textcoords="offset points", color=RED, fontsize=8.5, ha="left",
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.5))
    ax.set_ylabel("churn rate, %")
    ax.set_title(title)
    for x, (rate, n) in enumerate(zip(data["churn_rate_pct"], data["customers"])):
        ax.text(x, rate + 0.6, f"{rate:.1f}%\n{n:,}", ha="center", fontsize=8)
    ax.margins(y=0.22)
    fig.tight_layout()
    path = CHARTS / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def chart_roc(y_test: pd.Series, proba: np.ndarray, auc: float) -> Path:
    fpr, tpr, _ = roc_curve(y_test, proba)
    fig, ax = plt.subplots(figsize=(5.6, 4.4))
    ax.plot(fpr, tpr, color=BLUE, lw=1.8, label=f"model, AUC {auc:.3f}")
    ax.plot([0, 1], [0, 1], color=RED, ls="--", lw=1, label="coin flip")
    ax.set_xlabel("customers flagged who did not churn")
    ax.set_ylabel("churners caught")
    ax.set_title("How well the model ranks risk")
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    fig.tight_layout()
    path = CHARTS / "chart_05_roc.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


LABELS = {
    "tenure_months": "months as a customer",
    "monthly_charges": "monthly charge",
    "total_charges": "total charges",
    "Contract_Two year": "contract: two year",
    "Contract_One year": "contract: one year",
    "InternetService_Fiber optic": "internet: fiber",
    "InternetService_No": "internet: none",
    "PaymentMethod_Electronic check": "payment: electronic check",
    "PaperlessBilling_Yes": "paperless billing",
    "TechSupport_Yes": "tech support",
    "OnlineSecurity_Yes": "online security",
    "StreamingTV_Yes": "streaming TV",
    "MultipleLines_Yes": "multiple lines",
    "Partner_Yes": "has a partner",
    "Dependents_Yes": "has dependents",
    "senior_Yes": "senior",
}


def chart_coefficients(coefs: pd.DataFrame) -> Path:
    top = pd.concat([coefs.head(6), coefs.tail(4)]).drop_duplicates("feature")
    top = top.assign(label=top["feature"].map(lambda f: LABELS.get(f, f)))
    top = top.sort_values("coefficient")
    colours = [RED if c > 0 else GREEN for c in top["coefficient"]]
    fig, ax = plt.subplots(figsize=(8.8, 4.2))
    ax.barh(top["label"], top["coefficient"], color=colours)
    ax.set_xlabel("log-odds coefficient (positive pushes towards churn)")
    ax.set_title("What the model weighs")
    ax.margins(x=0.15)
    fig.tight_layout()
    path = CHARTS / "chart_06_coefficients.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def chart_deciles(deciles: pd.DataFrame) -> Path:
    fig, ax = plt.subplots(figsize=(9.0, 3.6))
    ax.bar(deciles["decile"].astype(str), deciles["churn_rate_pct"], color=GOLD, label="churn rate")
    ax.set_xlabel("decile by predicted risk, 1 is the riskiest")
    ax.set_ylabel("churn rate, %")
    ax.set_title("Risk ranking on the holdout sample")
    ax2 = ax.twinx()
    ax2.plot(deciles["decile"].astype(str), deciles["cumulative_capture_pct"], color=BLUE, marker="o", lw=1.4)
    ax2.set_ylabel("churners caught, cumulative %", color=BLUE)
    ax2.set_ylim(0, 105)
    ax2.grid(False)
    for x, rate in enumerate(deciles["churn_rate_pct"]):
        ax.text(x, 2, f"{rate:.0f}%", ha="center", va="bottom", fontsize=8.5, color="white", weight="bold")
    ax.set_ylim(0, 80)
    fig.tight_layout()
    path = CHARTS / "chart_07_deciles.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def chart_money(comparison: dict) -> Path:
    labels = ["Model top 20%", "Random 20%"]
    net = [comparison["targeted"]["net_value"], comparison["random"]["net_value"]]
    cost = [comparison["targeted"]["campaign_cost"], comparison["random"]["campaign_cost"]]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    ax.bar(x - 0.2, net, width=0.4, color=GREEN, label="expected net value")
    ax.bar(x + 0.2, cost, width=0.4, color=RED, label="campaign cost")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("dollars")
    ax.yaxis.set_major_formatter(matplotlib.ticker.StrMethodFormatter("${x:,.0f}"))
    ax.set_title("Same number of offers, two ways of choosing who gets them")
    ax.legend(frameon=False, fontsize=9)
    for xi, v in zip(x - 0.2, net):
        ax.text(xi, v, f"${v:,.0f}", ha="center", va="bottom", fontsize=9)
    ax.margins(y=0.15)
    fig.tight_layout()
    path = CHARTS / "chart_08_money.png"
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def build_summary() -> dict:
    raw = pd.read_csv(DATA)
    df, log = cleaning.clean(raw)

    fitted, X_train, y_train, X_test, y_test = model.fit(df)
    proba = fitted.predict_proba(X_test)[:, 1]
    auc_holdout = model.auc(y_test, proba)
    cv = model.cv_auc(model.build_pipeline(), model.feature_frame(df), (df["churn"] == "Yes").astype(int))
    deciles = model.decile_table(y_test, proba)
    coefs = model.coefficients(fitted)
    comparison = value.compare_strategies(df, y_test, proba, depth=0.2)

    base_rate = round(float((df["churn"] == "Yes").mean() * 100), 1)
    summary = {
        "source": {
            "name": "Telco Customer Churn (IBM sample)",
            "url": "https://github.com/IBM/telco-customer-churn-on-icp4d",
            "rows": int(len(df)),
            "columns_raw": int(raw.shape[1]),
        },
        "cleaning_log": log,
        "quality_table": cleaning.quality_table(raw, df, log).to_dict(orient="records"),
        "kpis": {
            "customers": int(len(df)),
            "churners": int((df["churn"] == "Yes").sum()),
            "churn_rate_pct": base_rate,
            "monthly_revenue": round(float(df["monthly_charges"].sum()), 2),
            "revenue_lost_per_month": round(float(df.loc[df["churn"] == "Yes", "monthly_charges"].sum()), 2),
            "median_tenure_months": float(df["tenure_months"].median()),
            "average_monthly_charge": round(float(df["monthly_charges"].mean()), 2),
        },
        "model": {
            "type": "logistic regression",
            "features": model.NUMERIC + model.CATEGORICAL,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "auc_holdout": round(auc_holdout, 3),
            "auc_cv_mean": round(cv, 3),
            "at_half": model.metrics_at(y_test, proba, 0.5),
            "at_top20": model.metrics_at(y_test, proba, model.threshold_at_depth(proba, 0.2)),
            "numeric_sd": {c: round(float(X_train[c].std()), 1) for c in model.NUMERIC},
            "top_decile_churn_rate_pct": float(deciles.iloc[0]["churn_rate_pct"]),
            "top_two_deciles_capture_pct": float(deciles.iloc[1]["cumulative_capture_pct"]),
        },
        "by_contract": rate_table(df, "Contract").to_dict(orient="records"),
        "by_tenure": rate_table(df, "tenure_band").to_dict(orient="records"),
        "by_internet": rate_table(df, "InternetService").to_dict(orient="records"),
        "by_payment": rate_table(df, "PaymentMethod").to_dict(orient="records"),
        "segments": segment_table(df).to_dict(orient="records"),
        "segment_min_customers": 200,
        "deciles": deciles.drop(columns="mean_risk_pct").to_dict(orient="records"),
        "coefficients": coefs.head(12).to_dict(orient="records"),
        "campaign": comparison,
    }

    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / "summary.json").write_text(
        json.dumps(json_safe(summary), indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    deciles.to_csv(OUTPUT / "deciles.csv", index=False)
    coefs.to_csv(OUTPUT / "coefficients.csv", index=False)
    rate_table(df, "Contract").to_csv(OUTPUT / "by_contract.csv", index=False)
    segment_table(df).to_csv(OUTPUT / "segments.csv", index=False)
    return summary


def main() -> None:
    CHARTS.mkdir(exist_ok=True)
    OUTPUT.mkdir(exist_ok=True)
    summary = build_summary()

    raw = pd.read_csv(DATA)
    df, _ = cleaning.clean(raw)
    base = summary["kpis"]["churn_rate_pct"]
    chart_rate(pd.DataFrame(summary["by_contract"]), "Contract", "Churn by contract type", "chart_01_contract.png", base)
    chart_rate(pd.DataFrame(summary["by_tenure"]), "tenure_band", "Churn by how long the customer has stayed",
               "chart_02_tenure.png", base, order=["0-6", "7-12", "13-24", "25-48", "49-72"])
    chart_rate(pd.DataFrame(summary["by_internet"]), "InternetService", "Churn by internet service", "chart_03_internet.png", base)
    chart_rate(pd.DataFrame(summary["by_payment"]), "PaymentMethod", "Churn by payment method", "chart_04_payment.png", base)

    fitted, X_train, y_train, X_test, y_test = model.fit(df)
    proba = fitted.predict_proba(X_test)[:, 1]
    chart_roc(y_test, proba, summary["model"]["auc_holdout"])
    chart_coefficients(pd.DataFrame(summary["coefficients"]))
    chart_deciles(pd.DataFrame(summary["deciles"]))
    chart_money(summary["campaign"])

    k = summary["kpis"]
    print(f"customers {k['customers']:,}  churn {k['churn_rate_pct']}%  revenue lost/month ${k['revenue_lost_per_month']:,.0f}")
    print(f"AUC holdout {summary['model']['auc_holdout']}  cv {summary['model']['auc_cv_mean']}")
    print(f"top decile churn {summary['model']['top_decile_churn_rate_pct']}%  capture {summary['model']['top_two_deciles_capture_pct']}%")
    print(f"net value targeted ${summary['campaign']['targeted']['net_value']:,.0f} vs random ${summary['campaign']['random']['net_value']:,.0f}")
    print(f"charts -> {CHARTS}")


if __name__ == "__main__":
    main()
