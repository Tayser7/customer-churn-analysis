"""A small, explainable churn model.

Logistic regression on the cleaned table: it ranks customers by risk, its
coefficients can be read, and it is honest about what a 7,043-row sample can
support. The point of the model is not a score, it is deciding who gets the
retention offer.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["tenure_months", "monthly_charges", "total_charges"]
CATEGORICAL = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "PaperlessBilling",
    "OnlineSecurity",
    "TechSupport",
    "StreamingTV",
    "MultipleLines",
    "Partner",
    "Dependents",
    "senior",
]
TARGET = "churn"


def feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """The columns the model is allowed to see. Nothing derived from the outcome."""
    return df[NUMERIC + CATEGORICAL].copy()


def build_pipeline() -> Pipeline:
    preprocess = ColumnTransformer(
        [
            # Eleven customers have no total charges; the median keeps them in
            # the model instead of dropping rows for a field that adds little.
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore", drop="first"), CATEGORICAL),
        ]
    )
    return Pipeline(
        [
            ("prep", preprocess),
            ("model", LogisticRegression(max_iter=2000, solver="lbfgs")),
        ]
    )


def split(df: pd.DataFrame, test_size: float = 0.25, seed: int = 42):
    X = feature_frame(df)
    y = (df[TARGET] == "Yes").astype(int)
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def fit(df: pd.DataFrame, seed: int = 42) -> tuple[Pipeline, pd.DataFrame, pd.Series, pd.DataFrame, pd.Series]:
    X_train, X_test, y_train, y_test = split(df, seed=seed)
    model = build_pipeline()
    model.fit(X_train, y_train)
    return model, X_train, y_train, X_test, y_test


def cv_auc(model: Pipeline, X: pd.DataFrame, y: pd.Series, folds: int = 5) -> float:
    scores = cross_val_score(model, X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=42), scoring="roc_auc")
    return float(np.mean(scores))


def metrics_at(y_true: pd.Series, proba: np.ndarray, threshold: float) -> dict:
    """Precision, recall and the confusion counts at one cut-off."""
    predicted = (proba >= threshold).astype(int)
    tp = int(((predicted == 1) & (y_true == 1)).sum())
    fp = int(((predicted == 1) & (y_true == 0)).sum())
    fn = int(((predicted == 0) & (y_true == 1)).sum())
    tn = int(((predicted == 0) & (y_true == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    return {
        "threshold": round(float(threshold), 4),
        "targeted": tp + fp,
        "true_positives": tp,
        "false_positives": fp,
        "precision": round(float(precision), 3),
        "recall": round(float(recall), 3),
        "share_targeted_pct": round(float((tp + fp) / len(y_true) * 100), 1),
    }


def threshold_at_depth(proba: np.ndarray, depth: float) -> float:
    """The score above which the top `depth` share of customers sits."""
    return float(np.quantile(proba, 1 - depth))


def decile_table(y_true: pd.Series, proba: np.ndarray) -> pd.DataFrame:
    """Churn rate by predicted-risk decile, plus the cumulative capture of churners."""
    frame = pd.DataFrame({"y": y_true.values, "p": proba})
    total_churners = int(frame["y"].sum())
    frame["decile"] = pd.qcut(frame["p"].rank(method="first", ascending=False), 10, labels=range(1, 11))
    table = (
        frame.groupby("decile", observed=True)
        .agg(customers=("y", "size"), churners=("y", "sum"), mean_risk=("p", "mean"))
        .reset_index()
    )
    table["churn_rate_pct"] = (table["churners"] / table["customers"] * 100).round(1)
    table["mean_risk_pct"] = (table["mean_risk"] * 100).round(1)
    table["cumulative_churners"] = table["churners"].cumsum()
    table["cumulative_capture_pct"] = (table["cumulative_churners"] / total_churners * 100).round(1)
    return table.drop(columns="mean_risk")


def coefficients(model: Pipeline) -> pd.DataFrame:
    """Named coefficients, sorted by size, on the standardised/log-odds scale."""
    prep = model.named_steps["prep"]
    names = list(prep.get_feature_names_out())
    weights = model.named_steps["model"].coef_[0]
    table = pd.DataFrame({"feature": names, "coefficient": weights})
    table["feature"] = (
        table["feature"].str.replace("num__", "", regex=False).str.replace("cat__", "", regex=False)
    )
    table["odds_ratio"] = np.exp(table["coefficient"]).round(2)
    return table.reindex(table["coefficient"].abs().sort_values(ascending=False).index).reset_index(drop=True)


def auc(y_true: pd.Series, proba: np.ndarray) -> float:
    return float(roc_auc_score(y_true, proba))
