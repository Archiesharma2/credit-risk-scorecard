"""LightGBM default model with calibrated probabilities, plus metrics."""
import warnings

import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedKFold

from .data import CATEGORICAL, NUMERIC

LEVELS = {
    "person_home_ownership": ["RENT", "MORTGAGE", "OWN", "OTHER"],
    "loan_intent": ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL",
                    "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"],
    "loan_grade": list("ABCDEFG"),
    "cb_person_default_on_file": ["N", "Y"],
}


def encode(X):
    """Turn text columns into numbers. Missing numeric values stay missing."""
    out = X[NUMERIC].astype(float)
    for col in CATEGORICAL:
        if col == "loan_grade":  # A < B < ... < G has a natural order
            out[col] = X[col].map({g: i for i, g in enumerate(LEVELS[col])})
        else:  # no natural order, so one yes/no column per level
            for level in LEVELS[col]:
                out[f"{col}={level}"] = (X[col] == level).astype(float)
    return out


def fit_model(X, y, seed=42):
    """Train LightGBM, then correct its probabilities with isotonic regression.

    The correction is learned on 5-fold out-of-fold predictions, so no loan
    is used to correct a prediction from a model that already saw it.
    """
    booster = LGBMClassifier(
        n_estimators=400, learning_rate=0.05, num_leaves=31,
        min_child_samples=30, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, random_state=seed, n_jobs=4, verbose=-1)
    folds = StratifiedKFold(5, shuffle=True, random_state=seed)
    model = CalibratedClassifierCV(
        booster, method="isotonic", cv=folds, ensemble=False)
    return model.fit(encode(X), y)


def predict_pd(model, X):
    return model.predict_proba(encode(X))[:, 1]


def ks_statistic(y, pd_hat):
    """Largest gap between the share of bads and share of goods caught."""
    fpr, tpr, _ = roc_curve(y, pd_hat)
    return float(np.max(tpr - fpr))


def evaluate(y, pd_hat):
    return {
        "auc": float(roc_auc_score(y, pd_hat)),
        "ks": ks_statistic(y, pd_hat),
        "brier": float(brier_score_loss(y, pd_hat)),
    }


def shap_values(model, X):
    """How much each feature pushed each loan's risk up (+) or down (-).

    Units are log-odds of the LightGBM model before calibration.
    """
    booster = model.calibrated_classifiers_[0].estimator
    X_encoded = encode(X)
    with warnings.catch_warnings():
        # SHAP only announces its output format here; both are handled below.
        warnings.filterwarnings("ignore", message="LightGBM binary classifier")
        values = shap.TreeExplainer(booster).shap_values(X_encoded)
    if isinstance(values, list):
        values = values[1]
    table = pd.DataFrame(values, columns=X_encoded.columns, index=X.index)
    # Add yes/no columns back into their original feature. Otherwise a renter
    # could be told "home ownership = OWN" when the reason is NOT owning.
    original = [name.split("=")[0] for name in table.columns]
    return table.T.groupby(original).sum().T


def reason_codes(shap_row, top=3):
    """The features that pushed one borrower's risk up the most."""
    up = shap_row[shap_row > 0].sort_values(ascending=False)
    return list(up.head(top).index)
