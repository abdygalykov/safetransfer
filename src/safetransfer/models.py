"""Models: a rule baseline, Logistic Regression, Isolation Forest and the main
LightGBM model with monotone constraints, plus isotonic calibration."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import IsolationForest
from sklearn.frozen import FrozenEstimator
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config
from .features import FEATURES, MONOTONE

LGBM_PARAMS = {
    "n_estimators": 400,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 100,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 1.0,
}


def make_logreg():
    """Baseline: scaled Logistic Regression with balanced class weights."""
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(class_weight="balanced", max_iter=2000),
    )


def make_lgbm(scale_pos_weight: float, monotone: bool = True, **overrides) -> LGBMClassifier:
    """Main model. scale_pos_weight re-weights the rare fraud class; the
    monotone constraints keep the score non-decreasing in amount and in
    amount / balance."""
    params = {**LGBM_PARAMS, **overrides}
    return LGBMClassifier(
        objective="binary",
        scale_pos_weight=scale_pos_weight,
        monotone_constraints=[MONOTONE[f] for f in FEATURES] if monotone else None,
        monotone_constraints_method="advanced" if monotone else "basic",
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
        verbose=-1,
        **params,
    )


class IsolationForestScorer:
    """Unsupervised anomaly detector exposing a 0..1 score like a classifier."""

    def __init__(self, n_estimators: int = 200, fit_sample: int = 200_000):
        self.n_estimators = n_estimators
        self.fit_sample = fit_sample
        self.imputer = SimpleImputer(strategy="median")
        self.model = IsolationForest(n_estimators=n_estimators, random_state=config.RANDOM_STATE, n_jobs=-1)

    def fit(self, X: pd.DataFrame, y=None):
        sample = X.sample(min(len(X), self.fit_sample), random_state=config.RANDOM_STATE)
        self.model.fit(self.imputer.fit_transform(sample))
        raw = -self.model.score_samples(self.imputer.transform(sample))
        self.lo_, self.hi_ = np.percentile(raw, [0.5, 99.95])
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        raw = -self.model.score_samples(self.imputer.transform(X))
        score = np.clip((raw - self.lo_) / (self.hi_ - self.lo_), 0, 1)
        return np.column_stack([1 - score, score])


def calibrate(model, X_valid: pd.DataFrame, y_valid: pd.Series):
    """Isotonic calibration on the validation split, so p is a real probability.
    The isotonic map is non-decreasing, so a monotone model stays monotone."""
    calibrated = CalibratedClassifierCV(FrozenEstimator(model), method="isotonic")
    calibrated.fit(X_valid, y_valid)
    return calibrated


def rule_baseline(df: pd.DataFrame) -> np.ndarray:
    """PaySim's built-in rule: flag transfers above 200,000."""
    return df["is_flagged_fraud"].to_numpy(dtype=float)
