"""
Expense categorization: TF-IDF on descriptions + numeric/temporal features,
classified by Logistic Regression, Random Forest, or XGBoost.

Changes from v1:
- Model selection uses macro-F1 on a stratified hold-out set (accuracy hides
  poor performance on rare categories).
- Every model is trained on integer-encoded labels, so one code path handles all.
- predict_proba is exposed, so low-confidence rows can be routed to the LLM.
"""
import warnings
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack as sparse_hstack
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from app.ml.calibration import expected_calibration_error
from app.ml.preprocessing import TEMPORAL_FEATURES

RANDOM_STATE = 42
TEST_SIZE = 0.2
MAX_TFIDF_FEATURES = 1000
MAX_TRAINING_SAMPLES = 10000
RF_MAX_ROWS = 5000
UNLABELED = {None, "", "Uncategorized"}


@dataclass
class CategorizerBundle:
    model: Any
    vectorizer: TfidfVectorizer
    label_encoder: LabelEncoder
    model_name: str

    def features(self, df: pd.DataFrame):
        tfidf = self.vectorizer.transform(df["description"].fillna("").astype(str))
        numeric = np.column_stack([df[c].to_numpy(dtype=float) for c in TEMPORAL_FEATURES])
        return sparse_hstack([tfidf, numeric]).tocsr()

    def predict(self, df: pd.DataFrame) -> tuple[list[str], np.ndarray]:
        """Return (predicted labels, confidence = max class probability)."""
        if len(df) == 0:
            return [], np.array([])
        X = self.features(df)
        proba = self.model.predict_proba(X)
        idx = proba.argmax(axis=1)
        labels = self.label_encoder.inverse_transform(idx)
        return list(labels), proba.max(axis=1)


def labeled_rows(df: pd.DataFrame) -> pd.DataFrame:
    mask = ~df["category"].isin(UNLABELED) & df["category"].notna()
    return df[mask]


def train_categorizer(df: pd.DataFrame) -> tuple[CategorizerBundle | None, dict]:
    """
    Train on labeled rows. Returns (bundle, metrics). bundle is None if the data
    cannot support supervised training (no labels, or a single class).
    """
    labeled = labeled_rows(df)
    if len(labeled) > MAX_TRAINING_SAMPLES:
        labeled = labeled.sample(n=MAX_TRAINING_SAMPLES, random_state=RANDOM_STATE)
    if labeled.empty or labeled["category"].nunique() < 2:
        return None, {"skipped": "Need labeled transactions from at least two categories."}

    vectorizer = TfidfVectorizer(max_features=MAX_TFIDF_FEATURES, stop_words="english", ngram_range=(1, 2))
    tfidf = vectorizer.fit_transform(labeled["description"].fillna("").astype(str))
    numeric = np.column_stack([labeled[c].to_numpy(dtype=float) for c in TEMPORAL_FEATURES])
    X = sparse_hstack([tfidf, numeric]).tocsr()

    le = LabelEncoder()
    y = le.fit_transform(labeled["category"].astype(str))
    n_classes = len(le.classes_)

    try:
        X_tr, X_te, y_tr, y_te = train_test_split(
            X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
        )
    except ValueError:  # a class has too few members to stratify
        X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE)

    candidates: dict[str, Any] = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    }
    if len(y) <= RF_MAX_ROWS:
        candidates["Random Forest"] = RandomForestClassifier(
            n_estimators=100, random_state=RANDOM_STATE, n_jobs=1
        )
    candidates["XGBoost"] = XGBClassifier(
        n_estimators=100, random_state=RANDOM_STATE, eval_metric="mlogloss",
        verbosity=0, n_jobs=1, objective="multi:softprob" if n_classes > 2 else "binary:logistic",
    )

    comparison: dict[str, dict] = {}
    best_name, best_model, best_f1 = None, None, -1.0
    for name, model in candidates.items():
        with warnings.catch_warnings():
            # Sparse TF-IDF features occasionally need more iterations; the held-out score is what matters.
            warnings.simplefilter("ignore", ConvergenceWarning)
            model.fit(X_tr, y_tr)
        preds = model.predict(X_te)
        macro = float(f1_score(y_te, preds, average="macro", zero_division=0))
        comparison[name] = {
            "accuracy": float(accuracy_score(y_te, preds)),
            "macro_f1": macro,
        }
        if macro > best_f1:
            best_name, best_model, best_f1 = name, model, macro

    # Majority-class baseline, so the reader can judge the numbers.
    majority = np.bincount(y_tr).argmax()
    baseline_preds = np.full_like(y_te, majority)
    baseline = {
        "accuracy": float(accuracy_score(y_te, baseline_preds)),
        "macro_f1": float(f1_score(y_te, baseline_preds, average="macro", zero_division=0)),
    }

    best_preds = best_model.predict(X_te)
    report = classification_report(
        y_te, best_preds, labels=list(range(n_classes)),
        target_names=list(le.classes_), output_dict=True, zero_division=0,
    )
    # Calibrate the winner's probabilities (Platt scaling, 3-fold) and keep the calibrated
    # version only if it lowers expected calibration error on the hold-out set.
    calibration = {"method": "none", "ece_before": None, "ece_after": None}
    raw_conf = best_model.predict_proba(X_te).max(axis=1)
    raw_ece = expected_calibration_error(raw_conf, best_preds == y_te)
    calibration["ece_before"] = round(raw_ece, 4)
    calibration["ece_after"] = round(raw_ece, 4)
    if np.bincount(y_tr).min() >= 3:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                calibrated = CalibratedClassifierCV(clone(best_model), method="sigmoid", cv=3)
                calibrated.fit(X_tr, y_tr)
            cal_proba = calibrated.predict_proba(X_te)
            cal_ece = expected_calibration_error(cal_proba.max(axis=1), cal_proba.argmax(axis=1) == y_te)
            calibration["ece_after"] = round(cal_ece, 4)
            if cal_ece < raw_ece:
                best_model = calibrated
                calibration["method"] = "sigmoid"
        except ValueError as exc:  # too few members for the folds; keep the raw probabilities
            calibration["skipped"] = str(exc)

    bundle = CategorizerBundle(model=best_model, vectorizer=vectorizer, label_encoder=le, model_name=best_name)
    metrics = {
        "best_model": best_name,
        "holdout_accuracy": comparison[best_name]["accuracy"],
        "holdout_macro_f1": best_f1,
        "majority_baseline": baseline,
        "model_comparison": comparison,
        "per_class": {k: v for k, v in report.items() if k in le.classes_},
        "confusion_matrix": confusion_matrix(y_te, best_preds, labels=list(range(n_classes))).tolist(),
        "class_labels": list(le.classes_),
        "calibration": calibration,
        "train_rows": int(len(y_tr)),
        "holdout_rows": int(len(y_te)),
    }
    return bundle, metrics


def save_bundle(bundle: CategorizerBundle, path) -> None:
    joblib.dump(bundle, path)


def load_bundle(path) -> CategorizerBundle:
    return joblib.load(path)
