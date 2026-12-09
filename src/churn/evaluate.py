"""Metrics for the leaver class and cut-off tuning on training data only."""
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

THRESHOLD_GRID = np.round(np.arange(0.01, 1.00, 0.01), 2)


def scores(y, pred) -> dict:
    return {
        "accuracy": round(accuracy_score(y, pred) * 100, 2),
        "precision": round(precision_score(y, pred, zero_division=0) * 100, 2),
        "recall": round(recall_score(y, pred) * 100, 2),
        "f1": round(f1_score(y, pred) * 100, 2),
    }


def best_threshold(y, prob) -> float:
    f1s = [f1_score(y, (prob >= t).astype(int), zero_division=0) for t in THRESHOLD_GRID]
    return float(THRESHOLD_GRID[int(np.argmax(f1s))])


def tune_threshold(model, X, y, seed: int = 42) -> float:
    """Inner 5-fold on the TRAINING data gives a probability per customer; keep the cut-off with best F1."""
    inner = StratifiedKFold(5, shuffle=True, random_state=seed)
    oof = cross_val_predict(model, X, y, cv=inner, method="predict_proba")[:, 1]
    return best_threshold(y, oof)


def confusion(y, pred) -> dict:
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
