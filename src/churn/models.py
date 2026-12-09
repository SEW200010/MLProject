"""Logit Leaf Model and Bagged LLM+ (same logic as notebook Part H)."""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.class_weight import compute_sample_weight

from churn.features import make_preprocessor


def _fit_leaf_models(X, y, w, leaves, C=1.0):
    """Stage 2: one logistic regression per tree leaf (or a fixed rate if the leaf has one class)."""
    models = {}
    for leaf in np.unique(leaves):
        j = leaves == leaf
        if len(np.unique(y[j])) < 2:
            models[leaf] = float(np.average(y[j], weights=w[j]))
        else:
            models[leaf] = LogisticRegression(C=C, max_iter=2000).fit(X[j], y[j], sample_weight=w[j])
    return models


def _leaf_proba(X, leaves, models):
    p = np.empty(len(X))
    for leaf in np.unique(leaves):
        j = leaves == leaf
        m = models[leaf]
        p[j] = m if isinstance(m, float) else m.predict_proba(X[j])[:, 1]
    return p


class LogitLeafModel(BaseEstimator, ClassifierMixin):
    """Stage 1: decision tree -> customer segments. Stage 2: one logistic regression per segment."""

    def __init__(self, max_depth=4, min_samples_leaf=100, weighted=False, C=1.0, random_state=42):
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.weighted = weighted
        self.C = C
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        w = compute_sample_weight("balanced", y) if self.weighted else np.ones(len(y))
        self.tree_ = DecisionTreeClassifier(
            criterion="entropy", max_depth=self.max_depth,
            min_samples_leaf=self.min_samples_leaf, random_state=self.random_state,
        ).fit(X, y, sample_weight=w)
        self.leaf_models_ = _fit_leaf_models(X, y, w, self.tree_.apply(X), self.C)
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        p = _leaf_proba(X, self.tree_.apply(X), self.leaf_models_)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class BaggedLLM(BaseEstimator, ClassifierMixin):
    """Average of n LLM+ models, each on a bootstrap sample with trees on a random share of features."""

    def __init__(self, n_models=30, max_depth=5, min_samples_leaf=100, weighted=True,
                 tree_features=0.6, random_state=0):
        self.n_models = n_models
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.weighted = weighted
        self.tree_features = tree_features
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        self.classes_ = np.array([0, 1])
        rng = np.random.RandomState(self.random_state)
        self.members_ = []
        n_feats = max(2, int(self.tree_features * X.shape[1]))
        for _ in range(self.n_models):
            idx = rng.choice(len(y), len(y), replace=True)
            feats = np.sort(rng.choice(X.shape[1], n_feats, replace=False))
            seed = rng.randint(1_000_000)
            Xi, yi = X[idx], y[idx]
            w = compute_sample_weight("balanced", yi) if self.weighted else np.ones(len(yi))
            tree = DecisionTreeClassifier(
                criterion="entropy", max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf, random_state=seed,
            ).fit(Xi[:, feats], yi, sample_weight=w)
            lm = _fit_leaf_models(Xi, yi, w, tree.apply(Xi[:, feats]))
            self.members_.append((feats, tree, lm))
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        P = np.zeros(len(X))
        for feats, tree, lm in self.members_:
            P += _leaf_proba(X, tree.apply(X[:, feats]), lm)
        P /= len(self.members_)
        return np.column_stack([1 - P, P])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def build_model(cfg: dict) -> Pipeline:
    """Preprocessing + Bagged LLM+ in one pipeline, from the config settings."""
    m = cfg["model"]
    return Pipeline([
        ("prep", make_preprocessor()),
        ("model", BaggedLLM(
            n_models=m["n_models"], max_depth=m["max_depth"], min_samples_leaf=m["min_samples_leaf"],
            weighted=m["weighted"], tree_features=m["tree_features"], random_state=cfg["data"]["seed"],
        )),
    ])
