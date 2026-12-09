import numpy as np
import pandas as pd
import pytest

from churn.data import FEATURES, clean, split
from churn.evaluate import best_threshold, scores
from churn.features import add_features, make_preprocessor
from churn.models import BaggedLLM, LogitLeafModel, build_model


def fake_data(n=400, seed=0):
    rng = np.random.RandomState(seed)
    df = pd.DataFrame({
        "RowNumber": range(n), "CustomerId": range(n), "Surname": ["x"] * n,
        "CreditScore": rng.randint(350, 850, n),
        "Geography": rng.choice(["France", "Spain", "Germany"], n),
        "Gender": rng.choice(["Female", "Male"], n),
        "Age": rng.randint(18, 90, n),
        "Tenure": rng.randint(0, 11, n),
        "Balance": np.where(rng.rand(n) < 0.3, 0.0, rng.uniform(1e4, 2.5e5, n)),
        "NumOfProducts": rng.randint(1, 5, n),
        "HasCrCard": rng.randint(0, 2, n),
        "IsActiveMember": rng.randint(0, 2, n),
        "EstimatedSalary": rng.uniform(1e3, 2e5, n),
    })
    df["Exited"] = ((df["Age"] > 50) | (rng.rand(n) < 0.1)).astype(int)
    return df


CFG = {"data": {"seed": 0}, "model": {"n_models": 3, "max_depth": 3, "min_samples_leaf": 10,
                                       "weighted": True, "tree_features": 0.6}}


def test_clean_drops_ids_and_encodes_gender():
    df = clean(fake_data())
    assert "Surname" not in df.columns
    assert set(df["Gender"].unique()) <= {0, 1}


def test_split_is_stratified():
    Xtr, ytr, Xte, yte = split(clean(fake_data()), 0.2, 0)
    assert len(Xte) == 80
    assert abs(ytr.mean() - yte.mean()) < 0.05
    assert list(Xtr.columns) == FEATURES


def test_add_features():
    X = add_features(clean(fake_data())[FEATURES])
    assert {"AgeSq", "ZeroBalance", "Products", "OldInactive"} <= set(X.columns)
    assert (X["AgeSq"] >= 0).all()


def test_preprocessor_output_has_no_nan():
    X = clean(fake_data())[FEATURES]
    out = make_preprocessor().fit_transform(X)
    assert not np.isnan(np.asarray(out, float)).any()


@pytest.mark.parametrize("model", [LogitLeafModel(3, 10), BaggedLLM(3, 3, 10, random_state=0)])
def test_probabilities_in_range(model):
    df = clean(fake_data())
    X = make_preprocessor().fit_transform(df[FEATURES])
    p = model.fit(X, df["Exited"]).predict_proba(X)
    assert p.shape == (len(df), 2)
    assert ((p >= 0) & (p <= 1)).all()
    assert np.allclose(p.sum(axis=1), 1)


def test_full_pipeline_beats_chance():
    Xtr, ytr, Xte, yte = split(clean(fake_data(1000)), 0.2, 0)
    model = build_model(CFG).fit(Xtr, ytr)
    pred = (model.predict_proba(Xte)[:, 1] >= 0.5).astype(int)
    assert scores(yte, pred)["f1"] > 50


def test_best_threshold_in_grid():
    y = np.array([0, 0, 1, 1])
    t = best_threshold(y, np.array([0.1, 0.2, 0.7, 0.9]))
    assert 0.2 < t <= 0.7
