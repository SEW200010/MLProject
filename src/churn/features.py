"""Feature engineering and preprocessing for LLM+ (same as notebook Part H2-H3)."""
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from churn.data import BINARY, NUMERIC


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Four extra features from fixed formulas (they learn nothing, so they cannot leak)."""
    X = X.copy()
    X["AgeSq"] = (X["Age"] - 40) ** 2
    X["ZeroBalance"] = (X["Balance"] == 0).astype(int)
    X["Products"] = X["NumOfProducts"].astype(str)
    X["OldInactive"] = ((X["Age"] >= 45) & (X["IsActiveMember"] == 0)).astype(int)
    return X


def make_preprocessor() -> Pipeline:
    """Add features -> scale numeric -> keep 0/1 -> one-hot Geography and Products."""
    return Pipeline([
        ("fe", FunctionTransformer(add_features)),
        ("ct", ColumnTransformer([
            ("num", StandardScaler(), NUMERIC + ["AgeSq"]),
            ("bin", "passthrough", BINARY + ["ZeroBalance", "OldInactive"]),
            ("cat", OneHotEncoder(handle_unknown="ignore"), ["Geography", "Products"]),
        ])),
    ])
