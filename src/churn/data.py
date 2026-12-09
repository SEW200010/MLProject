"""Load the bank churn CSV, clean it and split it into train and test parts."""
import pandas as pd
from sklearn.model_selection import train_test_split

ID_COLUMNS = ["RowNumber", "CustomerId", "Surname"]
NUMERIC = ["CreditScore", "Age", "Tenure", "Balance", "NumOfProducts", "EstimatedSalary"]
BINARY = ["Gender", "HasCrCard", "IsActiveMember"]
CATEG = ["Geography"]
FEATURES = NUMERIC + BINARY + CATEG
TARGET = "Exited"

REQUIRED_COLUMNS = FEATURES + [TARGET]


def load_data(path: str) -> pd.DataFrame:
    """Read the CSV file and check that every needed column is there."""
    df = pd.read_csv(path)
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns in {path}: {missing}")
    return df


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Drop ID columns and turn Gender into 0/1 (a fixed rule, so it cannot leak)."""
    df = df.drop(columns=[c for c in ID_COLUMNS if c in df.columns]).copy()
    if not pd.api.types.is_numeric_dtype(df["Gender"]):
        df["Gender"] = df["Gender"].map({"Female": 0, "Male": 1})
    if df[FEATURES].isna().any().any():
        raise ValueError("Data has missing values after cleaning")
    return df


def split(df: pd.DataFrame, test_size: float = 0.20, seed: int = 42):
    """Stratified 80:20 split. The test part is used only once, at the end."""
    train, test = train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=seed)
    return (
        train[FEATURES].reset_index(drop=True),
        train[TARGET].reset_index(drop=True),
        test[FEATURES].reset_index(drop=True),
        test[TARGET].reset_index(drop=True),
    )
