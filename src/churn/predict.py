"""Load the saved model and predict churn for new customers.

Run:  python -m churn.predict
"""
import joblib
import pandas as pd

from churn.data import clean


class ChurnPredictor:
    def __init__(self, model_path: str = "models/model.joblib"):
        bundle = joblib.load(model_path)
        self.model = bundle["model"]
        self.threshold = bundle["threshold"]
        self.features = bundle["features"]
        self.metadata = bundle["metadata"]

    def predict(self, customers: list[dict]) -> list[dict]:
        df = clean(pd.DataFrame(customers))[self.features]
        prob = self.model.predict_proba(df)[:, 1]
        return [
            {"churn_probability": round(float(p), 4), "will_churn": bool(p >= self.threshold)}
            for p in prob
        ]


if __name__ == "__main__":
    example = {
        "CreditScore": 619, "Geography": "France", "Gender": "Female", "Age": 42, "Tenure": 2,
        "Balance": 0.0, "NumOfProducts": 1, "HasCrCard": 1, "IsActiveMember": 1, "EstimatedSalary": 101348.88,
    }
    print(ChurnPredictor().predict([example]))
