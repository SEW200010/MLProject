# Bank Customer Churn Prediction: Bagged Logit Leaf Model

Production package for my final-year research project at the University of Jaffna
(supervisor: Prof. A. Ramanan). The research notebook re-evaluates five models from a published
study and proposes a hybrid **Bagged LLM+** (decision-tree segments + one logistic regression per
segment, bagged 30 times). This package turns that final model into reusable, tested code.

## Results (locked test set, 2,000 customers)

| Model | F1 (leavers) | Recall | Precision |
|---|---|---|---|
| Bagged LLM+ (M2) | 63.6 | 68.1 | 59.7 |

Cross-validated F1 (25 rounds): 61.8 ± 2.0, statistically equal to a fairly tuned Random Forest
but explainable through its customer segments.

## Project structure

```
configs/config.yaml   settings
src/churn/            data, features, models, train, evaluate, predict
tests/                pytest unit tests
notebooks/            research notebook (full re-evaluation)
```

## Run

```bash
pip install -e ".[dev]"
pytest                                   # run tests
python -m churn.train                    # train and save models/model.joblib
python -m churn.predict                  # predict for an example customer
```

Data: Kaggle bank churn dataset (10,000 customers, 20.4% churn). Put it at `data/churn.csv`.
