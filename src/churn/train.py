"""Train the final Bagged LLM+ (M2), test it once on the locked test set, and save it.

Run:  python -m churn.train --config configs/config.yaml
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import sklearn

from churn import __version__
from churn.config import load_config
from churn.data import FEATURES, clean, load_data, split
from churn.evaluate import confusion, scores, tune_threshold
from churn.models import build_model


def train(cfg: dict) -> dict:
    d = cfg["data"]
    df = clean(load_data(d["path"]))
    Xtr, ytr, Xte, yte = split(df, d["test_size"], d["seed"])

    model = build_model(cfg)
    threshold = (tune_threshold(build_model(cfg), Xtr, ytr, d["seed"])
                 if cfg["threshold"]["tune"] else cfg["threshold"]["default"])
    model.fit(Xtr, ytr)

    pred = (model.predict_proba(Xte)[:, 1] >= threshold).astype(int)
    metrics = {**scores(yte, pred), "threshold": threshold, "confusion": confusion(yte, pred)}

    out = cfg["output"]
    Path(out["model_path"]).parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "threshold": threshold,
        "features": FEATURES,
        "metadata": {
            "package_version": __version__,
            "sklearn_version": sklearn.__version__,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "model_settings": cfg["model"],
            "train_rows": len(Xtr),
        },
    }
    joblib.dump(bundle, out["model_path"])
    Path(out["metrics_path"]).write_text(json.dumps(metrics, indent=2))
    return metrics


def main():
    parser = argparse.ArgumentParser(description="Train the churn model")
    parser.add_argument("--config", default="configs/config.yaml")
    args = parser.parse_args()
    metrics = train(load_config(args.config))
    print("Test set results:", json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
