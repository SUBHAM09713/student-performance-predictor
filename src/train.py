"""Train and compare models, then save the best one.

Usage:
    python -m src.train                  # early-warning model (no G1/G2)
    python -m src.train --use-grades     # model that also uses G1 and G2
    python -m src.train --subject portuguese
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             r2_score)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from src.data import load
from src.features import make_preprocessor, split_xy

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
SEED = 42


def candidate_models(task: str) -> dict:
    if task == "regression":
        return {
            "baseline (mean)": DummyRegressor(),
            "linear regression": LinearRegression(),
            "random forest": RandomForestRegressor(n_estimators=300, random_state=SEED),
        }
    return {
        "baseline (majority)": DummyClassifier(),
        "logistic regression": LogisticRegression(max_iter=1000),
        "random forest": RandomForestClassifier(
            n_estimators=300, class_weight="balanced", random_state=SEED),
    }


def evaluate(task: str, model, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    if task == "regression":
        return {"MAE": mean_absolute_error(y_test, pred), "R2": r2_score(y_test, pred)}
    return {"accuracy": accuracy_score(y_test, pred), "F1": f1_score(y_test, pred)}


def run(task: str, subject: str, use_grades: bool) -> dict:
    df = load(subject)
    X, y = split_xy(df, use_grades, task)
    stratify = y if task == "classification" else None
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=SEED, stratify=stratify)

    # Pick the model by 5-fold cross-validation on the training set only,
    # so the test set stays untouched until the very end.
    scoring = "neg_mean_absolute_error" if task == "regression" else "f1"
    print(f"\n=== {task} | subject={subject} | use G1/G2={use_grades} ===")
    best_name, best_score, best_pipe = None, -np.inf, None
    for name, model in candidate_models(task).items():
        pipe = Pipeline([("prep", make_preprocessor(use_grades)), ("model", model)])
        scores = cross_val_score(pipe, X_train, y_train, cv=5, scoring=scoring)
        print(f"{name:22s} CV {scoring}: {scores.mean():.3f} ± {scores.std():.3f}")
        if scores.mean() > best_score and not name.startswith("baseline"):
            best_name, best_score, best_pipe = name, scores.mean(), pipe

    best_pipe.fit(X_train, y_train)
    metrics = evaluate(task, best_pipe, X_test, y_test)
    print(f"Best: {best_name} -> test {metrics}")

    MODELS_DIR.mkdir(exist_ok=True)
    tag = f"{task}_{subject}_{'with' if use_grades else 'no'}_grades"
    joblib.dump(best_pipe, MODELS_DIR / f"{tag}.joblib")
    return {"model": best_name, **{k: round(v, 3) for k, v in metrics.items()}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--subject", default="math", choices=["math", "portuguese"])
    parser.add_argument("--use-grades", action="store_true",
                        help="include G1 and G2 as features")
    args = parser.parse_args()

    results = {task: run(task, args.subject, args.use_grades)
               for task in ("regression", "classification")}
    MODELS_DIR.mkdir(exist_ok=True)
    out = MODELS_DIR / f"metrics_{args.subject}_{'with' if args.use_grades else 'no'}_grades.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nSaved models and {out.name} to {MODELS_DIR}")


if __name__ == "__main__":
    main()
