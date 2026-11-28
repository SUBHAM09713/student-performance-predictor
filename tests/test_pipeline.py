"""Quick checks that the features and pipeline work, using made-up rows
with the same columns as the real dataset (no download needed)."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline

from src.features import (CATEGORICAL, NUMERIC, PASS_MARK, PERIOD_GRADES,
                          make_preprocessor, split_xy)

CHOICES = {
    "school": ["GP", "MS"], "sex": ["F", "M"], "address": ["U", "R"],
    "famsize": ["GT3", "LE3"], "Pstatus": ["T", "A"],
    "Mjob": ["teacher", "health", "services", "at_home", "other"],
    "Fjob": ["teacher", "health", "services", "at_home", "other"],
    "reason": ["course", "home", "reputation", "other"],
    "guardian": ["mother", "father", "other"],
}


def fake_df(n=60, seed=0):
    rng = np.random.default_rng(seed)
    data = {c: rng.choice(CHOICES.get(c, ["yes", "no"]), n) for c in CATEGORICAL}
    data.update({c: rng.integers(1, 6, n) for c in NUMERIC})
    data.update({c: rng.integers(0, 21, n) for c in PERIOD_GRADES + ["G3"]})
    return pd.DataFrame(data)


def test_grades_are_excluded_by_default():
    X, _ = split_xy(fake_df(), use_period_grades=False, task="regression")
    assert "G1" not in X.columns and "G2" not in X.columns and "G3" not in X.columns


def test_pass_fail_labels():
    df = fake_df()
    _, y = split_xy(df, use_period_grades=True, task="classification")
    assert set(y.unique()) <= {0, 1}
    assert (y == (df["G3"] >= PASS_MARK)).all()


def test_pipeline_fits_and_predicts():
    X, y = split_xy(fake_df(), use_period_grades=False, task="regression")
    pipe = Pipeline([("prep", make_preprocessor(False)), ("model", LinearRegression())])
    pipe.fit(X, y)
    assert pipe.predict(X.head(3)).shape == (3,)
