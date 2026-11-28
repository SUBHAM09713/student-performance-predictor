"""Feature definitions and the preprocessing pipeline."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "G3"          # final grade, 0-20
PASS_MARK = 10         # Portuguese schools pass at 10/20

# Columns that are text categories (yes/no, school name, job type, ...)
CATEGORICAL = [
    "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob",
    "reason", "guardian", "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic",
]

# Numeric columns. Most are 1-5 survey scales, so scaling is fine.
NUMERIC = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health", "absences",
]

# Grades from the 1st and 2nd terms. They predict G3 very well, but if we use
# them we can only predict at the end of the year. Leaving them out gives an
# "early warning" model that works from day one.
PERIOD_GRADES = ["G1", "G2"]


def feature_columns(use_period_grades: bool) -> tuple[list[str], list[str]]:
    numeric = NUMERIC + (PERIOD_GRADES if use_period_grades else [])
    return CATEGORICAL, numeric


def split_xy(df: pd.DataFrame, use_period_grades: bool, task: str):
    """Return X and y. task is 'regression' (grade) or 'classification' (pass/fail)."""
    cat, num = feature_columns(use_period_grades)
    X = df[cat + num]
    if task == "regression":
        y = df[TARGET]
    elif task == "classification":
        y = (df[TARGET] >= PASS_MARK).astype(int)
    else:
        raise ValueError(f"unknown task: {task}")
    return X, y


def make_preprocessor(use_period_grades: bool) -> ColumnTransformer:
    cat, num = feature_columns(use_period_grades)
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat),
        ("num", StandardScaler(), num),
    ])
