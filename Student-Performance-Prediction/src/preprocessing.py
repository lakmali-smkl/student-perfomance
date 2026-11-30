"""Shared feature definitions, validation checks and preprocessing pipeline.

Used by the notebooks and, later, by the Streamlit app, so that training and
deployment always use the same features.
"""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TARGET = "G3"
PREVIOUS_GRADES = ["G1", "G2"]
RANDOM_STATE = 42
TEST_SIZE = 0.2

NUMERIC = ["age", "failures", "absences"]
ORDINAL = ["Medu", "Fedu", "traveltime", "studytime", "famrel",
           "freetime", "goout", "Dalc", "Walc", "health"]

# Allowed values from dataset/student.txt. The first value is the reference
# category, which is dropped when encoding.
YES_NO = ["no", "yes"]
JOBS = ["other", "at_home", "health", "services", "teacher"]
CATEGORIES = {
    "school": ["GP", "MS"],
    "sex": ["F", "M"],
    "address": ["U", "R"],
    "famsize": ["GT3", "LE3"],
    "Pstatus": ["T", "A"],
    "schoolsup": YES_NO, "famsup": YES_NO, "paid": YES_NO,
    "activities": YES_NO, "nursery": YES_NO, "higher": YES_NO,
    "internet": YES_NO, "romantic": YES_NO,
    "Mjob": JOBS, "Fjob": JOBS,
    "reason": ["course", "home", "other", "reputation"],
    "guardian": ["mother", "father", "other"],
}

# Allowed (minimum, maximum) from dataset/student.txt
RANGES = {
    "age": (15, 22), "Medu": (0, 4), "Fedu": (0, 4),
    "traveltime": (1, 4), "studytime": (1, 4), "failures": (0, 4),
    "famrel": (1, 5), "freetime": (1, 5), "goout": (1, 5),
    "Dalc": (1, 5), "Walc": (1, 5), "health": (1, 5),
    "absences": (0, 93), "G1": (0, 20), "G2": (0, 20), "G3": (0, 20),
}

EARLY_FEATURES = NUMERIC + ORDINAL + list(CATEGORIES)
LATE_FEATURES = EARLY_FEATURES + PREVIOUS_GRADES
EARLY_NO_ABSENCES = [c for c in EARLY_FEATURES if c != "absences"]
LATE_NO_ABSENCES = [c for c in LATE_FEATURES if c != "absences"]
FEATURE_SETS = {
    "Early": EARLY_FEATURES,
    "Early, no absences": EARLY_NO_ABSENCES,
    "Late": LATE_FEATURES,
    "Late, no absences": LATE_NO_ABSENCES,
}


def find_invalid_values(df):
    """Return {column: number of present values outside the documented values}."""
    problems = {}
    for col, (low, high) in RANGES.items():
        if col in df:
            count = int((df[col].notna() & ~df[col].between(low, high)).sum())
            if count:
                problems[col] = count
    for col, allowed in CATEGORIES.items():
        if col in df:
            count = int((df[col].notna() & ~df[col].isin(allowed)).sum())
            if count:
                problems[col] = count
    return problems


def split_data(df):
    """Shuffled 80/20 split, stratified by grade band so that zero, low, middle
    and high grades appear in similar proportions in both sets."""
    bands = pd.cut(df[TARGET], bins=[-1, 0, 9, 13, 20],
                   labels=["zero", "1-9", "10-13", "14-20"])
    return train_test_split(df, test_size=TEST_SIZE, shuffle=True,
                            random_state=RANDOM_STATE, stratify=bands)


def build_preprocessor(features):
    """Create an unfitted ColumnTransformer for the given feature list."""
    number_cols = [c for c in features if c not in CATEGORIES]
    category_cols = [c for c in features if c in CATEGORIES]

    number_steps = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    category_steps = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(
            categories=[CATEGORIES[c] for c in category_cols],
            drop="first", handle_unknown="error", sparse_output=False)),
    ])
    return ColumnTransformer([
        ("number", number_steps, number_cols),
        ("category", category_steps, category_cols),
    ], verbose_feature_names_out=False)
