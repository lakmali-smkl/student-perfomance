"""Models, hyperparameter grids and evaluation helpers shared by the notebooks."""

import numpy as np
from sklearn.base import clone
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (GradientBoostingRegressor, RandomForestClassifier,
                              RandomForestRegressor)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score)
from sklearn.model_selection import (GridSearchCV, KFold, RepeatedKFold,
                                     StratifiedKFold)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from preprocessing import RANDOM_STATE, TARGET, build_preprocessor

PASS_MARK = 10  # pass mark on the 0-20 scale
N_JOBS = 4  # parallel workers; more can run out of memory

REGRESSORS = {
    "Baseline (mean)": DummyRegressor(strategy="mean"),
    "Linear Regression": LinearRegression(),
    "Decision Tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
    "Random Forest": RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE),
    "Gradient Boosting": GradientBoostingRegressor(random_state=RANDOM_STATE),
}

# Linear Regression has no hyperparameters to tune.
REGRESSION_GRIDS = {
    "Decision Tree": {
        "model__max_depth": [2, 3, 4, 6],
        "model__min_samples_leaf": [5, 10, 20],
    },
    "Random Forest": {
        "model__max_depth": [None, 5, 10],
        "model__min_samples_leaf": [1, 3, 5],
        "model__max_features": [0.33, 0.66, 1.0],
    },
    "Gradient Boosting": {
        "model__n_estimators": [50, 100, 200],
        "model__learning_rate": [0.03, 0.1],
        "model__max_depth": [2, 3],
        "model__subsample": [0.7, 1.0],
    },
}

CLASSIFIERS = {
    "Baseline (majority)": DummyClassifier(strategy="most_frequent"),
    "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced"),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=4, min_samples_leaf=10, class_weight="balanced", random_state=RANDOM_STATE),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, min_samples_leaf=3, class_weight="balanced", random_state=RANDOM_STATE),
}

CV = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
REPEATED_CV = RepeatedKFold(n_splits=5, n_repeats=5, random_state=RANDOM_STATE)
STRATIFIED_CV = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

SCORING = {
    "MAE": "neg_mean_absolute_error",
    "MSE": "neg_mean_squared_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}


def make_pipeline(model, features):
    """Preprocessing and model in one object, so cross-validation refits both."""
    return Pipeline([("preprocess", build_preprocessor(features)), ("model", clone(model))])


def regression_metrics(y_true, y_pred):
    mse = mean_squared_error(y_true, y_pred)
    return {"MAE": mean_absolute_error(y_true, y_pred), "MSE": mse,
            "RMSE": np.sqrt(mse), "R2": r2_score(y_true, y_pred)}


def bootstrap_ci(y_true, predictions, metric, n=2000, seed=RANDOM_STATE):
    """95% percentile bootstrap interval for metric(y_true, *predictions)."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    predictions = [np.asarray(p) for p in predictions]
    values = []
    for _ in range(n):
        i = rng.integers(0, len(y_true), len(y_true))
        values.append(metric(y_true[i], *[p[i] for p in predictions]))
    return np.percentile(values, [2.5, 97.5])


def tune(name, features, train):
    """Grid-search one regressor on training data. Returns (fitted pipeline, parameters)."""
    pipe = make_pipeline(REGRESSORS[name], features)
    if name not in REGRESSION_GRIDS:
        return pipe.fit(train[features], train[TARGET]), {}
    search = GridSearchCV(pipe, REGRESSION_GRIDS[name], cv=CV, n_jobs=N_JOBS,
                          scoring="neg_root_mean_squared_error")
    search.fit(train[features], train[TARGET])
    return search.best_estimator_, search.best_params_
