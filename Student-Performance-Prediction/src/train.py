"""Train and save the models used by the app.

Run from the project folder:  python src/train.py

Two models are saved, both without `absences` (see notebook 11):
    early  no previous grades
    late   G1 and G2 known
For each, the algorithm with the lowest cross-validated RMSE is selected.
"""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict, cross_validate

from modeling import (CV, N_JOBS, PASS_MARK, REGRESSORS, REPEATED_CV, regression_metrics,
                      tune)
from preprocessing import (EARLY_NO_ABSENCES, LATE_NO_ABSENCES, TARGET, split_data)

ROOT = Path(__file__).resolve().parents[1]
MODES = {"early": EARLY_NO_ABSENCES, "late": LATE_NO_ABSENCES}


def cv_rmse(pipe, features, train):
    scores = cross_validate(pipe, train[features], train[TARGET], cv=REPEATED_CV,
                            scoring="neg_root_mean_squared_error", n_jobs=N_JOBS)
    return -scores["test_score"].mean()


def main():
    df = pd.read_csv(ROOT / "dataset" / "student-mat.csv", sep=";")
    train, test = split_data(df)
    y_train, y_test = train[TARGET], test[TARGET]
    info = {"pass_mark": PASS_MARK, "sklearn_version": sklearn.__version__,
            "training_students": len(train), "test_students": len(test),
            "baseline": {k: float(v) for k, v in regression_metrics(
                y_test, np.full(len(test), y_train.mean())).items()},
            "models": {}}

    for mode, features in MODES.items():
        candidates = {}
        for name in REGRESSORS:
            if name.startswith("Baseline"):
                continue
            pipe, _ = tune(name, features, train)
            candidates[name] = (cv_rmse(pipe, features, train), pipe)
        name = min(candidates, key=lambda n: candidates[n][0])
        score, pipe = candidates[name]

        errors = np.abs(y_train - cross_val_predict(clone(pipe), train[features], y_train, cv=CV))
        half_width = float(np.quantile(errors, 0.90))
        pred = pipe.predict(test[features])
        metrics = {k: float(v) for k, v in regression_metrics(y_test, pred).items()}
        metrics["pass_fail_accuracy"] = float(((pred >= PASS_MARK) == (y_test >= PASS_MARK)).mean())
        failed = y_test < PASS_MARK
        metrics["fail_recall"] = float((pred[failed] < PASS_MARK).mean())
        metrics["interval_coverage"] = float((np.abs(y_test - pred) <= half_width).mean())

        joblib.dump(pipe, ROOT / "models" / f"{mode}_model.joblib")
        info["models"][mode] = {"algorithm": name, "features": features, "cv_rmse": float(score),
                                "interval_half_width": half_width, "test": metrics}
        print(mode, name, round(score, 3), {k: round(v, 3) for k, v in metrics.items()})

    (ROOT / "models" / "model_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
