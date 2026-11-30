"""Tests. Run from the project folder:  python -m pytest -v"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from modeling import make_pipeline, REGRESSORS, regression_metrics
from prediction import load_info, load_model, predict, validate_input
from preprocessing import (EARLY_FEATURES, FEATURE_SETS, TARGET, build_preprocessor,
                           find_invalid_values, split_data)

MODES = ["early", "late"]


@pytest.fixture(scope="module")
def df():
    return pd.read_csv(ROOT / "dataset" / "student-mat.csv", sep=";")


@pytest.fixture(scope="module")
def info():
    return load_info()


@pytest.fixture
def student(df):
    return df.iloc[0].drop(TARGET).to_dict()


def run(mode, info, values):
    m = info["models"][mode]
    return predict(load_model(mode), values, m["features"], m["interval_half_width"], info["pass_mark"])


# --- Data and preprocessing ---------------------------------------------------
def test_dataset_is_valid(df):
    assert df.shape == (395, 33)
    assert df.isnull().sum().sum() == 0
    assert find_invalid_values(df) == {}


def test_find_invalid_values_detects_problems(df):
    bad = df.copy()
    bad.loc[0, "age"] = 99
    bad.loc[1, "sex"] = "X"
    assert find_invalid_values(bad) == {"age": 1, "sex": 1}


def test_split_is_reproducible_and_disjoint(df):
    train, test = split_data(df)
    train2, test2 = split_data(df)
    assert list(train.index) == list(train2.index) and list(test.index) == list(test2.index)
    assert set(train.index).isdisjoint(test.index)
    assert (len(train), len(test)) == (316, 79)


def test_target_never_used_as_feature():
    for features in FEATURE_SETS.values():
        assert TARGET not in features


def test_early_sets_exclude_previous_grades():
    for name in ["Early", "Early, no absences"]:
        assert not {"G1", "G2"} & set(FEATURE_SETS[name])


def test_preprocessor_learns_from_training_only(df):
    train, _ = split_data(df)
    pre = build_preprocessor(EARLY_FEATURES).fit(train[EARLY_FEATURES])
    assert np.isclose(pre.named_transformers_["number"]["scale"].mean_[0], train["age"].mean())


def test_preprocessor_fills_missing_values(df):
    train, test = split_data(df)
    pre = build_preprocessor(EARLY_FEATURES).fit(train[EARLY_FEATURES])
    row = test[EARLY_FEATURES].head(1).astype({"age": float}).copy()
    row.loc[:, ["age", "sex"]] = np.nan
    assert not np.isnan(pre.transform(row)).any()


def test_preprocessor_rejects_unknown_category(df):
    train, test = split_data(df)
    pre = build_preprocessor(EARLY_FEATURES).fit(train[EARLY_FEATURES])
    row = test[EARLY_FEATURES].head(1).copy()
    row["sex"] = "X"
    with pytest.raises(ValueError):
        pre.transform(row)


def test_pipelines_do_not_share_models(df):
    """Regression test: fitting one pipeline must not change another."""
    a = make_pipeline(REGRESSORS["Linear Regression"], FEATURE_SETS["Early"]).fit(df[FEATURE_SETS["Early"]], df[TARGET])
    before = a.predict(df[FEATURE_SETS["Early"]])
    make_pipeline(REGRESSORS["Linear Regression"], FEATURE_SETS["Late"]).fit(df[FEATURE_SETS["Late"]], df[TARGET])
    assert np.array_equal(before, a.predict(df[FEATURE_SETS["Early"]]))


# --- Model loading --------------------------------------------------------------
@pytest.mark.parametrize("mode", MODES)
def test_model_loads_with_expected_features(mode, info):
    model = load_model(mode)
    features = info["models"][mode]["features"]
    assert list(model.feature_names_in_) == features
    assert "absences" not in features


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        load_model("middle")


@pytest.mark.parametrize("mode", MODES)
def test_saved_model_reproduces_reported_score(mode, info, df):
    _, test = split_data(df)
    m = info["models"][mode]
    pred = load_model(mode).predict(test[m["features"]])
    assert np.isclose(regression_metrics(test[TARGET], pred)["RMSE"], m["test"]["RMSE"])


# --- Predictions ----------------------------------------------------------------
@pytest.mark.parametrize("mode", MODES)
def test_predictions_are_valid_grades(mode, info, df):
    for _, row in df.head(40).iterrows():
        r = run(mode, info, row.to_dict())
        assert 0 <= r["low"] <= r["grade"] <= r["high"] <= 20
        assert r["passes"] == (r["grade"] >= info["pass_mark"])


@pytest.mark.parametrize("mode", MODES)
def test_prediction_is_repeatable_and_ignores_input_order(mode, info, student):
    reordered = dict(reversed(list(student.items())))
    assert run(mode, info, student)["grade"] == run(mode, info, reordered)["grade"]


def test_late_model_beats_early_and_baseline(info):
    early, late = (info["models"][m]["test"]["RMSE"] for m in MODES)
    assert late < early < info["baseline"]["RMSE"]


# --- Input validation -----------------------------------------------------------
def test_valid_student_has_no_errors(info, student):
    assert validate_input(student, info["models"]["late"]["features"]) == []


@pytest.mark.parametrize("column, value", [
    ("age", 14), ("age", 23), ("age", None), ("age", float("nan")), ("age", "sixteen"), ("age", 16.5),
    ("age", float("inf")), ("age", True), ("sex", "X"), ("sex", None), ("sex", ""), ("Mjob", "pilot"),
    ("studytime", 0), ("studytime", 5), ("G1", -1), ("G2", 21), ("G2", None),
])
def test_invalid_values_are_rejected(column, value, info, student):
    student[column] = value
    errors = validate_input(student, info["models"]["late"]["features"])
    assert len(errors) == 1 and errors[0].startswith(column)
    with pytest.raises(ValueError):
        run("late", info, student)


@pytest.mark.parametrize("column", ["age", "school", "G1"])
def test_missing_column_is_rejected(column, info, student):
    del student[column]
    with pytest.raises(ValueError, match=column):
        run("late", info, student)


# --- Application ----------------------------------------------------------------
@pytest.fixture
def app():
    from streamlit.testing.v1 import AppTest
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()


def submit(app):
    return app.button[0].click().run()


def test_app_starts_without_errors(app):
    assert not app.exception
    assert app.title[0].value == "Student Performance Prediction"


def test_app_early_prediction(app):
    submit(app)
    assert not app.exception and not app.error
    assert "/ 20" in [m for m in app.metric if m.label == "Predicted final grade"][0].value


def test_app_requires_grades_in_late_mode(app):
    app.radio(key="mode").set_value("late").run()
    submit(app)
    assert len(app.error) == 2
    assert not [m for m in app.metric if m.label == "Predicted final grade"]


def test_app_late_prediction(app):
    app.radio(key="mode").set_value("late").run()
    app.number_input(key="G1").set_value(15)
    app.number_input(key="G2").set_value(15)
    submit(app)
    assert not app.exception and not app.error
    value = [m for m in app.metric if m.label == "Predicted final grade"][0].value
    assert 12 <= float(value.split()[0]) <= 18


def test_app_shows_warning_with_result(app):
    submit(app)
    assert any("sole basis" in w.value for w in app.warning)
