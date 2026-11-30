"""Streamlit app. Run from the project folder:  streamlit run app.py"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT / "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
import streamlit as st

from prediction import load_info, load_model, predict, validate_input
from preprocessing import CATEGORIES, RANGES

BLUE, ORANGE = "#257de0", "#f47230"
sns.set_theme(style="whitegrid")
st.set_page_config(page_title="Student Performance Prediction", layout="wide")

# (column, label, options shown to the user)
EDUCATION = {0: "None", 1: "Primary", 2: "5th to 9th grade", 3: "Secondary", 4: "Higher"}
SCALE = {1: "1 - very low", 2: "2", 3: "3", 4: "4", 5: "5 - very high"}
QUALITY = {1: "1 - very bad", 2: "2", 3: "3", 4: "4", 5: "5 - very good"}
YES_NO = {"no": "No", "yes": "Yes"}
JOBS = {"other": "Other", "at_home": "At home", "health": "Health care", "services": "Services", "teacher": "Teacher"}
FIELDS = {
    "Student": [
        ("school", "School", {"GP": "Gabriel Pereira", "MS": "Mousinho da Silveira"}),
        ("sex", "Sex", {"F": "Female", "M": "Male"}),
        ("age", "Age", None),
        ("address", "Home area", {"U": "Urban", "R": "Rural"}),
        ("health", "Health", QUALITY),
    ],
    "Family": [
        ("famsize", "Family size", {"GT3": "More than 3", "LE3": "3 or fewer"}),
        ("Pstatus", "Parents", {"T": "Living together", "A": "Apart"}),
        ("Medu", "Mother's education", EDUCATION),
        ("Fedu", "Father's education", EDUCATION),
        ("Mjob", "Mother's job", JOBS),
        ("Fjob", "Father's job", JOBS),
        ("guardian", "Guardian", {"mother": "Mother", "father": "Father", "other": "Other"}),
        ("famrel", "Family relationships", QUALITY),
    ],
    "Study": [
        ("studytime", "Weekly study time", {1: "Less than 2 hours", 2: "2 to 5 hours", 3: "5 to 10 hours", 4: "More than 10 hours"}),
        ("failures", "Past class failures", {0: "0", 1: "1", 2: "2", 3: "3 or more"}),
        ("traveltime", "Travel time", {1: "Less than 15 min", 2: "15 to 30 min", 3: "30 min to 1 hour", 4: "More than 1 hour"}),
        ("reason", "Reason for choosing school", {"course": "Course", "home": "Close to home", "other": "Other", "reputation": "Reputation"}),
        ("higher", "Wants higher education", YES_NO),
        ("schoolsup", "Extra school support", YES_NO),
        ("famsup", "Family support", YES_NO),
        ("paid", "Extra paid classes", YES_NO),
        ("nursery", "Attended nursery", YES_NO),
        ("internet", "Internet at home", YES_NO),
    ],
    "Social life": [
        ("activities", "Extra activities", YES_NO),
        ("romantic", "In a relationship", YES_NO),
        ("freetime", "Free time", SCALE),
        ("goout", "Going out with friends", SCALE),
        ("Dalc", "Workday alcohol", SCALE),
        ("Walc", "Weekend alcohol", SCALE),
    ],
}
GRADES = [("G1", "First-period grade"), ("G2", "Second-period grade")]
LABELS = {col: label for fields in FIELDS.values() for col, label, _ in fields} | dict(GRADES)
DEFAULTS = {"age": 16, "Medu": 3, "Fedu": 2, "traveltime": 1, "studytime": 2, "failures": 0, "famrel": 4,
            "freetime": 3, "goout": 3, "Dalc": 1, "Walc": 2, "health": 4, "Mjob": "other", "Fjob": "other",
            "higher": "yes", "internet": "yes", "nursery": "yes", "famsup": "yes"}


@st.cache_resource
def get_model(mode):
    return load_model(mode)


@st.cache_data
def get_info():
    return load_info()


@st.cache_data
def get_data():
    return pd.read_csv(ROOT / "dataset" / "student-mat.csv", sep=";")


def choice(col, label, options):
    """A select box that returns the coded value and shows readable text."""
    keys = list(options)
    default = DEFAULTS.get(col, CATEGORIES.get(col, keys)[0])
    return st.selectbox(label, keys, index=keys.index(default), format_func=options.get, key=col)


def original_column(encoded_name):
    """Map an encoded column such as 'Mjob_teacher' back to 'Mjob'."""
    for col in CATEGORIES:
        if encoded_name.startswith(col + "_"):
            return col
    return encoded_name


def explanation(model, row):
    """SHAP values in grade points, added up for each original feature."""
    encoded = pd.DataFrame(model["preprocess"].transform(row), columns=model["preprocess"].get_feature_names_out())
    values = shap.TreeExplainer(model["model"])(encoded)
    contributions = pd.Series(values.values[0], encoded.columns)
    return float(np.ravel(values.base_values)[0]), contributions.groupby(original_column).sum()


def page_predict(info):
    st.header("Predict a final grade")
    mode = st.radio("What is known?", ["early", "late"], horizontal=True, key="mode",
                    format_func={"early": "Early: no grades yet", "late": "Late: both period grades known"}.get)
    details = info["models"][mode]
    if mode == "early":
        st.warning(f"Early predictions are weak: typically ±{details['interval_half_width']:.0f} grade points.")

    values = {}
    with st.form("student"):
        for section, fields in FIELDS.items():
            st.subheader(section)
            columns = st.columns(4)
            for i, (col, label, options) in enumerate(fields):
                with columns[i % 4]:
                    if options is None:
                        low, high = RANGES[col]
                        values[col] = st.number_input(label, low, high, DEFAULTS[col], step=1, key=col)
                    else:
                        values[col] = choice(col, label, options)
        if mode == "late":
            st.subheader("Grades (0 to 20)")
            columns = st.columns(4)
            for i, (col, label) in enumerate(GRADES):
                with columns[i]:
                    values[col] = st.number_input(label, 0, 20, value=None, step=1, key=col, placeholder="Required")
        submitted = st.form_submit_button("Predict", type="primary")

    if not submitted:
        return
    errors = validate_input(values, details["features"])
    if errors:
        for error in errors:
            column, _, message = error.partition(": ")
            st.error(f"{LABELS.get(column, column)}: {message}")
        return

    model = get_model(mode)
    result = predict(model, values, details["features"], details["interval_half_width"], info["pass_mark"])
    a, b, c = st.columns(3)
    a.metric("Predicted final grade", f"{result['grade']:.1f} / 20")
    b.metric("Likely range", f"{result['low']:.1f} to {result['high']:.1f}",
             help="Covered about 85% of test students. A wider range means less certainty.")
    c.metric(f"Pass mark {info['pass_mark']}", "Above pass mark" if result["passes"] else "Below pass mark")
    if result["low"] < info["pass_mark"] <= result["high"]:
        st.info("The likely range includes the pass mark, so the pass/fail result is uncertain.")

    st.subheader("What influenced this prediction")
    base, contributions = explanation(model, result["row"])
    top = contributions[contributions.abs().nlargest(8).index][::-1]
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.barh([LABELS.get(c, c) for c in top.index], top, color=[BLUE if v >= 0 else ORANGE for v in top], height=0.6)
    ax.axvline(0, color="#666666", linewidth=1)
    ax.set(xlabel="Change in predicted grade (blue raises, orange lowers)")
    ax.grid(axis="y", visible=False)
    sns.despine(left=True)
    st.pyplot(fig)
    plt.close(fig)
    st.caption(f"Starting point: the model's average prediction, {base:.1f}. These SHAP values describe how the model "
               "works. They do not show causes: changing a factor would not necessarily change a student's grade.")
    st.warning("This is an estimate, not a guarantee. Never use it as the sole basis for an academic decision.")


def page_data():
    st.header("Data dashboard")
    df = get_data()
    a, b, c, d = st.columns(4)
    a.metric("Students", len(df))
    b.metric("Average grade", f"{df['G3'].mean():.1f}")
    c.metric("Passed (10 or more)", f"{(df['G3'] >= 10).mean():.0%}")
    d.metric("Grade of 0", int((df["G3"] == 0).sum()))
    left, right = st.columns(2)
    with left:
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.hist(df["G3"], bins=np.arange(-0.5, 21.5), color=BLUE, rwidth=0.9)
        ax.set(title="Final grades", xlabel="Final grade", ylabel="Students")
        ax.grid(axis="x", visible=False)
        sns.despine(left=True)
        st.pyplot(fig)
        plt.close(fig)
    with right:
        options = {"Past class failures": "failures", "Weekly study time level": "studytime",
                   "Mother's education level": "Medu", "Going out level": "goout", "Age": "age"}
        col = options[st.selectbox("Compare final grade by", list(options))]
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df, x=col, y="G3", color=BLUE, width=0.5, ax=ax)
        ax.set(ylabel="Final grade", xlabel="")
        sns.despine(left=True)
        st.pyplot(fig)
        plt.close(fig)
    st.caption("The 38 grades of 0 are unexplained: these students may not have sat the exam. "
               "Some groups are very small. Differences are associations, not causes.")


def page_evaluation(info):
    st.header("Model evaluation")
    rows = {"Baseline: always the average": info["baseline"]}
    for mode, m in info["models"].items():
        rows[f"{mode.capitalize()}: {m['algorithm']}"] = m["test"]
    table = pd.DataFrame(rows).T[["MAE", "RMSE", "R2", "pass_fail_accuracy", "fail_recall"]]
    table.columns = ["MAE", "RMSE", "R²", "Pass/fail accuracy", "Failing students found"]
    table = table.round(2) + 0.0  # avoid "-0.00"
    st.dataframe(table.style.format("{:.2f}", na_rep="-"))
    st.write(f"Measured on {info['test_students']} students the models had never seen, after training on "
             f"{info['training_students']}. MAE and RMSE are errors in grade points (lower is better); "
             "R² of 1 is perfect and 0 is no better than the average.")
    st.write("**Why are absences not used?** In this dataset every student with a final grade of 0 has 0 recorded "
             "absences. A model using absences learned to predict low grades for perfect attendance, which would be "
             "misleading. Leaving it out lowers the measured accuracy but avoids this.")
    figure = ROOT / "reports" / "figures" / "model_comparison.png"
    if figure.exists():
        st.image(str(figure), caption="Cross-validated comparison of all models (these versions include absences).")


def page_about():
    st.header("About and limitations")
    st.markdown("""
This project studies which factors are associated with students' final mathematics grades and how well grades can
be predicted, using the UCI *Student Performance* dataset (Cortez and Silva, 2008).

**Limitations**
- 395 students from two Portuguese schools, one subject. Results may not apply elsewhere.
- Early predictions are only slightly better than guessing the average grade.
- The likely range covered about 85% of test students, below its 90% target.
- Some answers are self-reported, and important factors such as motivation and teaching are missing.
- Predictions are associations, not causes.

**Responsible use**
- Never use a prediction as the sole basis for an academic decision, or to label a student.
- Do not enter real students' personal data without their consent. The app does not save what you enter.
""")


st.title("Student Performance Prediction")
st.caption("A learning project using statistics and machine learning. Predictions are uncertain estimates.")
try:
    model_info = get_info()
except FileNotFoundError:
    st.error("No trained models found. Run: python src/train.py")
    st.stop()
tabs = st.tabs(["Predict", "Data dashboard", "Model evaluation", "About and limitations"])
with tabs[0]:
    page_predict(model_info)
with tabs[1]:
    page_data()
with tabs[2]:
    page_evaluation(model_info)
with tabs[3]:
    page_about()
