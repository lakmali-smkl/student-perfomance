# Student Performance Prediction and Statistical Analysis Using Machine Learning

How early, and how reliably, can a student's final mathematics grade be predicted? This project combines statistics, machine learning and explainable AI, and ends in a tested web app.

**Main finding.** Early prediction from background and behaviour alone is weak (cross-validated R² = 0.09). A seemingly better early model (R² = 0.23) owed most of its advantage to `absences`, through an unexplained pattern in the data: every student with a final grade of 0 has 0 recorded absences. With earlier grades, prediction is much stronger (R² = 0.80 without `absences`).

## 1. Introduction

Schools may wish to offer support before a student fails. A prediction is useful only if it is accurate, understandable and fair. This project measures all three, including where the approach does not work.

## 2. Problem Statement

Predict the final grade `G3` (0–20) from 30 student attributes, without using the earlier grades `G1` and `G2` (primary experiment), and measure how much those grades add (secondary experiment).

## 3. Project Objectives

- Understand and check the data.
- Test which factors are associated with grades.
- Compare four regression algorithms fairly, and add a pass/fail experiment.
- Explain the models and test fairness, uncertainty and external validity.
- Deploy and test a web app.

## 4. Dataset Description

[UCI Student Performance dataset](https://archive.ics.uci.edu/dataset/320/student+performance): 395 mathematics students from two Portuguese secondary schools, 33 columns, no missing values. Column definitions are in `dataset/student.txt`. `student-por.csv` (Portuguese language) is used for external validation.

P. Cortez and A. Silva. *Using Data Mining to Predict Secondary School Student Performance.* Proceedings of the 5th Future Business Technology Conference (FUBUTEC), 2008. Check the UCI page for licence terms.

To download it yourself: open the link, choose **Download**, extract the ZIP (and any ZIP inside it), and copy `student-mat.csv`, `student-por.csv` and `student.txt` into `dataset/`.

## 5. Technologies Used

Python, Jupyter, pandas, NumPy, Matplotlib, Seaborn, SciPy, scikit-learn, SHAP, Joblib, Streamlit, pytest, Git.

## 6. Methodology

1. Explore and check the data.
2. Split 80/20 (316 train, 79 test), shuffled and stratified by grade band.
3. Build, tune and select models with five-fold cross-validation on training data only.
4. Evaluate on the test set after selection.
5. Explain, stress-test, deploy and test.

| Notebook | Content |
|---|---|
| `01_setup_and_data` | Environment and loading |
| `02_data_understanding` | Columns, types, quality |
| `03_preprocessing` | Cleaning, split, pipeline |
| `04_eda` | Visual exploration |
| `05_statistical_analysis` | Hypothesis tests, effect sizes, intervals |
| `06_feature_selection` | Multicollinearity and selection |
| `07_models` | Four regression models |
| `08_evaluation` | Tuning, comparison, test results |
| `09_classification` | Pass/fail experiment |
| `10_explainability` | Permutation importance and SHAP |
| `11_research_improvements` | Fairness, uncertainty, external validation |
| `12_model_saving` | Saved pipelines |

`student_analysis` and `statistical_analysis` are earlier exploratory notebooks; the second contains rank-based tests of every column.

## 7. Data Preprocessing

Numbers: median imputation and standard scaling. Categories: most-frequent imputation and one-hot encoding. Everything sits in a scikit-learn `Pipeline` fitted on training data only. The 38 zero grades are kept, with a sensitivity check without them.

## 8. Exploratory Data Analysis

![Final grades](reports/figures/eda_g3_histogram.png)

Most grades lie between 8 and 15, with a separate spike of 38 zeros. All 38 have 0 absences:

![Absences and grades](reports/figures/eda_absences.png)

## 9. Statistical Analysis

Six hypotheses, Holm-corrected, tested with and without the zero grades (full details in `reports/statistical_report.md`):

| Factor | All students | Without zeros |
|---|---|---|
| Past failures | −3.99 points, p < 0.001 | −2.37 points, p < 0.001 |
| Mother's job | p = 0.030, small effect | p = 0.011, small effect |
| Study time (Spearman) | rho = 0.105, p = 0.147 | rho = 0.110, p = 0.080 |
| Sex, home internet | not significant | not significant |

## 10. Machine Learning Algorithms

Linear Regression, Decision Tree, Random Forest and Gradient Boosting, compared with a mean baseline. Logistic Regression, Decision Tree and Random Forest for pass/fail (pass: `G3` ≥ 10).

## 11. Model Evaluation

Repeated five-fold cross-validation on training data; best model per feature set:

| Features | Model | RMSE | R² |
|---|---|---|---|
| Baseline (mean) | – | 4.50 | −0.02 |
| Early, no absences | Gradient Boosting | 4.25 | 0.09 |
| Early | Random Forest | 3.89 | 0.23 |
| Late, no absences | Random Forest | 1.97 | 0.80 |
| Late | Random Forest | 1.62 | 0.86 |

Test set (79 students):

| Features | MAE | RMSE | R² |
|---|---|---|---|
| Early, no absences (deployed) | 3.38 | 4.49 | 0.15 |
| Early | 3.01 | 3.97 | 0.33 |
| Late, no absences (deployed) | 1.38 | 2.11 | 0.81 |
| Late | 1.03 | 1.64 | 0.89 |

![Model comparison](reports/figures/model_comparison.png)

## 12. Explainable AI

SHAP shows that the early model lowers predictions for students with **0 absences** by 1.91 points on average. For a real student with perfect attendance this would be wrong, so the app uses models without `absences`. In those, past failures matters most.

![SHAP absences](reports/figures/shap_absences.png)

## 13. Application Screenshots

![Input form](reports/screenshots/app_form.png)
![Prediction](reports/screenshots/app_prediction.png)
![Dashboard](reports/screenshots/app_dashboard.png)
![Evaluation](reports/screenshots/app_evaluation.png)

## 14. Results and Discussion

- Earlier grades carry most of the predictive information: adding `G1` alone raises R² from 0.09 to 0.58.
- A good score can come from a recording pattern. Without explanation methods and a sensitivity check, the misleading model would have been chosen.
- On 275 unmatched Portuguese-course students, the late model still works (R² = 0.77), while the early model barely beats the training mean (R² = 0.05).
- Errors are similar across sex, school, home area and internet access, but the intervals are wide: no clear evidence of unfairness is not proof of fairness.
- Early predictions need ±7 points for a nominal 90% interval (86% test coverage). They cannot support decisions about individuals.

## 15. Limitations

- Small sample, two schools, one main subject.
- The zero grades are unexplained, and it is unknown when absences were recorded.
- The data were explored before splitting, so the test set was not fully unseen.
- Feature sets and two modelling questions were compared on the same test set, so its scores should be read with the cross-validated ones.
- External validation uses the same two schools and imperfect matching.
- Associations, not causes.

## 16. Future Improvements

- Data from more schools and countries, with absence dates and reasons for zero grades.
- Remove sex, school and address from the deployed model (RMSE changes only from 4.252 to 4.264 in cross-validation).
- Better-calibrated intervals; a two-step model (first dropout, then grade).

## 17. Installation Instructions

Windows, Python 3.14 (the versions in `requirements.txt` were tested with it):

```
git clone <your repository URL>
cd student-performance-prediction-ml
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## 18. How to Run the Project

| Task | Command |
|---|---|
| Notebooks | `jupyter notebook` |
| Retrain the models | `python src/train.py` |
| App | `streamlit run app.py` |
| Tests | `python -m pytest -v` |

## Responsible use

Predictions are uncertain estimates. They must not be used to label students or as the sole basis for an academic decision.
