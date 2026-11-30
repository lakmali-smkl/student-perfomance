# Predicting Student Performance: How Early and How Reliably?

## Abstract

This project studies the prediction of final mathematics grades (0–20) for 395 students from two Portuguese secondary schools, using the UCI Student Performance dataset. Four regression algorithms were compared with and without earlier grades. Using 30 background and behavioural features, a tuned Random Forest reached a cross-validated R² of 0.23. Explanation methods and a sensitivity analysis showed that most of this came from `absences`: all 38 students with a final grade of 0 have 0 recorded absences. Without that feature, R² fell to 0.09. With both period grades and without absences, R² was 0.80. Early prediction from these data is therefore too weak for decisions about individuals.

## 1. Research questions

1. Which factors are associated with final grades?
2. How accurately can grades be predicted without earlier grades, and how much do those grades add?
3. Do the models rely on meaningful information?
4. Are results similar across student groups, and do they carry over to another dataset?

## 2. Data

There are 33 columns and no missing values or duplicates. All values lie in their documented ranges, apart from one coding mismatch: 3 or more failures should be coded 4, but the data contain 3. The zeros are unexplained; 13 students drop to zero at the second period and 25 more at the final grade.

## 3. Methods

**Statistics.** Six hypotheses were tested with Spearman correlation, Welch's t-test and Welch's ANOVA, Holm-corrected at 0.05, with effect sizes and confidence intervals.

**Modelling.** Data were split 80/20, stratified by grade band. Preprocessing was placed in pipelines and fitted on training data only. Linear Regression, Decision Tree, Random Forest and Gradient Boosting were compared with a mean baseline; the last three were tuned by grid search with five-fold cross-validation. The model with the lowest repeated cross-validated RMSE was chosen before test evaluation.

**Reliability.** Permutation importance, SHAP, models without absences, models without zero grades, group errors with bootstrap intervals, prediction intervals from cross-validated errors, and external validation on 275 Portuguese-course students not matched to mathematics students.

## 4. Results

### 4.1 Associations

Past failures had a large association with lower grades (−3.99 points, d = −0.93; −2.37, d = −0.76 without zeros). Mother's job had a small association. Study time was weak (rho = 0.105) and not significant after correction. Sex and internet differences were small and not significant.

### 4.2 Prediction

| Features | Best model | CV RMSE | CV R² | Test RMSE | Test R² |
|---|---|---|---|---|---|
| Baseline (mean) | – | 4.50 | −0.02 | 4.86 | 0.00 |
| Early, no absences | Gradient Boosting | 4.25 | 0.09 | 4.49 | 0.15 |
| Early | Random Forest | 3.89 | 0.23 | 3.97 | 0.33 |
| First-period grade known, no absences | Random Forest | 2.88 | 0.58 | 2.35 | 0.77 |
| Late, no absences | Random Forest | 1.97 | 0.80 | 2.11 | 0.81 |
| Late | Random Forest | 1.62 | 0.86 | 1.64 | 0.89 |

Random Forest and Gradient Boosting were practically tied in most comparisons. An unrestricted Decision Tree overfitted severely (training RMSE 0.00; validation 5.79, worse than the baseline).

### 4.3 The absences pattern

In the early model, `absences` had the largest mean absolute SHAP value (1.12 points). A record of 0 absences lowered predictions by 1.91 points on average; 1 or more raised them by 0.78. Without zero-grade students, removing absences made almost no difference (R² about 0.13 either way). The feature therefore acts mainly as a marker of the unexplained zeros. It would penalise real students with perfect attendance, and the deployed models exclude it.

### 4.4 Pass or fail

Early Logistic Regression found 65% of failing test students, with 46% precision; its accuracy (63%) was below the 67% obtained by always predicting a pass, and its balanced accuracy was 0.64 (95% interval 0.53 to 0.75). Late Random Forest reached 92% accuracy and 92% recall.

### 4.5 Fairness, uncertainty and external validity

Mean absolute errors were similar across sex, school, home area and internet access, and all intervals for the mean residual included 0, although wide. The nominal 90% interval was ±7.06 points for early and ±2.48 for late prediction; test coverage was 86% and 85%. Externally, the late model without absences reached R² = 0.77. The early model without absences barely beat the mathematics training mean (R² = 0.05), and the version with absences did worse than it (−0.16).

## 5. Discussion

The most accurate early model was also the most misleading. Standard practice (split, cross-validation, test) did not reveal this, because the same pattern was present in both sets; exploration, SHAP and a sensitivity analysis did. The external dataset supported the same conclusion.

## 6. Ethics

A low prediction can harm a student by lowering expectations. Predictions should only be used to offer support, together with a teacher's judgement. Family, health and alcohol data are sensitive and need consent. Sex, school and address could be removed at almost no cost in accuracy.

## 7. Limitations

Small sample from two schools; unexplained zeros; unknown timing of absences; self-reported answers; exploration before splitting; several feature sets compared on one test set; partial external validation. All findings are associations.

## 8. Conclusion

In these data, background and behaviour give little early information about final grades, while the first recorded grade helps greatly. Checking *why* a model performs well changed which model was deployed.

## Reference

P. Cortez and A. Silva. Using Data Mining to Predict Secondary School Student Performance. *Proceedings of the 5th Future Business Technology Conference (FUBUTEC)*, 2008.
