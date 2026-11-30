# Statistical Analysis Report

Source: `notebooks/05_statistical_analysis.ipynb` and, for rank-based tests of every column, `notebooks/statistical_analysis.ipynb`. Data: 395 mathematics students; sensitivity check on the 357 with `G3` > 0.

## Descriptive statistics of G3

Mean 10.42 (95% CI 9.96 to 10.87), median 11, mode 10, standard deviation 4.58, variance 20.99, quartiles 8 and 14. Grade bands: 0 (9.6%), 1–9 (23.3%), 10–13 (41.8%), 14–20 (25.3%). The distribution is not normal (Shapiro-Wilk p < 0.001), mainly because of the 38 zeros.

## Hypotheses

Significance level 0.05, with Holm correction for six tests. Welch's versions are used because they do not assume equal variances.

| | H0 | Test |
|---|---|---|
| A | Study time and grade are not associated | Spearman |
| B | Mean grade is equal for women and men | Welch's t |
| C | Mean grade is equal with and without home internet | Welch's t |
| D | Mean grade is equal with and without past failures | Welch's t |
| E | Mean grade is equal for all study-time groups | Welch's ANOVA |
| F | Mean grade is equal for all mother's-job groups | Welch's ANOVA |

## Results

| | All students: effect | p (Holm) | G3 > 0: effect | p (Holm) |
|---|---|---|---|---|
| A | rho = 0.105 | 0.147 | rho = 0.110 | 0.080 |
| B | +0.95 for men [0.05, 1.85], d = 0.21 | 0.147 | +0.66 [−0.01, 1.33], d = 0.21 | 0.080 |
| C | +1.21 with internet [0.00, 2.41], d = 0.26 | 0.147 | +0.98 [0.11, 1.84], d = 0.30 | 0.080 |
| D | −3.99 with failures [−5.11, −2.86], d = −0.93 | < 0.001 | −2.37 [−3.12, −1.62], d = −0.76 | < 0.001 |
| E | omega² = 0.005 | 0.196 | omega² = 0.028 | 0.024 |
| F | omega² = 0.027 | 0.030 | omega² = 0.035 | 0.011 |

The confidence intervals are not adjusted for multiple tests.

## Conclusions

1. Past failures has a large, consistent association with lower grades.
2. Mother's job has a small association in both samples.
3. Evidence for study time is weak and depends on the analysis. Tested alone, p is about 0.04; after Holm correction it is not significant. The group comparison (E) is significant only without the zeros.
4. Differences by sex and home internet are small and not significant after correction.
5. Absences has almost no rank correlation with grades in the full data (0.02) but −0.24 without the zeros, because all 38 zero-grade students have 0 recorded absences.

## Limitations

The data are observational, so no result shows causation. The data were explored before these hypotheses were written down. Study time is self-reported. The students come from two schools and are not a random sample. A non-significant test does not prove that there is no difference.
