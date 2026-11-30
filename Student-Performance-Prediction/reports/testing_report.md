# Testing Report

Command: `python -m pytest -v` (code in `tests/test_project.py`). Environment: Windows 11, Python 3.14, versions in `requirements.txt`.

**Result: 45 passed, 0 failed.** The run also shows warnings from Seaborn about a Matplotlib option that will be removed in a future version; they do not affect results.

| Area | What is tested | Tests | Result |
|---|---|---|---|
| Data | Shape, missing values, allowed values; invalid values are detected | 2 | Passed |
| Split and features | Reproducible, no overlap; target and earlier grades never leak into early sets | 3 | Passed |
| Preprocessing | Learns from training data only; fills missing values; rejects unknown categories | 3 | Passed |
| Pipelines | Fitting one pipeline does not change another | 1 | Passed |
| Model loading | Expected features; unknown mode rejected; stored test scores reproduced | 5 | Passed |
| Predictions | Between 0 and 20, inside the interval, correct pass flag; repeatable; late beats early beats baseline | 5 | Passed |
| Input validation | Valid student accepted; 17 invalid values and 3 missing columns rejected | 21 | Passed |
| Application | Starts; early and late prediction; required grades; warning shown | 5 | Passed |

## Problems found and fixed during development

| Problem | Fix |
|---|---|
| Pipelines shared one model object, so fitting one changed another | `make_pipeline` now clones the model; a regression test was added |
| Python's `None` is not filled by the imputer | The app rejects missing values before prediction |
| The pipeline accepts out-of-range numbers | `validate_input` checks ranges |

## Not tested

Large numbers of simultaneous users, other operating systems and browsers, and real students.
