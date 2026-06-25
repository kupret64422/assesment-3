# Data Dictionary

This file documents the dataset columns used by the Academic Predictor project.

## Feature columns

- **Maths_Advanced** (int 0-100): Used in Level 1 and Level 2 models. Primary predictor for Software Engineering final marks.
- **Physics** (int 0-100): Used only in Level 2 models as an additional predictor.

## Target column

- **Software_Engineering_Final** (int 0-100): The mark to predict (target variable).

## Protected / excluded columns

- **Student_Name**: Kept only for record identity; not used for training to preserve privacy.
- **Modern_History**: Kept for audit and fairness checks; not used as a predictor.

## Notes

- All numeric marks must be within the range 0-100. Rows with missing or out-of-range values are removed during cleaning.
- The `master_markbook.csv` is the canonical raw source. Keep the raw CSV read-only and work on a copy when cleaning.
