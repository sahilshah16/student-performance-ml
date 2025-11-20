# Feature Engineering & Selection Report

## 1. Objective
The goal of feature engineering and selection is to extract the most predictive, interpretable, and reliable features from the UCI Student Performance dataset to predict the final grade `G3`.

## 2. Initial Data Audit
- No missing values in numerical features.
- Categorical features such as `schoolsup`, `famsup`, `higher`, and `internet` are binary but stored as strings.
- Strong correlations: G1, G2, studytime, failures, absences (weak).

## 3. Feature Engineering Performed
- One-Hot Encoding for nominal variables.
- Binary conversion for yes/no features.
- Derived features: `avg_prior_grade`, `improvement`, `failures_flag`, `absences_log1p`.
- Log transform for absences.
- Standard scaling for numeric features.

## 4. Feature Selection Methodology
1. Correlation analysis
2. Model-based selection (Random Forest / XGBoost)
3. Recursive Feature Elimination (Ridge)

## 5. Final Selected Features
High importance: G2, G1, avg_prior_grade, failures, studytime, absences_log1p, school (encoded), internet, higher, romantic.

## 6. Summary
The engineered feature set balances predictive power with interpretability. Derived academic features greatly strengthened signal.
