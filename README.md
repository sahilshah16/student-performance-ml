# Student Performance ML Portfolio

An end-to-end machine learning portfolio project using the UCI Student Performance dataset.
Contains EDA notebooks, feature engineering, modeling, hyperparameter tuning, interpretability, and reports.

Structure:

- data/: raw/processed placeholder
- notebooks/: Jupyter notebooks for EDA, feature engineering, modeling, and interpretability
- src/: modular python code (data, features, models, train, evaluate, utils)
- reports/: markdown reports (feature selection, modeling, interpretability, summary)
- models/: directory where trained models can be saved

To reproduce locally:
1. Place `student-mat.csv` and `student-por.csv` in `data/raw/`.
2. Create venv and install: `pip install -r requirements.txt`
3. Run notebooks or `python -m src.train` to train the selected model.

