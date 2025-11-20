from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import numpy as np
import pandas as pd

class GradeTargetTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, pass_threshold=10):
        self.pass_threshold = pass_threshold
    def fit(self, X, y=None):
        return self
    def transform(self, X):
        X = X.copy()
        if 'G3' in X.columns:
            X['target_pass'] = (X['G3'] >= self.pass_threshold).astype(int)
        return X

def build_preprocessor(num_cols, cat_cols):
    num_pipeline = Pipeline([
        ('scaler', StandardScaler())
    ])
    cat_pipeline = Pipeline([
        ('ohe', OneHotEncoder(handle_unknown='ignore', sparse=False))
    ])
    preprocessor = ColumnTransformer([
        ('num', num_pipeline, num_cols),
        ('cat', cat_pipeline, cat_cols),
    ])
    return preprocessor

def add_engineered_features(df):
    df = df.copy()
    if all(c in df.columns for c in ['G1','G2']):
        df['avg_prior_grade'] = (df['G1'] + df['G2']) / 2
        df['improvement'] = df['G2'] - df['G1']
    df['failures_flag'] = (df['failures'] > 0).astype(int) if 'failures' in df.columns else 0
    # log transform absences to reduce skew
    if 'absences' in df.columns:
        df['absences_log1p'] = np.log1p(df['absences'])
    return df
