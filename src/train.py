import joblib
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from src.data import load_all
from src.features import build_preprocessor, add_engineered_features
from src.models import MODEL_DICT
import os

def train_and_evaluate(model_key='xgb', save_path='models/final_pipeline.joblib'):
    df = load_all()
    df = add_engineered_features(df)
    X = df.drop(columns=['G3'])
    y = df['G3']

    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()

    pre = build_preprocessor(num_cols, cat_cols)
    model = MODEL_DICT[model_key]
    pipe = Pipeline([
        ('pre', pre),
        ('model', model)
    ])
    scores = cross_val_score(pipe, X, y, cv=5, scoring='neg_root_mean_squared_error')
    print(f"CV RMSE for {model_key}:", -scores.mean())
    pipe.fit(X, y)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    joblib.dump(pipe, save_path)

if __name__ == '__main__':
    train_and_evaluate('xgb')
