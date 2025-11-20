import joblib
from sklearn.metrics import mean_squared_error, r2_score
from src.data import load_all
from src.features import add_engineered_features

def evaluate_model(model_path='models/final_pipeline.joblib'):
    pipe = joblib.load(model_path)
    df = load_all()
    df = add_engineered_features(df)
    X = df.drop(columns=['G3'])
    y = df['G3']
    preds = pipe.predict(X)
    rmse = mean_squared_error(y, preds, squared=False)
    r2 = r2_score(y, preds)
    print('RMSE:', rmse)
    print('R2:', r2)

if __name__ == '__main__':
    evaluate_model()
