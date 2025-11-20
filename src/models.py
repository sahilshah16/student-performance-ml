from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.linear_model import Ridge

MODEL_DICT = {
    'ridge': Ridge(),
    'rf': RandomForestRegressor(random_state=42),
    'gb': GradientBoostingRegressor(random_state=42),
    'xgb': XGBRegressor(random_state=42, verbosity=0),
}
