from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestRegressor
from data import load_data
import numpy as np

X, y, _ = load_data(with_noise=True)

model = RandomForestRegressor(
    n_estimators=300,
    max_features="sqrt",
    random_state=42,
    n_jobs=-1
)

scores = cross_val_score(
    model, X, y,
    scoring="neg_mean_squared_error",
    cv=5
)

rmse = np.sqrt(-scores)
print("CV RMSE:", rmse)
print("Mean:", rmse.mean())
