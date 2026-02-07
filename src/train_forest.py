from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error
from data import split_data
import numpy as np

(X_train, X_test, y_train, y_test), features = split_data()

forest = RandomForestRegressor(
    n_estimators=300,
    max_depth=None,
    min_samples_leaf=2,
    max_features="sqrt",
    bootstrap=True,
    random_state=42,
    n_jobs=-1
)

forest.fit(X_train, y_train) 
pred = forest.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, pred))
print("Random Forest RMSE:", rmse) 
