from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error
from data import split_data
import numpy as np

(X_train, X_test, y_train, y_test), features = split_data()

tree = DecisionTreeRegressor(
    max_depth=6,
    min_samples_leaf=5,
    random_state=42
)

tree.fit(X_train, y_train)
pred = tree.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, pred))
print("Decision Tree RMSE:", rmse)

for name, imp in sorted(zip(features, tree.feature_importances_), key=lambda x: -x[1])[:8]:
    print(name, round(imp, 4))




"""

"""