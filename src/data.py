from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
import numpy as np
import pandas as pd

def load_data(with_noise=True, noise_features=5, seed=42):
    data = fetch_california_housing(as_frame=True)
    df = data.frame

    y = df["MedHouseVal"].values
    X = df.drop(columns=["MedHouseVal"])
     
    if with_noise:
        rng = np.random.default_rng(seed)
        for i in range(noise_features):
            X[f"noise+{i}"] = rng.normal(size=len(X))

    return X.values, y, list(X.columns)

def split_data():
    X, y, features = load_data(with_noise=True)
    return train_test_split(X, y, test_size=0.2, random_state=42), features
