#kNN Regression

import pandas as pd
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# Load dataset and drop missing rows
df = pd.read_csv("RobotData-1.csv")
df = df.dropna()

# Targets and features
targets = ["X_speed", "Y_speed"]
features = df.columns.drop(targets).tolist()

X = df[features]
y = df[targets]

# One-hot encode 'Type' (string column)
if "Type" in X.columns:
    X = pd.get_dummies(X, columns=["Type"], drop_first=True)

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Feature set
feature_sets = {
    "1. All features": X_scaled
}

results = []

# Test different k values
k_values = list(range(1, 21))  # example: try k=1 to k=20

for name, X_feat in feature_sets.items():
    train_mse_list = []
    test_mse_list = []
    for k in k_values:
        X_train, X_test, y_train, y_test = train_test_split(
            X_feat, y, test_size=0.2, random_state=42
        )

        # kNN Regressor
        knn_model = KNeighborsRegressor(n_neighbors=k)
        knn_model.fit(X_train, y_train)

        # Predictions
        y_pred_train = knn_model.predict(X_train)
        y_pred_test = knn_model.predict(X_test)

        # Calculate MSE
        avg_mse_train = (mean_squared_error(y_train["X_speed"], y_pred_train[:, 0]) +
                         mean_squared_error(y_train["Y_speed"], y_pred_train[:, 1])) / 2
        avg_mse_test = (mean_squared_error(y_test["X_speed"], y_pred_test[:, 0]) +
                        mean_squared_error(y_test["Y_speed"], y_pred_test[:, 1])) / 2

        train_mse_list.append(avg_mse_train)
        test_mse_list.append(avg_mse_test)

        results.append((name, k, avg_mse_train, avg_mse_test))

    # Plotting
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, train_mse_list, marker='o', label="Train Avg MSE")
    plt.plot(k_values, test_mse_list, marker='o', label="Test Avg MSE")
    plt.xlabel("Number of Neighbors (k)")
    plt.ylabel("Average MSE")
    plt.title(f"kNN Regression: Train vs Test MSE ({name})")
    plt.xticks(k_values)
    plt.legend()
    plt.grid(True)
    plt.show()

# Summary
print("\nSummary of kNN Results:")
print(f"{'Feature Set':<25} {'k':<5} {'Train Avg MSE':<20} {'Test Avg MSE'}")
print("-" * 70)
for r in results:
    print(f"{r[0]:<25} {r[1]:<5} {r[2]:<20.8f} {r[3]:.8f}")
