# FinalModel.py

import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import pickle

# ------------------------
# Load and preprocess data
# ------------------------
df = pd.read_csv("RobotData-1.csv")
df = df.dropna()

# Define targets and features
targets = ["X_speed", "Y_speed"]
features = df.columns.drop(targets).tolist()

X = df[features]
y = df[targets]

# One-hot encode categorical columns (like 'Type')
if "Type" in X.columns:
    X = pd.get_dummies(X, columns=["Type"], drop_first=True)

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ------------------------
# Train-test split
# ------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# ------------------------
# Train kNN Regression
# ------------------------
best_k = 10  # changed from 20 to 10
knn_model = KNeighborsRegressor(n_neighbors=best_k)
knn_model.fit(X_train, y_train)

# ------------------------
# Evaluate model
# ------------------------
y_pred_train = knn_model.predict(X_train)
y_pred_test = knn_model.predict(X_test)

# Compute MSE for each target
mse_train_x = mean_squared_error(y_train["X_speed"], y_pred_train[:, 0])
mse_train_y = mean_squared_error(y_train["Y_speed"], y_pred_train[:, 1])
avg_mse_train = (mse_train_x + mse_train_y) / 2

mse_test_x = mean_squared_error(y_test["X_speed"], y_pred_test[:, 0])
mse_test_y = mean_squared_error(y_test["Y_speed"], y_pred_test[:, 1])
avg_mse_test = (mse_test_x + mse_test_y) / 2

print("=== Model Evaluation ===")
print(f"Model: k-Nearest Neighbors Regression")
print(f"Number of neighbors (k): {best_k}")
print(f"Distance metric: {knn_model.metric}")
print(f"Features used: {len(features)}")
print(f"Training samples: {X_train.shape[0]}")
print(f"Test samples: {X_test.shape[0]}\n")

print("Training Performance:")
print(f"  MSE (X_speed): {mse_train_x:.8f}")
print(f"  MSE (Y_speed): {mse_train_y:.8f}")
print(f"  Average MSE: {avg_mse_train:.8f}\n")

print("Test Performance:")
print(f"  MSE (X_speed): {mse_test_x:.8f}")
print(f"  MSE (Y_speed): {mse_test_y:.8f}")
print(f"  Average MSE: {avg_mse_test:.8f}")

# ------------------------
# Save model and scaler
# ------------------------
with open("Final.model", "wb") as f:
    pickle.dump(knn_model, f)

with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("Final model and scaler saved successfully!")
