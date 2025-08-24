#Linear Regression

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt

# Load dataset and drop rows with missing values
df = pd.read_csv("RobotData-1.csv")
df = df.dropna()

# Targets (both X_speed and Y_speed)
targets = ["X_speed", "Y_speed"]
features = df.columns.drop(targets).tolist()

X = df[features]
y = df[targets]  # multi-output regression

# One-hot encode 'Type' if present (BEFORE scaling)
if "Type" in X.columns:
    X = pd.get_dummies(X, columns=["Type"], drop_first=True)

# Standardize features (AFTER encoding)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split (proper)
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.2, random_state=42
)

# Linear Regression
lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

# Predictions
y_pred_train = lr_model.predict(X_train)
y_pred_test = lr_model.predict(X_test)

# Calculate MSE for both outputs
mse_train_x = mean_squared_error(y_train["X_speed"], y_pred_train[:, 0])
mse_train_y = mean_squared_error(y_train["Y_speed"], y_pred_train[:, 1])
avg_mse_train = (mse_train_x + mse_train_y) / 2

mse_test_x = mean_squared_error(y_test["X_speed"], y_pred_test[:, 0])
mse_test_y = mean_squared_error(y_test["Y_speed"], y_pred_test[:, 1])
avg_mse_test = (mse_test_x + mse_test_y) / 2

# Print results with higher precision
print("\n=== Linear Regression Results ===")
print(f"Training MSE (X_speed): {mse_train_x:.8f}")
print(f"Training MSE (Y_speed): {mse_train_y:.8f}")
print(f"Average Training MSE: {avg_mse_train:.8f}")
print(f"Test MSE (X_speed): {mse_test_x:.8f}")
print(f"Test MSE (Y_speed): {mse_test_y:.8f}")
print(f"Average Test MSE: {avg_mse_test:.8f}")

# ------------------- Proof: Predictions vs True Values -------------------

# 1. Display a sample of true vs predicted values
sample_indices = np.arange(10)
y_true_sample = y_test.iloc[sample_indices].reset_index(drop=True)
y_pred_sample = pd.DataFrame(y_pred_test[sample_indices], columns=["X_speed", "Y_speed"])
comparison = pd.concat([y_true_sample, y_pred_sample], axis=1)
comparison.columns = ["True_X_speed", "True_Y_speed", "Pred_X_speed", "Pred_Y_speed"]
print("\nSample True vs Predicted Values:")
print(comparison)

# 2. Check maximum absolute errors
errors = y_test.values - y_pred_test
max_error = np.max(np.abs(errors), axis=0)
print(f"\nMaximum absolute error for X_speed: {max_error[0]:.8f}")
print(f"Maximum absolute error for Y_speed: {max_error[1]:.8f}")

# 3. Visual proof with scatter plots
plt.figure(figsize=(12,5))

plt.subplot(1, 2, 1)
plt.scatter(y_test["X_speed"], y_pred_test[:,0], alpha=0.5)
plt.xlabel("True X_speed")
plt.ylabel("Predicted X_speed")
plt.title("Linear Regression: True vs Predicted X_speed")
plt.plot([-0.01, 0.01], [-0.01, 0.01], 'r--')  # reference diagonal

plt.subplot(1, 2, 2)
plt.scatter(y_test["Y_speed"], y_pred_test[:,1], alpha=0.5)
plt.xlabel("True Y_speed")
plt.ylabel("Predicted Y_speed")
plt.title("Linear Regression: True vs Predicted Y_speed")
plt.plot([-0.01, 0.01], [-0.01, 0.01], 'r--')  # reference diagonal

plt.tight_layout()
plt.show()
