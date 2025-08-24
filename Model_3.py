#MLP Regression

import pandas as pd
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
import matplotlib.pyplot as plt
from itertools import product

# Load dataset and drop missing values
df = pd.read_csv("RobotData-1.csv")
df = df.dropna()

# Targets and features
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

# Define feature set
feature_sets = {
    "1. All features": X_scaled
}

# Hidden layer options
hidden_layer_options = [
    (50,),        # one hidden layer with 50 neurons
    (100, 50),    # two hidden layers
    (64, 64, 32)  # three hidden layers
]

results = []

for name, X_feat in feature_sets.items():
    for hidden_layers in hidden_layer_options:
        # Proper train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X_feat, y, test_size=0.2, random_state=42
        )

        # MLP Regressor
        mlp_model = MLPRegressor(
            hidden_layer_sizes=hidden_layers,
            activation='relu',
            solver='adam',
            max_iter=1000,          # increase max_iter for convergence
            early_stopping=True,    # stop early if no improvement
            validation_fraction=0.1, 
            random_state=42
        )

        mlp_model.fit(X_train, y_train)

        # Predictions
        y_pred_train = mlp_model.predict(X_train)
        y_pred_test = mlp_model.predict(X_test)

        # Calculate MSE
        mse_train_x = mean_squared_error(y_train["X_speed"], y_pred_train[:, 0])
        mse_train_y = mean_squared_error(y_train["Y_speed"], y_pred_train[:, 1])
        avg_mse_train = (mse_train_x + mse_train_y) / 2

        mse_test_x = mean_squared_error(y_test["X_speed"], y_pred_test[:, 0])
        mse_test_y = mean_squared_error(y_test["Y_speed"], y_pred_test[:, 1])
        avg_mse_test = (mse_test_x + mse_test_y) / 2

        results.append((name, hidden_layers, avg_mse_train, avg_mse_test))

        print(f"\n=== Feature Set: {name}, Layers={hidden_layers} ===")
        print(f"Train Avg MSE: {avg_mse_train:.8f}")
        print(f"Test Avg MSE: {avg_mse_test:.8f}")

# Summary Table
print("\nSummary of MLP Regression Results:")
print(f"{'Feature Set':<25} {'Layers':<20} {'Train Avg MSE':<20} {'Test Avg MSE'}")
print("-" * 85)
for r in results:
    print(f"{r[0]:<25} {str(r[1]):<20} {r[2]:<20.8f} {r[3]:.8f}")


# Define ranges for hidden layers
layer_options_1 = [(16,), (32,), (50,), (64,), (100,)]
layer_options_2 = [(16,16), (32,32), (50,50), (64,64), (100,100)]
layer_options_3 = [(16,16,16), (32,32,32), (50,50,50), (64,64,32), (100,50,25)]

hidden_layer_options = layer_options_1 + layer_options_2 + layer_options_3

results = []

for hidden_layers in hidden_layer_options:
    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    # MLP Regressor
    mlp_model = MLPRegressor(
        hidden_layer_sizes=hidden_layers,
        activation='relu',
        solver='adam',
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=42
    )

    mlp_model.fit(X_train, y_train)

    # Predictions
    y_pred_train = mlp_model.predict(X_train)
    y_pred_test = mlp_model.predict(X_test)

    # Calculate MSE
    mse_train_x = mean_squared_error(y_train["X_speed"], y_pred_train[:, 0])
    mse_train_y = mean_squared_error(y_train["Y_speed"], y_pred_train[:, 1])
    avg_mse_train = (mse_train_x + mse_train_y) / 2

    mse_test_x = mean_squared_error(y_test["X_speed"], y_pred_test[:, 0])
    mse_test_y = mean_squared_error(y_test["Y_speed"], y_pred_test[:, 1])
    avg_mse_test = (mse_test_x + mse_test_y) / 2

    results.append((str(hidden_layers), avg_mse_train, avg_mse_test))

# Plot
layer_labels = [r[0] for r in results]
train_mse = [r[1] for r in results]
test_mse = [r[2] for r in results]

plt.figure(figsize=(14,6))
plt.plot(layer_labels, train_mse, marker='o', label='Train MSE')
plt.plot(layer_labels, test_mse, marker='s', label='Test MSE')
plt.xticks(rotation=45, ha='right')
plt.xlabel('Hidden Layer Configuration')
plt.ylabel('Mean Squared Error')
plt.title('MLP Regression: Train vs Test MSE for Various Layer Configurations')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()
