import pandas as pd
import numpy as np
import joblib
import tensorflow as tf

from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.regularizers import l2

# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# Load dataset
df = pd.read_csv("ieee_residential_project_data.csv")

# Features (NO AREA)
FEATURES = ["Material_Category", "Location_Index", "Year", "Quarter", "Total_Built_up_Area"]

X = df[FEATURES]

# Target: cost per sqft (normalized index)
y = (df["Actual_Construction_Cost"] / df["Total_Built_up_Area"]).values.reshape(-1, 1)

print("Total samples:", len(X))

# Time-aware split
split = int(len(X) * 0.8)
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y[:split], y[split:]

# Scale inputs only
scaler_X = StandardScaler()
X_train_s = scaler_X.fit_transform(X_train)
X_test_s = scaler_X.transform(X_test)

joblib.dump(scaler_X, "scaler_X.pkl")

# DNN model
model = Sequential([
    Dense(64, activation="relu", kernel_regularizer=l2(0.0005),
          input_shape=(X_train_s.shape[1],)),
    Dropout(0.2),
    Dense(32, activation="relu", kernel_regularizer=l2(0.0005)),
    Dense(1)
])

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

model.fit(
    X_train_s,
    y_train,
    validation_split=0.1,
    epochs=400,
    batch_size=16,
    callbacks=[EarlyStopping(patience=30, restore_best_weights=True)],
    verbose=1
)

model.save("cost_per_sqft_model.keras")

# Evaluation
y_pred = model.predict(X_test_s)

mae = np.mean(np.abs(y_test - y_pred))
mape = np.mean(np.abs((y_test - y_pred) / y_test)) * 100

print(f"Cost per sqft MAE (index units): {mae:.4f}")
print(f"Cost per sqft MAPE (%): {mape:.2f}")
