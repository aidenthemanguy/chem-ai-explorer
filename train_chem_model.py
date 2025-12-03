import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# 1. Load data
df = pd.read_csv("esol_descriptors.csv")

# The target we want to predict: logS (solubility)
y = df["logS"].values.astype("float32")

# Input features: everything except logS
feature_cols = [c for c in df.columns if c != "logS"]
X = df[feature_cols].values.astype("float32")

print("Feature columns:", feature_cols)
print("X shape:", X.shape, "y shape:", y.shape)

# 2. Train/validation split (80% / 20%)
n_samples = X.shape[0]
indices = np.random.permutation(n_samples)
train_size = int(0.8 * n_samples)

train_idx = indices[:train_size]
val_idx = indices[train_size:]

X_train, X_val = X[train_idx], X[val_idx]
y_train, y_val = y[train_idx], y[val_idx]

# 3. Normalization layer (built into the model, no sklearn needed)
normalizer = layers.Normalization(axis=-1)
normalizer.adapt(X_train)

# 4. Build the neural network
model = keras.Sequential([
    normalizer,
    layers.Dense(64, activation="relu"),
    layers.Dense(64, activation="relu"),
    layers.Dense(1)  # predict a single value: logS
])

model.compile(
    optimizer="adam",
    loss="mse",
    metrics=["mae"]
)

model.summary()

# 5. Train the model
history = model.fit(
    X_train, y_train,
    validation_data=(X_val, y_val),
    epochs=150,
    batch_size=32,
    verbose=1
)

# 6. Evaluate
val_loss, val_mae = model.evaluate(X_val, y_val, verbose=0)
print(f"Validation MAE (|pred - true|): {val_mae:.3f}")

# 7. Save the trained model
model.save("chem_model.keras")
print("Saved model to chem_model.keras")
