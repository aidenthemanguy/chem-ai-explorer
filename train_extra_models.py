import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

# Must match chem_describer FEATURE_COLS
FEATURE_COLS = [
    "MolWt",
    "NumHDonors",
    "NumHAcceptors",
    "TPSA",
    "LogP",
    "NumRotatableBonds",
]

# 1. Load data
df = pd.read_csv("esol_descriptors.csv")

# X = features, y_logS = regression target, y_logP = RDKit logP (for polarity)
X = df[FEATURE_COLS].values.astype("float32")
y_logS = df["logS"].values.astype("float32")
y_logP = df["LogP"].values.astype("float32")

n_samples = X.shape[0]
indices = np.random.permutation(n_samples)
train_size = int(0.8 * n_samples)

train_idx = indices[:train_size]
val_idx = indices[train_size:]

X_train, X_val = X[train_idx], X[val_idx]
y_logS_train, y_logS_val = y_logS[train_idx], y_logS[val_idx]
y_logP_train, y_logP_val = y_logP[train_idx], y_logP[val_idx]

# 2. Create classification labels from the continuous values

# Solubility classes from logS
# > -1  -> high
# (-3, -1] -> moderate
# <= -3 -> low
def sol_class_from_logS(logS):
    if logS > -1:
        return 2  # high
    elif logS > -3:
        return 1  # moderate
    else:
        return 0  # low

y_sol_class = np.array([sol_class_from_logS(v) for v in y_logS], dtype="int32")
y_sol_class_train = y_sol_class[train_idx]
y_sol_class_val = y_sol_class[val_idx]

# Polarity classes from logP
# < 0       -> very polar
# 0–1.5     -> moderately polar
# 1.5–3.5   -> lipophilic
# > 3.5     -> strongly lipophilic
def pol_class_from_logP(logP):
    if logP < 0:
        return 0  # very polar
    elif logP < 1.5:
        return 1  # moderately polar
    elif logP < 3.5:
        return 2  # lipophilic
    else:
        return 3  # strongly lipophilic

y_pol_class = np.array([pol_class_from_logP(v) for v in y_logP], dtype="int32")
y_pol_class_train = y_pol_class[train_idx]
y_pol_class_val = y_pol_class[val_idx]

# 3. Build a helper to make a classifier model
def make_classifier_model(num_classes: int):
    normalizer = layers.Normalization(axis=-1)
    normalizer.adapt(X_train)

    model = keras.Sequential([
        normalizer,
        layers.Dense(64, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax"),
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model

# 4. Train solubility class model
print("Training solubility class model...")
sol_model = make_classifier_model(num_classes=3)
sol_history = sol_model.fit(
    X_train, y_sol_class_train,
    validation_data=(X_val, y_sol_class_val),
    epochs=80,
    batch_size=32,
    verbose=1,
)

sol_val_loss, sol_val_acc = sol_model.evaluate(X_val, y_sol_class_val, verbose=0)
print(f"Solubility classifier val accuracy: {sol_val_acc:.3f}")
sol_model.save("solubility_class_model.keras")
print("Saved solubility_class_model.keras")

# 5. Train polarity class model
print("\nTraining polarity class model...")
pol_model = make_classifier_model(num_classes=4)
pol_history = pol_model.fit(
    X_train, y_pol_class_train,
    validation_data=(X_val, y_pol_class_val),
    epochs=80,
    batch_size=32,
    verbose=1,
)

pol_val_loss, pol_val_acc = pol_model.evaluate(X_val, y_pol_class_val, verbose=0)
print(f"Polarity classifier val accuracy: {pol_val_acc:.3f}")
pol_model.save("polarity_class_model.keras")
print("Saved polarity_class_model.keras")
