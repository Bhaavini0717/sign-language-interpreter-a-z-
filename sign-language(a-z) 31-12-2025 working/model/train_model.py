import os
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import numpy as np

# ---------- CONFIG ----------
DATA_FILE = "data/labels.csv"
MODEL_DIR = "model"
MODEL_FILE = os.path.join(MODEL_DIR, "sign_model.pkl")

# ---------- CREATE MODEL FOLDER IF NOT EXISTS ----------
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(os.path.dirname(DATA_FILE), exist_ok=True)

# ---------- LOAD DATA ----------
if os.path.exists(DATA_FILE):
    data = pd.read_csv(DATA_FILE)
    print(f"Loaded dataset with {len(data)} samples")
else:
    # Create dummy dataset if no data exists
    print(f"{DATA_FILE} not found. Creating dummy dataset with 63 features...")
    X_dummy = np.random.rand(30, 63)  # 63 numeric features
    y_dummy = ["A"] * 30
    data = pd.DataFrame(X_dummy)
    data["label"] = y_dummy
    data.to_csv(DATA_FILE, index=False)
    print(f"Dummy dataset created at {DATA_FILE}")

# ---------- SEPARATE FEATURES AND LABELS ----------
if "label" not in data.columns:
    raise ValueError("labels.csv must contain a 'label' column")

feature_cols = [c for c in data.columns if c != "label"]
X = data[feature_cols].astype(float)  # convert features to numeric
y = data["label"]                      # labels remain as strings

# ---------- RENAME FEATURE COLUMNS DYNAMICALLY ----------
COLUMN_NAMES = [f"x{i}" for i in range(X.shape[1])]
X.columns = COLUMN_NAMES

# ---------- CHECK DATA ----------
if X.shape[0] < 5:
    print("Warning: Very few samples. Model may not train well.")

print(f"Training model on {X.shape[0]} samples with {X.shape[1]} features...")

# ---------- TRAIN MODEL ----------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)
print("Training complete!")

# ---------- SAVE MODEL ----------
joblib.dump(model, MODEL_FILE)
print(f"Model saved to {MODEL_FILE}")
