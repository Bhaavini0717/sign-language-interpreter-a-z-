import joblib
import pandas as pd
import numpy as np

# Load trained model
model = joblib.load("model/sign_model.pkl")

# Detect number of features the model expects
NUM_FEATURES = model.n_features_in_

def predict_sign(landmarks):
    """
    landmarks: list of floats (hand x,y,z coordinates flattened)
    Returns: predicted sign label (str)
    """
    if len(landmarks) != NUM_FEATURES:
        raise ValueError(
            f"Number of input features ({len(landmarks)}) does not match model ({NUM_FEATURES})"
        )

    # Convert to DataFrame with the same number of columns as model expects
    data = pd.DataFrame([landmarks], columns=range(NUM_FEATURES))

    # Predict
    prediction = model.predict(data)
    return prediction[0]
