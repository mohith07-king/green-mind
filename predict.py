# =====================================================
# GREENMIND PREDICTION MODULE
# =====================================================

import joblib
import pandas as pd
import numpy as np
import logging
from pathlib import Path

# =====================================================
# LOGGING
# =====================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

# =====================================================
# PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = r"G:\GreenMind\models\xgboost_model.pkl"
FEATURES_PATH = r"G:\GreenMind\models\feature_names.pkl"

# =====================================================
# LOAD MODEL
# =====================================================

try:
    model = joblib.load(MODEL_PATH)
    features = joblib.load(FEATURES_PATH)

    logging.info("Prediction model loaded successfully.")

except Exception as e:
    logging.error(f"Failed to load model assets: {e}")
    raise

# =====================================================
# PREDICTION FUNCTION
# =====================================================

def predict_energy(input_data):

    """
    Predict building energy consumption.

    Parameters
    ----------
    input_data : dict or pandas.DataFrame
        Input features for one or more buildings.

    Returns
    -------
    numpy.ndarray
        Predicted energy consumption (kWh).
    """

    # -------------------------------------------------
    # INPUT HANDLING
    # -------------------------------------------------

    if isinstance(input_data, dict):

        input_df = pd.DataFrame([input_data])

    elif isinstance(input_data, pd.DataFrame):

        input_df = input_data.copy()

    else:
        raise TypeError(
            "Input must be a dictionary or pandas DataFrame."
        )

    # -------------------------------------------------
    # FEATURE VALIDATION
    # -------------------------------------------------

    missing = [
        feature
        for feature in features
        if feature not in input_df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing features: {missing}"
        )

    # -------------------------------------------------
    # REORDER FEATURES
    # -------------------------------------------------

    X = input_df[features].copy()

    # -------------------------------------------------
    # NUMERIC CONVERSION
    # -------------------------------------------------

    X = X.apply(
        pd.to_numeric,
        errors="coerce"
    )

    # -------------------------------------------------
    # CHECK FOR NaN VALUES
    # -------------------------------------------------

    if X.isnull().any().any():

        missing_cols = (
            X.columns[
                X.isnull().any()
            ].tolist()
        )

        raise ValueError(
            f"Invalid or missing values in columns: "
            f"{missing_cols}"
        )

    # -------------------------------------------------
    # PREDICTION
    # -------------------------------------------------

    try:

        predictions = model.predict(X)

        return np.round(
            predictions,
            2
        )

    except Exception as e:

        logging.error(
            f"Prediction failed: {e}"
        )

        raise