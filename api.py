
import json
import logging
from pathlib import Path
from typing import Dict, Any

import joblib
import numpy as np


logger = logging.getLogger(__name__)

BASE_DIR = Path(__file__).resolve().parent

# Global variables for the loaded model and metadata
model = None
metadata = None


def load_model_and_metadata() -> bool:
    """Load the trained model and metadata from disk."""

    global model, metadata

    # Avoid loading the model more than once
    if model is not None and metadata is not None:
        return True

    try:
        loaded_model = joblib.load(BASE_DIR / "model.pkl")

        with open(
            BASE_DIR / "model_metadata.json",
            "r",
            encoding="utf-8"
        ) as file:
            loaded_metadata = json.load(file)

        required_fields = {
            "model_type",
            "version",
            "features",
            "training_date",
            "rmse",
            "description"
        }

        if not required_fields.issubset(loaded_metadata):
            raise ValueError("Model metadata is incomplete")

        features = loaded_metadata["features"]

        if len(features) != 13 or len(set(features)) != 13:
            raise ValueError("Expected 13 unique model features")

        if loaded_model.n_features_in_ != len(features):
            raise ValueError(
                "Model and metadata feature counts do not match"
            )

        model = loaded_model
        metadata = loaded_metadata

        logger.info("Model and metadata loaded successfully")

        return True

    except Exception:
        model = None
        metadata = None

        logger.exception("Error loading model or metadata")

        return False


def make_prediction(house_features: Dict[str, Any]) -> float:
    """Make a price prediction for a single property."""

    if model is None or metadata is None:
        raise ValueError("Model not loaded")

    # Preserve the original training feature order
    feature_values = [
        house_features[feature]
        for feature in metadata["features"]
    ]

    # Convert features into a single-row NumPy array
    X = np.array(
        feature_values,
        dtype=np.float64
    ).reshape(1, -1)

    if X.shape != (1, 13):
        raise RuntimeError("Invalid prediction input shape")

    # Execute model inference
    prediction = float(model.predict(X)[0])

    if not np.isfinite(prediction):
        raise RuntimeError("Model returned an invalid prediction")

    # Round the predicted price to two decimal places
    return round(prediction, 2)


def get_model_info() -> Dict[str, Any]:
    """Return information about the loaded model."""

    if metadata is None:
        raise ValueError("Model metadata not loaded")

    return metadata


def check_health() -> Dict[str, Any]:
    """Check whether the prediction service is available."""

    model_loaded = model is not None
    metadata_loaded = metadata is not None

    is_healthy = model_loaded and metadata_loaded

    return {
        "status": "healthy" if is_healthy else "unhealthy",
        "model_loaded": model_loaded,
        "message": (
            "Model and metadata loaded successfully"
            if is_healthy
            else "Model or metadata is not loaded"
        )
    }
