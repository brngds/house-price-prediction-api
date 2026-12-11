
import logging

from fastapi import FastAPI, HTTPException, Response

from schemas import (
    HousePredictionRequest,
    PredictionResponse,
    ModelInfoResponse,
    HealthCheckResponse
)

from api import (
    load_model_and_metadata,
    make_prediction,
    get_model_info,
    check_health
)


logger = logging.getLogger(__name__)

API_VERSION = "1.0.0"


# Create FastAPI application
app = FastAPI(
    title="House Price Prediction API",
    description=(
        "Machine learning service for predicting US "
        "apartment prices based on 13 features."
    ),
    version=API_VERSION
)


# Load the model once during application startup
@app.on_event("startup")
async def startup_event():
    """Load model and metadata when the service starts."""

    success = load_model_and_metadata()

    if success:
        logger.info("Prediction service initialized successfully")
    else:
        logger.error("Failed to load model at startup")


# Health check endpoint
@app.get(
    "/health",
    response_model=HealthCheckResponse,
    tags=["Health"],
    responses={
        503: {
            "model": HealthCheckResponse,
            "description": "Service unavailable"
        }
    }
)
def health_check(response: Response):
    """Check service availability and model loading status."""

    health = check_health()

    if health["status"] != "healthy":
        response.status_code = 503

    return HealthCheckResponse(**health)


# Model information endpoint
@app.get(
    "/model/info",
    response_model=ModelInfoResponse,
    tags=["Model"],
    responses={
        503: {"description": "Model metadata unavailable"}
    }
)
def model_info():
    """Return information about the loaded model."""

    try:
        info = get_model_info()

    except ValueError as error:
        raise HTTPException(
            status_code=503,
            detail=str(error)
        ) from error

    return ModelInfoResponse(**info)


# Prediction endpoint
@app.post(
    "/predict",
    response_model=PredictionResponse,
    tags=["Prediction"],
    responses={
        503: {"description": "Model unavailable"},
        500: {"description": "Internal prediction error"}
    }
)
def predict(request: HousePredictionRequest):
    """Predict property price using all 13 input features."""

    if check_health()["status"] != "healthy":
        raise HTTPException(
            status_code=503,
            detail="Prediction model is unavailable"
        )

    try:
        # Convert the validated request to a dictionary
        features_dict = request.model_dump()

        # Execute model inference
        predicted_price = make_prediction(features_dict)

        # Retrieve model version from metadata
        model_version = get_model_info()["version"]

        # Return the structured prediction response
        return PredictionResponse(
            predicted_price=predicted_price,
            currency="USD",
            model_version=model_version
        )

    except Exception as error:
        logger.exception("Prediction failed")

        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during prediction"
        ) from error


# Root endpoint
@app.get("/", tags=["General"])
def root():
    """Return basic API information."""

    return {
        "name": "House Price Prediction API",
        "version": API_VERSION,
        "endpoints": [
            "/health - Check service health",
            "/model/info - Get model information",
            "/predict - Make price prediction",
            "/docs - Interactive API documentation"
        ]
    }
