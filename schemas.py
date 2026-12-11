
from pydantic import BaseModel, ConfigDict, Field


class HousePredictionRequest(BaseModel):
    """Schema for house prediction request."""

    # Property listing features
    total_images: int = Field(
        ..., ge=0, le=50,
        description="Number of property images (0-50)"
    )

    # Basic property features
    beds: int = Field(
        ..., ge=0, le=10,
        description="Number of bedrooms (0-10)"
    )
    baths: float = Field(
        ..., ge=0, le=10,
        description="Number of bathrooms (0-10)"
    )
    area: float = Field(
        ..., gt=0, le=10000,
        description="Property area in square feet"
    )

    # Location features
    latitude: float = Field(
        ..., ge=-90, le=90,
        description="Property latitude"
    )
    longitude: float = Field(
        ..., ge=-180, le=180,
        description="Property longitude"
    )

    # Binary features
    garden: int = Field(
        ..., ge=0, le=1,
        description="Has garden: 0=No, 1=Yes"
    )
    garage: int = Field(
        ..., ge=0, le=1,
        description="Has garage: 0=No, 1=Yes"
    )
    new_construction: int = Field(
        ..., ge=0, le=1,
        description="Is new construction: 0=No, 1=Yes"
    )
    pool: int = Field(
        ..., ge=0, le=1,
        description="Has pool: 0=No, 1=Yes"
    )
    terrace: int = Field(
        ..., ge=0, le=1,
        description="Has terrace: 0=No, 1=Yes"
    )
    air_conditioning: int = Field(
        ..., ge=0, le=1,
        description="Has AC: 0=No, 1=Yes"
    )
    parking: int = Field(
        ..., ge=0, le=1,
        description="Has parking: 0=No, 1=Yes"
    )

    model_config = ConfigDict(
        extra="forbid",
        allow_inf_nan=False,
        json_schema_extra={
            "example": {
                "total_images": 10,
                "beds": 3,
                "baths": 2.5,
                "area": 1800.0,
                "latitude": 40.7128,
                "longitude": -74.0060,
                "garden": 1,
                "garage": 1,
                "new_construction": 0,
                "pool": 0,
                "terrace": 1,
                "air_conditioning": 1,
                "parking": 1
            }
        }
    )


class PredictionResponse(BaseModel):
    """Schema for prediction response."""

    predicted_price: float = Field(
        ..., description="Predicted property price"
    )
    currency: str = Field(
        default="USD",
        description="Currency of the predicted price"
    )
    model_version: str = Field(
        ..., description="Version of the model used"
    )


class ModelInfoResponse(BaseModel):
    """Schema for model information response."""

    model_type: str = Field(
        ..., description="Type of machine learning model"
    )
    version: str = Field(
        ..., description="Model version"
    )
    features: list[str] = Field(
        ..., description="Ordered list of model features"
    )
    training_date: str = Field(
        ..., description="Model training date"
    )
    rmse: float = Field(
        ..., ge=0,
        description="Root Mean Squared Error"
    )
    description: str = Field(
        ..., description="Model description"
    )


class HealthCheckResponse(BaseModel):
    """Schema for health check response."""

    status: str = Field(
        ..., pattern="^(healthy|unhealthy)$",
        description="Current service health status"
    )
    model_loaded: bool = Field(
        ..., description="Whether the model is loaded"
    )
    message: str = Field(
        ..., description="Descriptive health message"
    )
