<div align="center">

# 🏡 House Price Prediction API

### Machine Learning · REST API · Model Serving

[![Python](https://img.shields.io/badge/Python-3.11-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.5.1-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![NumPy](https://img.shields.io/badge/NumPy-1.26.4-013243?style=for-the-badge&logo=numpy&logoColor=white)](https://numpy.org/)
[![Pydantic](https://img.shields.io/badge/Pydantic-E92063?style=for-the-badge&logo=pydantic&logoColor=white)](https://docs.pydantic.dev/)
[![Swagger](https://img.shields.io/badge/Swagger-85EA2D?style=for-the-badge&logo=swagger&logoColor=black)](https://swagger.io/)

![Version](https://img.shields.io/badge/Model-v1.0.0-blue)
![Validation](https://img.shields.io/badge/Local%20validation-passed-brightgreen)
![Project](https://img.shields.io/badge/Project-Academic-purple)

**Serving a pre-trained Random Forest regression model through a structured REST API.**

[Overview](#-overview) · [Architecture](#-architecture) · [Installation](#-getting-started) · [Endpoints](#-api-endpoints) · [Validation](#-functional-validation)

</div>

---

## 🎯 Overview

This academic project demonstrates the integration of a pre-trained machine learning model into a web service for real estate price prediction. The API exposes structured prediction requests, input validation, model metadata, health monitoring and interactive documentation.

The focus is on model serving rather than model training. The original model and metadata supplied with the assignment were preserved.

## ✨ Key Features

| Feature | Description |
|---|---|
| 🤖 Machine Learning | Pre-trained Random Forest regression model |
| ⚡ REST API | FastAPI endpoints for prediction and monitoring |
| 🛡️ Input Validation | Pydantic schemas with feature constraints |
| 🔄 Model Lifecycle | Model loaded at startup and reused across requests |
| 📊 Model Metadata | Version, feature order and reported performance |
| 🩺 Health Monitoring | Model and metadata availability checks |
| 📚 Interactive Documentation | Automatically generated Swagger UI |
| 🚦 Error Handling | HTTP 422, 500 and 503 responses |

## 🏗️ Architecture

```mermaid
flowchart TD
    A[Client / Swagger UI] --> B[FastAPI - main.py]
    B --> C[Pydantic - schemas.py]
    C --> D[Inference service - api.py]
    E[model.pkl] --> D
    F[model_metadata.json] --> D
    D --> G[Prediction response]
    G --> A
```

The application loads the serialized model and metadata during startup. Prediction requests are validated and transformed into a NumPy array using the feature order specified in the metadata before inference.

## 📊 Model Information

<div align="center">

| 🤖 Algorithm | 🔢 Features | 📉 Reported RMSE | 🏷️ Version |
|:---:|:---:|:---:|:---:|
| Random Forest | 13 | 15,928.86 | 1.0.0 |

</div>

- **Model class:** `RandomForestRegressor`
- **Training date:** November 17, 2025
- **Serialization:** Joblib
- **Training:** Pre-trained model supplied with the academic assignment

The RMSE is taken from the supplied metadata and was not independently recalculated.

## 📁 Project Structure

```text
house-price-prediction-api/
├── api.py                  # Model loading and inference
├── main.py                 # FastAPI application and routes
├── schemas.py              # Request and response validation
├── model.pkl               # Pre-trained regression model
├── model_metadata.json     # Model information and feature order
└── README.md               # Project documentation
```

## 🛠️ Technology Stack

| Layer | Technologies |
|---|---|
| Language | Python 3.11 |
| Web service | FastAPI, Uvicorn |
| Validation | Pydantic |
| Machine learning | Scikit-learn 1.5.1 |
| Numerical computing | NumPy 1.26.4 |
| Serialization | Joblib |
| Documentation | Swagger UI, OpenAPI |
| Version control | Git, GitHub |

## 🚀 Getting Started

### 1. Clone the repository

```bash
git clone https://github.com/brngds/house-price-prediction-api.git
cd house-price-prediction-api
```

### 2. Create the Python environment

```bash
conda create -n house-price-api python=3.11 -y
conda activate house-price-api
```

### 3. Install dependencies

```bash
python -m pip install "numpy==1.26.4" "scikit-learn==1.5.1" fastapi "uvicorn[standard]" pydantic joblib
```

### 4. Start the application

```bash
uvicorn main:app --reload
```

| Resource | Local URL |
|---|---|
| 🌐 API | http://127.0.0.1:8000 |
| 📚 Swagger UI | http://127.0.0.1:8000/docs |
| 📄 OpenAPI | http://127.0.0.1:8000/openapi.json |

## 🔌 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | API overview |
| `GET` | `/health` | Service health and model availability |
| `GET` | `/model/info` | Model metadata |
| `POST` | `/predict` | Property price prediction |
| `GET` | `/docs` | Interactive documentation |
| `GET` | `/openapi.json` | OpenAPI specification |

### 🩺 Health Check

```json
{
  "status": "healthy",
  "model_loaded": true,
  "message": "Model and metadata loaded successfully"
}
```

## 🧩 Input Features

Features are listed in the order defined by the supplied model metadata.

| # | Feature | Type | Accepted values |
|---:|---|---|---|
| 1 | `total_images` | Integer | 0–50 |
| 2 | `beds` | Integer | 0–10 |
| 3 | `baths` | Float | 0–10 |
| 4 | `area` | Float | Greater than 0, up to 10,000 |
| 5 | `latitude` | Float | −90 to 90 |
| 6 | `longitude` | Float | −180 to 180 |
| 7 | `garden` | Binary | 0 or 1 |
| 8 | `garage` | Binary | 0 or 1 |
| 9 | `new_construction` | Binary | 0 or 1 |
| 10 | `pool` | Binary | 0 or 1 |
| 11 | `terrace` | Binary | 0 or 1 |
| 12 | `air_conditioning` | Binary | 0 or 1 |
| 13 | `parking` | Binary | 0 or 1 |

## 💰 Example Prediction

### Request — `POST /predict`

```json
{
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
```

### Response — HTTP 200

```json
{
  "predicted_price": 480032.65,
  "currency": "USD",
  "model_version": "1.0.0"
}
```

> This is the response observed during local functional validation, not a verified market valuation.

## 🛡️ Validation and Error Handling

| HTTP status | Meaning |
|---|---|
| `200 OK` | Successful request |
| `422 Unprocessable Entity` | Invalid request data |
| `500 Internal Server Error` | Internal prediction failure |
| `503 Service Unavailable` | Model or service unavailable |

## ✅ Functional Validation

| Test | Result |
|---|:---:|
| Model and metadata loading | ✅ Passed |
| Health endpoint | ✅ Passed |
| Model information and feature order | ✅ Passed |
| Valid prediction request | ✅ Passed |
| Invalid input rejection | ✅ Passed |
| Interactive Swagger documentation | ✅ Passed |

Validation was performed locally using the running API and Swagger UI. Automated tests and cloud deployment are outside the scope of this project.

## ⚠️ Limitations

- The original model was not retrained or independently evaluated.
- The training dataset and geographic coverage were not independently verified.
- USD is the configured response currency; the original currency and area-unit assumptions were not independently verified.
- Predictions are intended for educational purposes, not professional real estate valuation.

## 🎓 Academic Context

Developed for the **APIs and Web Services** project in the TripleTen MBA in Data Science & Artificial Intelligence, focusing on the integration of machine learning models with REST APIs.

## 👨‍💻 Author

**Brunno Guedes Leão de Almeida**

MBA in Data Science & Artificial Intelligence — TripleTen

[![GitHub](https://img.shields.io/badge/GitHub-brngds-181717?style=for-the-badge&logo=github)](https://github.com/brngds)

---

<div align="center">

**🏡 House Price Prediction API**

Machine Learning · API Development · Model Serving

</div>
