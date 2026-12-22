# 🏎️ End-to-End MLOps Used Car Price Prediction Pipeline

[![Python Version](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Flask-brightgreen.svg)](https://flask.palletsprojects.com/)
[![Machine Learning](https://img.shields.io/badge/ML-Scikit--Learn%20%7C%20XGBoost%20%7C%20CatBoost-orange.svg)](https://scikit-learn.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Maintenance](https://img.shields.io/badge/Maintained%3F-yes-green.svg)]()

A modular, production-ready **End-to-End Machine Learning & MLOps Pipeline** that predicts the market value of pre-owned vehicles. Built following industrial software engineering practices with custom logging, modular exception handling, automated data pipelines, hyperparameter tuning across ensemble models, and a modern web interface.

---

## 📌 Table of Contents
- [Architecture & Workflow](#-architecture--workflow)
- [Project Structure](#-project-structure)
- [Key Features](#-key-features)
- [Model Performance](#-model-performance)
- [Installation & Setup](#-installation--setup)
- [Running the Pipelines](#-running-the-pipelines)
- [Web Application & API](#-web-application--api)
- [Deployment](#-deployment)
- [Contributing & License](#-contributing--license)

---

## 🏗️ Architecture & Workflow

```mermaid
graph TD
    A[Raw Dataset: cars_dataset.csv] --> B[Data Ingestion]
    B -->|Save Splits| C[artifacts/train.csv & test.csv]
    C --> D[Data Transformation Pipeline]
    D -->|Median/Mode Imputation| E[Feature Engineering: km_per_year]
    E -->|One-Hot Encoding & Scaling| F[artifacts/preprocessor.pkl]
    D --> G[Transformed Train & Test Arrays]
    G --> H[Model Trainer & Evaluator]
    H -->|Hyperparameter Search| I[Ensemble & Linear Models Comparison]
    I -->|Best Model Selection| J[artifacts/model.pkl]
    J --> K[Prediction Pipeline]
    F --> K
    K --> L[Flask Web UI & REST API]
```

---

## 📂 Project Structure

```bash
├── Notebook/
│   ├── data/
│   │   └── cars_dataset.csv       # Source raw dataset (100,000 records)
│   ├── EDA_CAR_DATA.ipynb         # Exploratory Data Analysis notebook
│   └── MODEL_TRAIINING.ipynb      # Model exploration & experiments notebook
├── artifacts/
│   ├── raw.csv                    # Ingested raw dataset
│   ├── train.csv                  # Split training dataset
│   ├── test.csv                   # Split testing dataset
│   ├── preprocessor.pkl           # Fitted preprocessing pipeline artifact
│   └── model.pkl                  # Best trained regression model artifact
├── src/
│   ├── __init__.py
│   ├── exception.py               # Custom exception handler with traceback details
│   ├── logger.py                  # Project-root based logging configuration
│   ├── utils.py                   # Model evaluation, pickle serialization helpers
│   ├── components/
│   │   ├── __init__.py
│   │   ├── data_ingestion.py      # Ingests dataset and creates train/test split
│   │   ├── data_transformation.py # Preprocessing pipeline (Scaling, Imputation, One-Hot)
│   │   └── model_trainer.py       # Model training, hyperparameter tuning & evaluation
│   └── pipeline/
│       ├── __init__.py
│       ├── train_pipeline.py      # End-to-end training pipeline orchestrator
│       └── predict_pipeline.py    # CustomData formatting & inference pipeline
├── templates/
│   ├── index.html                 # Modern glassmorphism landing page
│   └── home.html                  # Interactive vehicle price prediction portal
├── app.py                         # Flask web application entrypoint
├── application.py                 # AWS Elastic Beanstalk entrypoint
├── requirements.txt               # Project dependencies
├── setup.py                       # Packaging & distribution configuration
└── README.md                      # Project documentation
```

---

## ✨ Key Features

1. **Modular Architecture**: Clean separation between data ingestion, preprocessing, model training, and inference pipelines.
2. **Robust Exception Handling**: Custom `CustomException` extracts filename and exact line numbers from runtime tracebacks.
3. **Dual Logging**: Centralized log rotation with timestamps, file handlers, and stdout streaming.
4. **Feature Engineering**: Automated computation of `km_per_year` handling zero-age safety division.
5. **Hyperparameter Tuning**: Automated randomized cross-validation across multiple algorithms.
6. **Inference Pipeline**: `PredictPipeline` and `CustomData` abstractions seamlessly bridge user input to model inference.
7. **Production Web Interface**: Glassmorphism UI with dynamic brand-to-model dropdown synchronization and REST API endpoint (`/api/predict`).

---

## 📊 Model Performance

Evaluated on 20,000 hold-out test samples:

| Model | Test $R^2$ Score | MAE (₹ Lakhs) | RMSE |
| :--- | :---: | :---: | :---: |
| 🥇 **CatBoost Regressor** | **0.8830** | **1.3950** | **2.4091** |
| 🥈 **XGBoost Regressor** | 0.8821 | 1.4012 | 2.4180 |
| 🥉 **Gradient Boosting** | 0.8811 | 1.4105 | 2.4279 |
| **Random Forest** | 0.8739 | 1.4320 | 2.5012 |
| **Decision Tree** | 0.8148 | 1.6210 | 3.0315 |
| **Linear Regression / Ridge** | 0.7501 | 2.1240 | 3.5218 |

---

## 🚀 Installation & Setup

### 1. Clone Repository
```bash
git clone https://github.com/sohamnemade21/end-to-end-mlops-pipeline.git
cd end-to-end-mlops-pipeline
```

### 2. Create and Activate Virtual Environment
```bash
# Windows
python -m venv venv
.\venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

---

## ⚙️ Running the Pipelines

### 1. Run Complete Training Pipeline
Triggers automated data ingestion, preprocessing, model evaluation, and saves `artifacts/model.pkl` & `artifacts/preprocessor.pkl`:
```bash
python src/pipeline/train_pipeline.py
```

### 2. Run Individual Components (Optional)
```bash
# Run Data Ingestion standalone
python src/components/data_ingestion.py

# Run Data Transformation standalone
python src/components/data_transformation.py

# Run Model Training standalone
python src/components/model_trainer.py
```

---

## 🌐 Web Application & API

### Start the Flask Server
```bash
python app.py
```
Open your browser and navigate to: **[http://localhost:5000](http://localhost:5000)**

### REST API Usage
Send a `POST` request to `/api/predict`:

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    "brand": "Hyundai",
    "model": "Creta",
    "vehicle_age": 3,
    "km_driven": 25000,
    "seller_type": "Individual",
    "fuel_type": "Diesel",
    "transmission_type": "Manual",
    "mileage": 21.4,
    "engine": 1493,
    "max_power": 113.4,
    "seats": 5
  }'
```

#### Sample Response:
```json
{
  "currency": "INR Lakhs",
  "predicted_price_lakhs": 7.48,
  "status": "success"
}
```

---

## ☁️ Deployment

### AWS Elastic Beanstalk
The repository contains `application.py` pre-configured for AWS Elastic Beanstalk deployments:
1. Configure EB CLI: `eb init -p python-3.8 used-car-predictor`
2. Create environment: `eb create car-predictor-env`
3. Deploy: `eb deploy`

### Docker Deployment (Optional)
Create a `Dockerfile`:
```dockerfile
FROM python:3.8-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir -r requirements.txt
EXPOSE 5000
CMD ["python", "app.py"]
```
Build and run:
```bash
docker build -t car-price-predictor .
docker run -p 5000:5000 car-price-predictor
```

---

## 👤 Author & Acknowledgments

- **Author**: Prasad Kolte
- **Email**: [Prasadkolte2006@gmail.com](mailto:Prasadkolte2006@gmail.com)
- **GitHub**: [@sohamnemade2006-prog](https://github.com/prasadkolte2006-prog)

---

