# Telco Customer Churn Prediction

An end-to-end machine learning system for predicting customer churn in the telecommunications industry.

The project covers the complete ML lifecycle including data validation, preprocessing, feature engineering, model training, experiment tracking, model serving, REST API development, and cloud deployment.

## Live Demo

Try the deployed churn prediction application:

https://telco-churn-prediction-9vmv.onrender.com/ui

API Health Check:

https://telco-churn-prediction-9vmv.onrender.com

FastAPI Documentation:

https://telco-churn-prediction-9vmv.onrender.com/docs

---

## Project Overview

Customer churn is a major challenge for telecommunications companies. Identifying customers who are likely to leave allows businesses to take proactive retention measures.

This project builds an XGBoost-based churn prediction system that analyzes customer demographics, subscribed services, contract information, and billing behaviour to identify customers at high risk of churn.

The final model is exposed through a FastAPI REST API and an interactive Gradio web interface.

---

## System Architecture

```text
Raw Telco Customer Data
          |
          v
   Data Validation
          |
          v
     Preprocessing
          |
          v
   Feature Engineering
          |
          v
 Train / Test Split
          |
          v
   XGBoost Training
          |
          v
   Model Evaluation
          |
          v
 MLflow Experiment Tracking
          |
          v
 Production Model Export
          |
          v
     FastAPI API
          |
          v
     Gradio UI
          |
          v
   Render Deployment
```

---

## Model Performance

The final XGBoost model achieved the following performance on the test dataset:

| Metric    | Score |
| --------- | ----: |
| Precision | 0.487 |
| Recall    | 0.829 |
| F1 Score  | 0.613 |
| ROC AUC   | 0.836 |
| Accuracy  | 0.722 |

The model prioritizes **recall for churn customers**.

In churn prediction, failing to identify a customer who is likely to leave can result in lost revenue. Therefore, the model is optimized to detect a larger proportion of actual churn customers.

The model achieved a churn recall of **82.9%**.

---

## Machine Learning Pipeline

### Data Validation

The pipeline performs data quality checks before model training.

Validation includes:

- Required column validation
- Null value checks
- Categorical value validation
- Numeric range validation
- Business logic validation
- Data consistency checks

### Data Preprocessing

The preprocessing pipeline:

- Removes customer identifiers
- Converts `TotalCharges` to numeric
- Encodes the target variable
- Handles missing numeric values
- Cleans column names

### Feature Engineering

Categorical features are transformed using:

- Deterministic binary encoding
- One-hot encoding for multi-category features
- Boolean-to-integer conversion

The final processed dataset contains **30 model features**.

### Model Training

The final model uses XGBoost.

Class imbalance is handled using:

```text
scale_pos_weight
```

The imbalance ratio is calculated automatically from the training dataset.

### Experiment Tracking

MLflow is used during model development to track:

- Model parameters
- Evaluation metrics
- Training datasets
- Model artifacts
- Experiment runs

The production model is exported separately for lightweight deployment.

---

## Technology Stack

### Machine Learning

- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Optuna

### MLOps

- MLflow
- Data validation pipeline
- Production model artifacts
- Training-serving feature consistency

### Backend

- FastAPI
- Pydantic
- Uvicorn

### User Interface

- Gradio

### Deployment

- Render

---

## Project Structure

```text
telco-churn-prediction/
|
|-- artifacts/
|   |-- model.json
|   |-- feature_columns.json
|   `-- preprocessing.pkl
|
|-- data/
|   |-- raw/
|   `-- processed/
|
|-- notebooks/
|   `-- eda.ipynb
|
|-- scripts/
|   |-- prepare_processed_data.py
|   |-- run_pipeline.py
|   |-- test_pipeline_phase1_data_features.py
|   `-- test_pipeline_phase2_modeling.py
|
|-- src/
|   |-- app/
|   |   `-- main.py
|   |
|   |-- data/
|   |   |-- load_data.py
|   |   `-- preprocess.py
|   |
|   |-- features/
|   |   `-- build_features.py
|   |
|   |-- models/
|   |   |-- train.py
|   |   |-- tune.py
|   |   `-- evaluate.py
|   |
|   |-- serving/
|   |   `-- inference.py
|   |
|   `-- utils/
|       |-- utils.py
|       `-- validate_data.py
|
|-- requirements.txt
|-- .gitignore
`-- README.md
```

---

## Running the Project Locally

### 1. Clone the repository

```bash
git clone https://github.com/rujulbakshi24/telco-churn-prediction.git
```

```bash
cd telco-churn-prediction
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Start the application

```bash
python -m uvicorn src.app.main:app --reload
```

Open the Gradio interface:

```text
http://127.0.0.1:8000/ui
```

FastAPI documentation:

```text
http://127.0.0.1:8000/docs
```

---

## Running the Training Pipeline

Run the complete machine learning pipeline using:

```bash
python scripts/run_pipeline.py --input data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv --target Churn
```

The pipeline performs:

```text
Load Data
    |
Validate Data
    |
Preprocess Data
    |
Build Features
    |
Split Dataset
    |
Train XGBoost
    |
Evaluate Model
    |
Track Experiment
    |
Export Production Model
```

---

## API Endpoint

### POST `/predict`

Example request:

```json
{
  "gender": "Female",
  "Partner": "No",
  "Dependents": "No",
  "PhoneService": "Yes",
  "MultipleLines": "No",
  "InternetService": "Fiber optic",
  "OnlineSecurity": "No",
  "OnlineBackup": "No",
  "DeviceProtection": "No",
  "TechSupport": "No",
  "StreamingTV": "Yes",
  "StreamingMovies": "Yes",
  "Contract": "Month-to-month",
  "PaperlessBilling": "Yes",
  "PaymentMethod": "Electronic check",
  "tenure": 1,
  "MonthlyCharges": 85.0,
  "TotalCharges": 85.0
}
```

Example response:

```json
{
  "prediction": "Likely to churn (Probability: 84.32%)"
}
```

---

## Key Features

- End-to-end machine learning pipeline
- Automated data validation
- Reusable preprocessing modules
- Deterministic feature engineering
- XGBoost churn prediction
- Class imbalance handling
- MLflow experiment tracking
- Optuna hyperparameter tuning
- Training-serving feature consistency
- FastAPI REST API
- Interactive Gradio interface
- Cloud deployment

---

## Future Improvements

- SHAP-based model explainability
- Customer churn risk categories
- Batch prediction support
- Model monitoring and data drift detection
- Automated model retraining
- CI/CD pipeline
- Customer retention recommendation engine

---

## Author

**Rujul Bakshi**

B.Tech Data Science Student

GitHub: https://github.com/rujulbakshi24
