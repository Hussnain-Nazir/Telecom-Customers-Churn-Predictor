# Telecom Customers Churn Predictor

A machine learning application that predicts customer churn for a telecom provider using the CatBoost gradient boosting classifier. The project includes an interactive Streamlit web application and a Jupyter notebook with the full data science pipeline.

---

## Pages

| Page          | Description |
|---------------|-------------|
| **HOME**      | Project overview, model performance metrics, confusion matrix, and feature importances |
| **PREDICTOR** | nter customer attributes and receive a live churn prediction with probability scores |

---

## Project Structure

```
Telecom-Customers-Churn-Predictor/
├── app.py                                   # Streamlit web application
├── telecom_customers_churn_predictor.ipynb  # Jupyter notebook
├── telecom_customers_churn.xlsx             # Dataset
├── requirements.txt                         # Python dependencies
└── README.md                                # README
```

---

## Dataset

- **Source:** IBM Telco Customer Churn dataset
- **Records:** 7,043 customer entries
- **Features:** 29 raw columns; 19 used as model inputs after dropping identifiers and geographic columns
- **Target:** Churn Label (Yes / No)
- **Class distribution:** approximately 73.5% No-Churn, 26.5% Churn

---

## Model

**Algorithm:** CatBoost Classifier

CatBoost was selected for this project because:

- It handles categorical features natively, without requiring one-hot encoding or label encoding
- The `auto_class_weights='Balanced'` setting addresses the class imbalance directly
- It provides built-in regularization that reduces overfitting
- Feature importances are available out of the box for business interpretation

**Hyperparameters:**

| Parameter | Value |
|---|---|
| iterations | 300 |
| depth | 6 |
| learning_rate | 0.05 |
| auto_class_weights | Balanced |
| random_state | 42 |

**Train / Test Split:** 80% training, 20% test, stratified by class label.

---

## Requirements

- Python 3.9 or higher
- See `requirements.txt` for full package list

---

## Getting started

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Train the model

```bash
jupyter notebook Telecom_Customers_Price_Predictor.ipynb
```

This trains the CatBoost model.

### 4. Launch the app

```bash
streamlit run app.py
```

The app will open in your browser at `http://localhost:8501`.

---

## Key Results

| Metric | Score |
|---|---|
| Accuracy | ~0.77 |
| Precision | ~0.54 |
| Recall | ~0.79 |
| F1-Score | ~0.64 |

Recall is prioritized as the business-critical metric: missing a churner is more costly than a false alarm.

---

## Business Insights

- Month-to-month contract customers have the highest churn rate
- Customers with low tenure (under 6 months) are at greatest risk
- High monthly charges correlate positively with churn
- Customers without Online Security or Tech Support are more likely to leave
- Electronic check payment method is associated with higher churn
