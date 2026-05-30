"""
Telecom Customers Churn Predictor
Main Streamlit entry-point.

Run with:
    streamlit run app.py
"""

import warnings
warnings.filterwarnings("ignore")

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix,
)

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Telecom Customers Churn Predictor",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
DROP_COLS = [
    "CustomerID", "Count", "Country", "State", "City",
    "Zip Code", "Lat Long", "Latitude", "Longitude",
]

CATEGORICAL_FEATURES = [
    "Gender", "Senior Citizen", "Partner", "Dependents",
    "Phone Service", "Multiple Lines", "Internet Service",
    "Online Security", "Online Backup", "Device Protection",
    "Tech Support", "Streaming TV", "Streaming Movies",
    "Contract", "Paperless Billing", "Payment Method",
]

NUMERIC_FEATURES = ["Tenure Months", "Monthly Charges", "Total Charges"]

ALL_FEATURES = [
    "Gender", "Senior Citizen", "Partner", "Dependents",
    "Tenure Months", "Phone Service", "Multiple Lines",
    "Internet Service", "Online Security", "Online Backup",
    "Device Protection", "Tech Support", "Streaming TV",
    "Streaming Movies", "Contract", "Paperless Billing",
    "Payment Method", "Monthly Charges", "Total Charges",
]

# ---------------------------------------------------------------------------
# Data loading and model training
# ---------------------------------------------------------------------------

@st.cache_resource(show_spinner="Training CatBoost model, please wait...")
def load_and_train():
    """
    Loads the dataset, applies preprocessing, trains a CatBoost classifier,
    and returns the trained model, test data, metrics, and feature metadata.
    """
    df = pd.read_excel("Telecom_Customers_Churn.xlsx")

    # Drop non-informative columns
    df.drop(columns=[c for c in DROP_COLS if c in df.columns], inplace=True)

    # Binary target
    df["Churn"] = (df["Churn Label"] == "Yes").astype(int)
    df.drop(columns=["Churn Label"], inplace=True)

    # Fix Total Charges
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")
    df["Total Charges"] = df["Total Charges"].fillna(df["Total Charges"].median())

    # Convert categoricals to string (CatBoost native handling)
    for col in CATEGORICAL_FEATURES:
        if col in df.columns:
            df[col] = df[col].astype(str)

    X = df[ALL_FEATURES]
    y = df["Churn"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    cat_indices = [ALL_FEATURES.index(c) for c in CATEGORICAL_FEATURES]

    model = CatBoostClassifier(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        random_state=42,
        verbose=0,
        auto_class_weights="Balanced",
    )
    model.fit(X_train, y_train, cat_features=cat_indices)

    y_pred = model.predict(X_test)

    metrics = {
        "Accuracy":  round(accuracy_score(y_test, y_pred), 4),
        "Precision": round(precision_score(y_test, y_pred, zero_division=0), 4),
        "Recall":    round(recall_score(y_test, y_pred, zero_division=0), 4),
        "F1-Score":  round(f1_score(y_test, y_pred, zero_division=0), 4),
        "cm":        confusion_matrix(y_test, y_pred),
    }

    # Feature importances
    importances = model.get_feature_importance()
    feat_importance_df = pd.DataFrame({
        "Feature":    ALL_FEATURES,
        "Importance": importances,
    }).sort_values("Importance", ascending=False).reset_index(drop=True)

    return model, metrics, feat_importance_df, X_test, y_test


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.title("Telecom Customers Churn Predictor")
st.sidebar.markdown("---")
page = st.sidebar.radio(
    "Navigate",
    ["HOME", "PREDICTOR"],
    index=0,
)
st.sidebar.markdown("---")
st.sidebar.info(
    "HOME: Project Overview\n\n"
    "PREDICTOR: Churn Prediction"
)

# ---------------------------------------------------------------------------
# Load model
# ---------------------------------------------------------------------------
model, metrics, feat_importance_df, X_test, y_test = load_and_train()


# ===========================================================================
# PAGE: HOME
# ===========================================================================
if page == "HOME":
    st.title("Telecom Customers Churn Predictor")
    st.markdown(
        "This application uses a **CatBoost** classifier trained on the IBM Telco "
        "Customer Churn dataset to predict whether a customer will leave the service."
    )
    st.divider()

    # --- Project overview ---
    st.header("Project Overview")
    col_a, col_b = st.columns(2)

    with col_a:
        st.subheader("Dataset")
        st.markdown(
            "- Source: IBM Telco Customer Churn dataset\n"
            "- Records: 7,043 customer entries\n"
            "- Features: 19 input features (demographics, services, billing)\n"
            "- Target: Churn Label (Yes / No)\n"
            "- Class imbalance: approximately 73.5% No-Churn vs 26.5% Churn"
        )

    with col_b:
        st.subheader("Model")
        st.markdown(
            "- Algorithm: CatBoost Classifier\n"
            "- Handles categorical features natively\n"
            "- Balanced class weights to address class imbalance\n"
            "- Hyperparameters: 300 iterations, depth 6, learning rate 0.05\n"
            "- Train / Test split: 80% / 20% (stratified)"
        )

    st.divider()

    # --- Model performance metrics ---
    st.header("Model Performance")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Accuracy",  f"{metrics['Accuracy']:.4f}")
    m2.metric("Precision", f"{metrics['Precision']:.4f}")
    m3.metric("Recall",    f"{metrics['Recall']:.4f}")
    m4.metric("F1-Score",  f"{metrics['F1-Score']:.4f}")

    st.divider()

    # --- Confusion matrix + Feature importance ---
    st.header("Model Evaluation")
    chart_left, chart_right = st.columns(2)

    with chart_left:
        st.subheader("Confusion Matrix")
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            metrics["cm"],
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax_cm,
            xticklabels=["No Churn", "Churn"],
            yticklabels=["No Churn", "Churn"],
            linewidths=0.5,
        )
        ax_cm.set_xlabel("Predicted Label")
        ax_cm.set_ylabel("Actual Label")
        ax_cm.set_title("Confusion Matrix - CatBoost", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig_cm)

    with chart_right:
        st.subheader("Top 15 Feature Importances")
        top15 = feat_importance_df.head(15)
        fig_fi, ax_fi = plt.subplots(figsize=(6, 5))
        palette = sns.color_palette("coolwarm", n_colors=15)
        ax_fi.barh(
            top15["Feature"][::-1],
            top15["Importance"][::-1],
            color=palette,
            edgecolor="black",
            alpha=0.88,
        )
        for i, (imp, feat) in enumerate(zip(top15["Importance"][::-1], top15["Feature"][::-1])):
            ax_fi.text(imp + 0.3, i, f"{imp:.2f}", va="center", fontsize=8)
        ax_fi.set_xlabel("Importance Score")
        ax_fi.set_title("CatBoost Feature Importances", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig_fi)

    st.divider()

    # --- Business insights ---
    st.header("Business Insights")
    st.markdown(
        "Based on the feature importance analysis and model outputs:"
    )

    insight_data = {
        "Insight": [
            "Month-to-month contracts drive highest churn",
            "Low tenure customers are at greatest risk",
            "High monthly charges correlate with churn",
            "Absence of Online Security and Tech Support increases risk",
            "Electronic check payment method associates with higher churn",
        ],
        "Recommended Action": [
            "Offer loyalty discounts for annual or two-year contracts",
            "Trigger retention campaigns within the first 6 months of service",
            "Introduce tiered pricing or bundle discounts for high-charge customers",
            "Bundle security and support services for at-risk customer segments",
            "Promote automatic payment methods with incentives",
        ],
    }
    st.table(pd.DataFrame(insight_data))


# ===========================================================================
# PAGE: PREDICTOR
# ===========================================================================
else:
    st.title("Churn Predictor")
    st.markdown(
        "Fill in the customer details below and click **Predict** to get a churn prediction."
    )
    st.divider()

    # --- Input form ---
    with st.form("predictor_form"):
        st.subheader("Customer Demographics")
        d1, d2, d3 = st.columns(3)

        with d1:
            gender     = st.radio("Gender", ["Male", "Female"], horizontal=True)
            senior     = st.radio("Senior Citizen", ["No", "Yes"], horizontal=True)
            partner    = st.radio("Partner", ["No", "Yes"], horizontal=True)
            dependents = st.radio("Dependents", ["No", "Yes"], horizontal=True)

        with d2:
            tenure  = st.slider("Tenure (months)", 0, 72, 12)
            monthly = st.slider("Monthly Charges ($)", min_value=0.0, max_value=200.0, value=65.0, step=0.5)
            total   = st.slider("Total Charges ($)", min_value=0.0, max_value=10000.0, value=780.0, step=10.0)

        with d3:
            contract  = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
            payment   = st.selectbox("Payment Method", [
                "Electronic check", "Mailed check",
                "Bank transfer (automatic)", "Credit card (automatic)",
            ])
            paperless = st.radio("Paperless Billing", ["No", "Yes"], horizontal=True)

        st.divider()
        st.subheader("Services Subscribed")
        s1, s2, s3 = st.columns(3)

        with s1:
            phone        = st.radio("Phone Service", ["No", "Yes"], horizontal=True)
            multiple     = st.radio("Multiple Lines", ["No", "Yes", "No phone service"], horizontal=True)
            internet     = st.radio("Internet Service", ["DSL", "Fiber optic", "No"], horizontal=True)

        with s2:
            online_sec  = st.radio("Online Security", ["No", "Yes", "No internet service"], horizontal=True)
            online_bk   = st.radio("Online Backup",   ["No", "Yes", "No internet service"], horizontal=True)
            device_prot = st.radio("Device Protection", ["No", "Yes", "No internet service"], horizontal=True)

        with s3:
            tech_support = st.radio("Tech Support",     ["No", "Yes", "No internet service"], horizontal=True)
            streaming_tv = st.radio("Streaming TV",     ["No", "Yes", "No internet service"], horizontal=True)
            streaming_mv = st.radio("Streaming Movies", ["No", "Yes", "No internet service"], horizontal=True)

        st.divider()
        submitted = st.form_submit_button("Predict", use_container_width=True)

    # --- Prediction ---
    if submitted:
        input_dict = {
            "Gender":            gender,
            "Senior Citizen":    senior,
            "Partner":           partner,
            "Dependents":        dependents,
            "Tenure Months":     tenure,
            "Phone Service":     phone,
            "Multiple Lines":    multiple,
            "Internet Service":  internet,
            "Online Security":   online_sec,
            "Online Backup":     online_bk,
            "Device Protection": device_prot,
            "Tech Support":      tech_support,
            "Streaming TV":      streaming_tv,
            "Streaming Movies":  streaming_mv,
            "Contract":          contract,
            "Paperless Billing": paperless,
            "Payment Method":    payment,
            "Monthly Charges":   monthly,
            "Total Charges":     total,
        }
        input_df = pd.DataFrame([input_dict])[ALL_FEATURES]

        # Ensure categorical columns are strings
        for col in CATEGORICAL_FEATURES:
            input_df[col] = input_df[col].astype(str)

        prediction  = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]
        churn_prob  = probability[1]

        st.divider()
        res_col, metric_col = st.columns([1, 2])

        with res_col:
            st.subheader("Prediction Result")
            if prediction == 1:
                st.error("CHURN - This customer is at risk of leaving.")
            else:
                st.success("NO CHURN - This customer is likely to stay.")

            st.metric("Churn Probability",   f"{churn_prob:.1%}")
            st.metric("Retention Probability", f"{1 - churn_prob:.1%}")

        with metric_col:
            st.subheader("Model Performance Reference")
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Accuracy",  f"{metrics['Accuracy']:.4f}")
            c2.metric("Precision", f"{metrics['Precision']:.4f}")
            c3.metric("Recall",    f"{metrics['Recall']:.4f}")
            c4.metric("F1-Score",  f"{metrics['F1-Score']:.4f}")

            # Probability bar
            st.markdown("**Prediction Confidence**")
            fig_bar, ax_bar = plt.subplots(figsize=(6, 1.2))
            ax_bar.barh([""], [churn_prob], color="#e74c3c", height=0.4, label="Churn")
            ax_bar.barh([""], [1 - churn_prob], left=[churn_prob],
                        color="#2ecc71", height=0.4, label="No Churn")
            ax_bar.set_xlim(0, 1)
            ax_bar.set_xlabel("Probability")
            ax_bar.legend(loc="upper right", fontsize=8)
            ax_bar.set_title("Churn vs No-Churn Probability", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig_bar)
