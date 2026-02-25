import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import os
import re
import string
import warnings
warnings.filterwarnings("ignore")

import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
nltk.download("punkt_tab", quiet=True)

from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    roc_auc_score, roc_curve
)

# ================================================================
# PAGE CONFIG
# ================================================================
st.set_page_config(
    page_title="Olist ML Dashboard",
    page_icon=None,
    layout="wide"
)

# ================================================================
# CUSTOM STYLE
# ================================================================
st.markdown("""
    <style>
    .main { background-color: #f9f9f9; }
    .block-container { padding-top: 2rem; }
    h1 { color: #1f3864; font-size: 1.8rem; }
    h2 { color: #2e5090; font-size: 1.3rem; }
    h3 { color: #333333; font-size: 1.1rem; }
    .stMetric label { font-size: 0.85rem; color: #555; }
    </style>
""", unsafe_allow_html=True)

# ================================================================
# PATHS
# ================================================================
DATA_PATH   = "data/final/master_final.csv"
MODELS_PATH = "models/"

# ================================================================
# LOAD DATA AND MODELS
# ================================================================
@st.cache_data
def load_master():
    return pd.read_csv(DATA_PATH)

@st.cache_resource
def load_models():
    models = {}
    files = {
        "classification" : "classification_best_model.pkl",
        "regression"     : "regression_best_model.pkl",
        "clustering"     : "clustering_kmeans_pipeline.pkl",
        "sentiment"      : "nlp_sentiment_pipeline.pkl",
        "spam"           : "nlp_spam_pipeline.pkl",
    }
    for key, fname in files.items():
        path = os.path.join(MODELS_PATH, fname)
        if os.path.exists(path):
            models[key] = joblib.load(path)
    return models

master = load_master()
models = load_models()

# ================================================================
# TEXT PREPROCESSING
# ================================================================
stop_words = set(stopwords.words("portuguese"))

def clean_text(text):
    text = text.lower()
    text = re.sub(r"\d+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = text.strip()
    return text

def preprocess(text):
    cleaned = clean_text(text)
    tokens = word_tokenize(cleaned, language="portuguese")
    tokens = [w for w in tokens if w not in stop_words and len(w) > 2]
    return " ".join(tokens)

# ================================================================
# SIDEBAR
# ================================================================
st.sidebar.title("Olist ML Dashboard")
st.sidebar.markdown("Brazilian E-Commerce Analysis")
st.sidebar.markdown("---")

page = st.sidebar.radio("Navigate", [
    "Home",
    "EDA",
    "Classification",
    "Regression",
    "Clustering",
    "NLP",
    "Time Series"
])

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Dataset:** {len(master):,} records")
st.sidebar.markdown(f"**Features:** {master.shape[1]} columns")
st.sidebar.markdown("---")
st.sidebar.markdown("**Models Loaded:**")
for key in ["classification", "regression", "clustering", "sentiment", "spam"]:
    status = "Loaded" if key in models else "Not Found"
    st.sidebar.markdown(f"- {key.capitalize()}: {status}")

# ================================================================
# HOME PAGE
# ================================================================
if page == "Home":
    st.title("Olist Brazilian E-Commerce — Machine Learning Dashboard")
    st.markdown("An end-to-end machine learning project applying classification, regression, clustering, NLP, and time series analysis on the Olist e-commerce dataset.")
    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Records", f"{len(master):,}")
        st.metric("Features", master.shape[1])
    with col2:
        st.metric("Late Orders", f"{master['is_late'].sum():,}")
        st.metric("On Time Orders", f"{(master['is_late'] == 0).sum():,}")
    with col3:
        st.metric("Avg Delivery Days", f"{master['actual_delivery_days'].mean():.1f}")
        st.metric("Avg Review Score", f"{master['review_score'].mean():.2f}")
    with col4:
        st.metric("Avg Order Value (BRL)", f"{master['payment_value'].mean():.2f}")
        st.metric("Late Order Rate", f"{master['is_late'].mean()*100:.1f}%")

    st.markdown("---")
    st.markdown("### Tasks Covered")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("**Classification**\nPredict if an order will be delivered late")
        st.info("**Regression**\nPredict actual number of delivery days")
    with col2:
        st.info("**Clustering**\nSegment customers by purchasing behavior")
        st.info("**NLP**\nSentiment analysis and spam detection on reviews")
    with col3:
        st.info("**Time Series**\nForecast monthly order volumes")
        st.info("**EDA**\nExplore distributions, trends, and relationships")

    st.markdown("---")
    st.markdown("### Dataset Sample")
    st.dataframe(master.head(10), use_container_width=True)

# ================================================================
# EDA PAGE
# ================================================================
elif page == "EDA":
    st.title("Exploratory Data Analysis")
    st.markdown("Visual exploration of the Olist dataset across orders, payments, and reviews.")
    st.markdown("---")

    tab1, tab2, tab3 = st.tabs(["Orders", "Payments", "Reviews"])

    with tab1:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Order Status Distribution")
            orders_raw = pd.read_csv("data/processed/orders_cleaned.csv")
            status_counts = orders_raw["order_status"].value_counts()
            fig, ax = plt.subplots(figsize=(7, 4))
            bars = ax.bar(status_counts.index, status_counts.values,
                          color="steelblue", edgecolor="black", linewidth=0.5)
            for bar in bars:
                ax.annotate(str(int(bar.get_height())),
                            (bar.get_x() + bar.get_width()/2, bar.get_height()),
                            ha="center", va="bottom", fontsize=8)
            ax.set_title("Order Status Distribution", fontsize=11)
            ax.set_xlabel("Status")
            ax.set_ylabel("Count")
            plt.xticks(rotation=45, ha="right")
            plt.tight_layout()
            st.pyplot(fig)

        with col2:
            st.subheader("Delivery Delay Distribution")
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.hist(master["delivery_delay"].dropna().clip(-50, 100),
                    bins=50, color="darkorange", edgecolor="black", linewidth=0.3)
            ax.axvline(0, color="red", linestyle="--", linewidth=1.5, label="On Time")
            ax.set_title("Delivery Delay Distribution", fontsize=11)
            ax.set_xlabel("Days (negative = early, positive = late)")
            ax.set_ylabel("Count")
            ax.legend()
            plt.tight_layout()
            st.pyplot(fig)

        st.subheader("Monthly Order Trend")
        orders_raw["order_purchase_timestamp"] = pd.to_datetime(orders_raw["order_purchase_timestamp"])
        orders_raw["month"] = orders_raw["order_purchase_timestamp"].dt.to_period("M")
        monthly = orders_raw.groupby("month").size().reset_index(name="order_count")
        monthly["month"] = monthly["month"].dt.to_timestamp()
        fig, ax = plt.subplots(figsize=(12, 4))
        ax.plot(monthly["month"], monthly["order_count"],
                marker="o", color="steelblue", linewidth=2, markersize=4)
        ax.set_title("Monthly Orders Over Time", fontsize=11)
        ax.set_xlabel("Month")
        ax.set_ylabel("Order Count")
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

    with tab2:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Payment Type Distribution")
            pay_counts = master["payment_type"].value_counts()
            fig, ax = plt.subplots(figsize=(7, 4))
            bars = ax.bar(pay_counts.index, pay_counts.values,
                          color="mediumpurple", edgecolor="black", linewidth=0.5)
            for bar in bars:
                ax.annotate(str(int(bar.get_height())),
                            (bar.get_x() + bar.get_width()/2, bar.get_height()),
                            ha="center", va="bottom", fontsize=9)
            ax.set_title("Payment Type Distribution", fontsize=11)
            plt.xticks(rotation=45, ha="right")
            plt.tight_layout()
            st.pyplot(fig)

        with col2:
            st.subheader("Payment Value Distribution")
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.hist(master["payment_value"].dropna().clip(0, 2000),
                    bins=50, color="steelblue", edgecolor="black", linewidth=0.3)
            ax.set_title("Payment Value Distribution (BRL)", fontsize=11)
            ax.set_xlabel("Payment Value (BRL)")
            ax.set_ylabel("Count")
            plt.tight_layout()
            st.pyplot(fig)

    with tab3:
        col1, col2 = st.columns(2)

        with col1:
            st.subheader("Review Score Distribution")
            review_counts = master["review_score"].value_counts().sort_index()
            fig, ax = plt.subplots(figsize=(7, 4))
            bars = ax.bar(review_counts.index, review_counts.values,
                          color="goldenrod", edgecolor="black", linewidth=0.5)
            for bar in bars:
                ax.annotate(str(int(bar.get_height())),
                            (bar.get_x() + bar.get_width()/2, bar.get_height()),
                            ha="center", va="bottom", fontsize=9)
            ax.set_title("Review Score Distribution", fontsize=11)
            ax.set_xlabel("Review Score")
            ax.set_ylabel("Count")
            plt.tight_layout()
            st.pyplot(fig)

        with col2:
            st.subheader("Review Score vs Delivery Delay")
            fig, ax = plt.subplots(figsize=(7, 4))
            sns.boxplot(data=master, x="review_score", y="delivery_delay",
                        palette="coolwarm", ax=ax)
            ax.axhline(0, color="black", linestyle="--", linewidth=1)
            ax.set_ylim(-50, 100)
            ax.set_title("Review Score vs Delivery Delay", fontsize=11)
            ax.set_xlabel("Review Score")
            ax.set_ylabel("Delivery Delay (days)")
            plt.tight_layout()
            st.pyplot(fig)

# ================================================================
# CLASSIFICATION PAGE
# ================================================================
elif page == "Classification":
    st.title("Classification — Predict If Order Will Be Late")
    st.markdown("Enter order details below to predict whether the order will be delivered late or on time.")
    st.markdown("---")

    if "classification" not in models:
        st.error("Classification model not found. Check models/ folder.")
    else:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Delivery Details**")
            estimated_delivery_days = st.slider("Estimated Delivery Days", 1, 60, 20)
            purchase_month          = st.selectbox("Purchase Month", list(range(1, 13)))
            purchase_hour           = st.slider("Purchase Hour", 0, 23, 10)

        with col2:
            st.markdown("**Payment Details**")
            payment_value        = st.number_input("Payment Value (BRL)", 0.0, 10000.0, 150.0)
            payment_installments = st.slider("Payment Installments", 1, 12, 1)
            total_order_value    = st.number_input("Total Order Value (BRL)", 0.0, 10000.0, 170.0)

        with col3:
            st.markdown("**Order Details**")
            purchase_dayofweek = st.selectbox("Day of Week", [0, 1, 2, 3, 4, 5, 6],
                                               format_func=lambda x: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][x])
            purchase_year      = st.selectbox("Purchase Year", [2016, 2017, 2018])
            review_score       = st.slider("Expected Review Score", 1, 5, 4)

        st.markdown("---")
        if st.button("Run Prediction", key="clf"):
            drop_cols = ["is_late", "delivery_delay", "actual_delivery_days",
                         "order_id", "customer_id", "product_id", "seller_id"]
            X = master.drop(columns=drop_cols, errors="ignore")

            sample = X.iloc[[0]].copy()
            sample["estimated_delivery_days"] = estimated_delivery_days
            sample["purchase_month"]          = purchase_month
            sample["purchase_hour"]           = purchase_hour
            sample["payment_value"]           = payment_value
            sample["payment_installments"]    = payment_installments
            sample["total_order_value"]       = total_order_value
            sample["purchase_dayofweek"]      = purchase_dayofweek
            sample["purchase_year"]           = purchase_year
            sample["review_score"]            = review_score

            pred = models["classification"].predict(sample)[0]
            prob = models["classification"].predict_proba(sample)[0]

            col1, col2, col3 = st.columns(3)
            with col1:
                if pred == 1:
                    st.error("Prediction: LATE")
                else:
                    st.success("Prediction: ON TIME")
            with col2:
                st.metric("Probability — On Time", f"{prob[0]*100:.1f}%")
            with col3:
                st.metric("Probability — Late", f"{prob[1]*100:.1f}%")

        st.markdown("---")
        st.markdown("### Model Performance on Test Data")

        drop_cols = ["is_late", "delivery_delay", "actual_delivery_days",
                     "order_id", "customer_id", "product_id", "seller_id"]
        X_full = master.drop(columns=drop_cols, errors="ignore")
        y_full = master["is_late"]

        from sklearn.model_selection import train_test_split
        X_train, X_test, y_train, y_test = train_test_split(
            X_full, y_full, test_size=0.2, random_state=42, stratify=y_full
        )

        y_pred = models["classification"].predict(X_test)
        y_prob = models["classification"].predict_proba(X_test)[:, 1]

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Accuracy",  f"{accuracy_score(y_test, y_pred):.4f}")
        col2.metric("ROC AUC",   f"{roc_auc_score(y_test, y_prob):.4f}")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Confusion Matrix**")
            cm = confusion_matrix(y_test, y_pred)
            fig, ax = plt.subplots(figsize=(5, 4))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                        xticklabels=["On Time", "Late"],
                        yticklabels=["On Time", "Late"])
            ax.set_title("Confusion Matrix — Best Model", fontsize=11)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            plt.tight_layout()
            st.pyplot(fig)

        with col2:
            st.markdown("**ROC AUC Curve**")
            fpr, tpr, _ = roc_curve(y_test, y_prob)
            auc = roc_auc_score(y_test, y_prob)
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(fpr, tpr, color="steelblue", linewidth=2,
                    label=f"Best Model (AUC = {auc:.4f})")
            ax.plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1,
                    label="Random Classifier (AUC = 0.5000)")
            ax.set_xlabel("False Positive Rate")
            ax.set_ylabel("True Positive Rate")
            ax.set_title("ROC AUC Curve", fontsize=11)
            ax.legend(loc="lower right", fontsize=9)
            ax.grid(alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)

# ================================================================
# REGRESSION PAGE
# ================================================================
elif page == "Regression":
    st.title("Regression — Predict Delivery Days")
    st.markdown("Enter order details to predict how many days delivery will take.")
    st.markdown("---")

    if "regression" not in models:
        st.error("Regression model not found. Check models/ folder.")
    else:
        col1, col2, col3 = st.columns(3)

        with col1:
            st.markdown("**Payment Details**")
            payment_value        = st.number_input("Payment Value (BRL)", 0.0, 10000.0, 150.0, key="reg1")
            payment_installments = st.slider("Payment Installments", 1, 12, 1, key="reg2")
            total_order_value    = st.number_input("Total Order Value (BRL)", 0.0, 10000.0, 170.0, key="reg3")

        with col2:
            st.markdown("**Order Timing**")
            purchase_month     = st.selectbox("Purchase Month", list(range(1, 13)), key="reg4")
            purchase_hour      = st.slider("Purchase Hour", 0, 23, 10, key="reg5")
            purchase_dayofweek = st.selectbox("Day of Week", [0, 1, 2, 3, 4, 5, 6], key="reg6",
                                               format_func=lambda x: ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"][x])

        with col3:
            st.markdown("**Other Details**")
            purchase_year = st.selectbox("Purchase Year", [2016, 2017, 2018], key="reg7")
            review_score  = st.slider("Review Score", 1, 5, 4, key="reg8")

        st.markdown("---")
        if st.button("Run Prediction", key="reg"):
            drop_cols_reg = ["actual_delivery_days", "delivery_delay", "is_late",
                             "order_id", "customer_id", "product_id", "seller_id",
                             "estimated_delivery_days"]
            X_reg = master.drop(columns=drop_cols_reg, errors="ignore")

            sample = X_reg.iloc[[0]].copy()
            sample["payment_value"]        = payment_value
            sample["payment_installments"] = payment_installments
            sample["total_order_value"]    = total_order_value
            sample["purchase_month"]       = purchase_month
            sample["purchase_hour"]        = purchase_hour
            sample["purchase_dayofweek"]   = purchase_dayofweek
            sample["purchase_year"]        = purchase_year
            sample["review_score"]         = review_score

            pred = models["regression"].predict(sample)[0]

            col1, col2, col3 = st.columns(3)
            col1.metric("Predicted Delivery Days", f"{round(pred, 1)} days")
            col2.metric("Best Case Estimate",  f"{max(1, round(pred - 5, 0))} days")
            col3.metric("Worst Case Estimate", f"{round(pred + 5, 0)} days")

# ================================================================
# CLUSTERING PAGE
# ================================================================
elif page == "Clustering":
    st.title("Clustering — Customer Segment Predictor")
    st.markdown("Enter customer behavior details to identify which segment they belong to.")
    st.markdown("---")

    if "clustering" not in models:
        st.error("Clustering model not found. Check models/ folder.")
    else:
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("**Purchase Behavior**")
            total_orders     = st.slider("Total Orders Placed", 1, 20, 1)
            total_spent      = st.number_input("Total Amount Spent (BRL)", 0.0, 50000.0, 150.0)
            avg_order_value  = st.number_input("Average Order Value (BRL)", 0.0, 10000.0, 150.0)
            avg_installments = st.slider("Average Installments Used", 1, 12, 1)

        with col2:
            st.markdown("**Delivery and Review Experience**")
            avg_review_score   = st.slider("Average Review Score Given", 1.0, 5.0, 4.0, step=0.1)
            avg_delivery_delay = st.slider("Average Delivery Delay (days)", -30, 300, -10)
            avg_delivery_days  = st.slider("Average Delivery Days", 1, 300, 12)

        st.markdown("---")
        if st.button("Find Segment", key="clust"):
            sample = pd.DataFrame([{
                "total_orders"       : total_orders,
                "total_spent"        : total_spent,
                "avg_review_score"   : avg_review_score,
                "avg_delivery_delay" : avg_delivery_delay,
                "avg_delivery_days"  : avg_delivery_days,
                "avg_installments"   : avg_installments,
                "avg_order_value"    : avg_order_value
            }])

            pred = models["clustering"].predict(sample)[0]

            segment_map = {
                0: ("Regular Customer",  "Budget buyer making occasional purchases. Satisfied with service — good review scores and early deliveries.", "info"),
                1: ("Problem Order",     "Extremely late deliveries with very low review scores. Likely a lost or stuck shipment requiring investigation.", "error"),
                2: ("Premium Customer",  "High value customer with the highest spending and most orders. Should be targeted with loyalty programs.", "success")
            }

            label, desc, style = segment_map.get(pred, ("Unknown", "", "info"))

            if style == "error":
                st.error(f"Segment: {label}")
            elif style == "success":
                st.success(f"Segment: {label}")
            else:
                st.info(f"Segment: {label}")

            st.markdown(f"**Description:** {desc}")

            st.markdown("---")
            st.markdown("### Segment Overview")
            seg_data = pd.DataFrame({
                "Segment"         : ["Regular Customer", "Premium Customer", "Problem Order"],
                "Customers"       : ["80,734 (81.4%)", "17,573 (17.7%)", "1,134 (0.9%)"],
                "Avg Spent (BRL)" : ["126.43", "568.12", "247.28"],
                "Avg Review"      : ["4.16", "3.94", "1.96"],
                "Avg Delay (days)": ["-12.55 (early)", "-12.83 (early)", "+237.25 (very late)"]
            })
            st.dataframe(seg_data, use_container_width=True, hide_index=True)

# ================================================================
# NLP PAGE
# ================================================================
elif page == "NLP":
    st.title("NLP — Sentiment and Spam Detection")
    st.markdown("Analyze Portuguese customer review text for sentiment and spam.")
    st.markdown("---")

    if "sentiment" not in models or "spam" not in models:
        st.error("NLP models not found. Check models/ folder.")
    else:
        st.markdown("### Single Review Analysis")
        review_text = st.text_area(
            "Enter a customer review in Portuguese",
            placeholder="Ex: produto otimo entrega rapida recomendo...",
            height=120
        )

        if st.button("Analyze Review", key="nlp"):
            if review_text.strip() == "":
                st.warning("Please enter a review to analyze.")
            else:
                processed = preprocess(review_text)

                sentiment_pred = models["sentiment"].predict([processed])[0]
                spam_pred      = models["spam"].predict([processed])[0]

                col1, col2 = st.columns(2)

                with col1:
                    st.markdown("**Sentiment Result**")
                    if sentiment_pred == "Positive":
                        st.success("Sentiment: POSITIVE")
                    elif sentiment_pred == "Negative":
                        st.error("Sentiment: NEGATIVE")
                    else:
                        st.info("Sentiment: NEUTRAL")

                with col2:
                    st.markdown("**Spam Detection Result**")
                    if spam_pred == 1:
                        st.error("Result: SPAM DETECTED")
                    else:
                        st.success("Result: NOT SPAM — Genuine Review")

                st.markdown("**Processed Text (after cleaning and stopword removal):**")
                st.code(processed if processed.strip() else "No meaningful tokens found after preprocessing.")

        st.markdown("---")
        st.markdown("### Batch Analysis")
        st.markdown("Sample reviews analyzed automatically:")

        if st.button("Run Batch Analysis", key="batch"):
            sample_reviews = [
                "produto otimo entrega rapida recomendo muito bom",
                "pessimo produto chegou quebrado muito ruim nao gostei",
                "normal esperado nada especial produto ok",
                "bom",
                "excelente qualidade perfeito chegou antes prazo",
                "aaaaaaa",
                "horrivel atrasou muito problema entrega cancelado"
            ]

            results = []
            for rev in sample_reviews:
                proc = preprocess(rev)
                sent = models["sentiment"].predict([proc])[0] if proc.strip() else "N/A"
                spam = models["spam"].predict([proc])[0] if proc.strip() else 1
                results.append({
                    "Review"   : rev,
                    "Sentiment": sent,
                    "Spam"     : "Yes" if spam == 1 else "No"
                })

            st.dataframe(pd.DataFrame(results), use_container_width=True, hide_index=True)

# ================================================================
# TIME SERIES PAGE
# ================================================================
elif page == "Time Series":
    st.title("Time Series — Monthly Order Forecast")
    st.markdown("View historical order trends and generate a future forecast using SARIMA.")
    st.markdown("---")

    orders_raw = pd.read_csv("data/processed/orders_cleaned.csv")
    orders_raw["order_purchase_timestamp"] = pd.to_datetime(orders_raw["order_purchase_timestamp"])
    orders_raw["month"] = orders_raw["order_purchase_timestamp"].dt.to_period("M")
    monthly = orders_raw.groupby("month").size().reset_index(name="order_count")
    monthly["month"] = monthly["month"].dt.to_timestamp()
    monthly = monthly.sort_values("month").reset_index(drop=True)
    monthly = monthly.iloc[1:-1].reset_index(drop=True)

    st.markdown("### Historical Monthly Orders")
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(monthly["month"], monthly["order_count"],
            marker="o", color="steelblue", linewidth=2, markersize=4)
    ax.set_title("Monthly Orders — Olist Platform", fontsize=11)
    ax.set_xlabel("Month")
    ax.set_ylabel("Order Count")
    ax.grid(alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    st.pyplot(fig)

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Months", len(monthly))
    col2.metric("Peak Month Orders", f"{monthly['order_count'].max():,}")
    col3.metric("Average Monthly Orders", f"{int(monthly['order_count'].mean()):,}")

    st.markdown("---")
    st.markdown("### Forecast Settings")
    forecast_months = st.slider("Forecast horizon (months)", 3, 12, 6)

    if st.button("Generate Forecast", key="ts"):
        from statsmodels.tsa.statespace.sarimax import SARIMAX

        ts = monthly.set_index("month")["order_count"]
        split = int(len(ts) * 0.8)
        train = ts[:split]
        test  = ts[split:]

        with st.spinner("Training SARIMA model — please wait..."):
            model  = SARIMAX(train, order=(1, 1, 1), seasonal_order=(0, 0, 1, 3))
            result = model.fit(disp=False)
            test_pred     = result.forecast(steps=len(test))
            future_pred   = result.forecast(steps=len(test) + forecast_months)
            forecast_only = future_pred[len(test):]

        last_date    = ts.index[-1]
        future_index = pd.date_range(start=last_date, periods=forecast_months + 1, freq="MS")[1:]

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(train, color="steelblue", marker="o", markersize=3,
                linewidth=2, label="Training Data")
        ax.plot(test, color="seagreen", marker="o", markersize=4,
                linewidth=2, label="Actual Test Data")
        ax.plot(test.index, test_pred.values, color="tomato", marker="o",
                markersize=4, linestyle="--", linewidth=1.5, label="SARIMA Test Prediction")
        ax.plot(future_index, forecast_only.values, color="darkorange", marker="o",
                markersize=4, linestyle="--", linewidth=1.5, label="SARIMA Future Forecast")
        ax.axvline(ts.index[split], color="gray", linestyle="--",
                   linewidth=1, label="Train/Test Split")
        ax.axvline(ts.index[-1], color="black", linestyle="--",
                   linewidth=1, label="Forecast Start")
        ax.set_title(f"SARIMA — {forecast_months} Month Forecast", fontsize=11)
        ax.set_xlabel("Month")
        ax.set_ylabel("Order Count")
        ax.legend(loc="upper left", fontsize=8)
        ax.grid(alpha=0.3)
        plt.xticks(rotation=45)
        plt.tight_layout()
        st.pyplot(fig)

        from sklearn.metrics import mean_absolute_error, mean_squared_error
        mae  = mean_absolute_error(test, test_pred)
        rmse = np.sqrt(mean_squared_error(test, test_pred))

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("MAE (Test)", f"{mae:.0f} orders")
        col2.metric("RMSE (Test)", f"{rmse:.0f} orders")
        col3.metric("Total Forecast Orders", f"{int(forecast_only.sum()):,}")
        col4.metric("Avg Monthly Forecast", f"{int(forecast_only.mean()):,}")

        st.markdown("### Forecast Values")
        forecast_df = pd.DataFrame({
            "Month"           : future_index.strftime("%B %Y"),
            "Predicted Orders": forecast_only.values.round(0).astype(int)
        })
        st.dataframe(forecast_df, use_container_width=True, hide_index=True)