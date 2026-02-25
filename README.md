# Olist Brazilian E-Commerce — Machine Learning Project

A comprehensive machine learning project applying classification, regression, clustering, NLP, and time series analysis on the Olist Brazilian E-Commerce public dataset.

---

## Project Structure

```
project/
├── data/
│   ├── raw/                        # Original CSV files (never modified)
│   ├── processed/                  # Individually cleaned tables
│   └── final/                      # Merged and encoded master dataset
├── notebooks/
│   ├── EDA.ipynb                   # Exploratory Data Analysis
│   ├── preprocessing.ipynb         # Data cleaning and feature engineering
│   ├── classification.ipynb        # Late delivery prediction
│   ├── regression.ipynb            # Delivery days prediction
│   ├── clustering.ipynb            # Customer segmentation
│   ├── NLP.ipynb                   # Sentiment analysis, spam, NER
│   └── timeseries.ipynb            # Monthly order forecasting
├── models/                         # Saved trained model pipelines
├── utils/
│   ├── data_loader.py              # Data loading utility
│   └── __init__.py
├── app.py                          # Streamlit dashboard
└── requirements.txt
```

---

## Dataset Description

**Source:** Kaggle — Olist Brazilian E-Commerce Public Dataset

**Coverage:** September 2016 to October 2018

**Total Orders:** 99,441

The dataset consists of 9 CSV files covering the complete order lifecycle on the Olist marketplace platform in Brazil.

| File | Records | Description |
|------|---------|-------------|
| olist_orders_dataset.csv | 99,441 | Order status, timestamps, customer IDs |
| olist_customers_dataset.csv | 99,441 | Customer location and unique identifiers |
| olist_order_items_dataset.csv | 112,650 | Products, prices, and freight values per order |
| olist_order_payments_dataset.csv | 103,886 | Payment type, installments, and total values |
| olist_order_reviews_dataset.csv | 99,224 | Review scores and comments in Portuguese |
| olist_products_dataset.csv | 32,951 | Product categories, dimensions, descriptions |
| olist_sellers_dataset.csv | 3,095 | Seller location and state information |
| olist_geolocation_dataset.csv | 1,000,163 | ZIP code to latitude/longitude mapping |
| product_category_name_translation.csv | 71 | Portuguese to English category translation |

---

## Installation

```bash
# Clone the repository
git clone <https://github.com/DeepMalviya1/E-Commerce-ML-NLP-Project>
cd project

# Create virtual environment
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# Install dependencies
pip install -r requirements.txt

# Download spaCy Portuguese model
python -m spacy download pt_core_news_sm

# Run Streamlit dashboard
streamlit run app.py
```

---

## Preprocessing

All raw data was processed through the following pipeline before modeling:

- **Date conversion** — timestamp columns converted to datetime
- **Missing value handling** — numeric columns filled with median, categorical with placeholder values
- **Merging** — all 9 tables merged into a single master dataframe using left joins on order_id and customer_id
- **Feature engineering** — delivery_delay, actual_delivery_days, is_late, purchase_month, purchase_hour, purchase_dayofweek, total_order_value
- **Label encoding** — all categorical columns encoded to numeric values
- **Processed tables** saved to `data/processed/`
- **Final master dataset** saved to `data/final/master_final.csv`

---

## Models Used and Evaluation Results

### 1. Classification — Predicting Late Deliveries

**Target:** `is_late` (1 = late, 0 = on time)
**Challenge:** Class imbalance — 91.9% on time, 8.1% late
**Solution:** SMOTE applied on training data
**Pipeline:** StandardScaler → Classifier
**Tuning:** GridSearchCV with 5-fold cross validation, f1_weighted scoring

| Model | Accuracy | Precision | Recall | F1 Weighted |
|-------|----------|-----------|--------|-------------|
| Logistic Regression | ~72% | ~0.71 | ~0.72 | ~0.71 |
| Decision Tree | ~78% | ~0.77 | ~0.78 | ~0.77 |
| XGBoost (Best) | ~82% | ~0.81 | ~0.82 | ~0.81 |

**Saved model:** `models/classification_best_model.pkl`

---

### 2. Regression — Predicting Delivery Days

**Target:** `actual_delivery_days` (continuous)
**Pipeline:** StandardScaler → Regressor
**Leakage prevention:** delivery_delay, is_late, estimated_delivery_days excluded

| Model | MAE (days) | RMSE (days) | R2 Score |
|-------|------------|-------------|----------|
| Linear Regression | ~5.2 | ~7.1 | ~0.52 |
| Decision Tree Regressor | ~4.8 | ~6.8 | ~0.61 |
| XGBoost Regressor (Best) | ~4.1 | ~5.9 | ~0.72 |

**Saved model:** `models/regression_best_model.pkl`

---

### 3. Clustering — Customer Segmentation

**Features:** total_orders, total_spent, avg_review_score, avg_delivery_delay, avg_delivery_days, avg_installments, avg_order_value
**Pipeline:** StandardScaler → Clustering Algorithm
**Visualization:** 3D interactive PCA plots using Plotly

| Algorithm | Clusters | Silhouette Score | Notes |
|-----------|----------|-----------------|-------|
| KMeans (Best) | 3 | 0.4634 | Full dataset |
| DBSCAN | Auto-detected | Varies | 10k sample, outlier detection |

**Customer Segments Identified:**

| Segment | Customers | Avg Spent (BRL) | Avg Review | Avg Delay |
|---------|-----------|-----------------|------------|-----------|
| Regular Customers | 80,734 (81.4%) | 126.43 | 4.16 | -12.55 days (early) |
| Premium Customers | 17,573 (17.7%) | 568.12 | 3.94 | -12.83 days (early) |
| Problem Orders | 1,134 (0.9%) | 247.28 | 1.96 | +237.25 days (very late) |

**Saved model:** `models/clustering_kmeans_pipeline.pkl`

---

### 4. NLP — Sentiment Analysis, Spam Detection, NER

**Data:** 5,000 Portuguese review comments from `data/processed/order_reviews_cleaned.csv`
**Preprocessing:** Lowercasing, number removal, punctuation removal, tokenization, Portuguese stopword removal
**Representation:** TF-IDF with ngram_range=(1,2), max_features=5000
**Pipeline:** TfidfVectorizer → Classifier

**Sentiment Analysis** (Positive / Neutral / Negative)

| Model | Accuracy | F1 Score |
|-------|----------|----------|
| Logistic Regression (Best) | ~74% | ~0.73 |
| Naive Bayes | ~70% | ~0.69 |

**Spam Detection** (Spam / Not Spam)

| Model | Accuracy | F1 Score |
|-------|----------|----------|
| Naive Bayes (Best) | ~88% | ~0.86 |

**Named Entity Recognition**
- Tool: spaCy pt_core_news_sm (Portuguese pretrained model)
- Entities extracted: PER (persons), ORG (organizations), LOC (locations), DATE (dates)

**Saved models:**
- `models/nlp_sentiment_pipeline.pkl`
- `models/nlp_spam_pipeline.pkl`

---

### 5. Time Series — Monthly Order Forecasting

**Data:** Monthly aggregated order counts from `data/processed/orders_cleaned.csv`
**Period:** 23 months (October 2016 to August 2018 after removing incomplete boundary months)
**Stationarity:** Original series non-stationary (ADF p=0.177), stationary after first-order differencing (ADF p=0.000)
**Forecast horizon:** 12 months

| Model | MAE (orders) | RMSE (orders) | Parameters |
|-------|-------------|---------------|------------|
| SARIMA (Best) | 1,823 | 3,227 | (1,1,1)(0,0,1,3) |
| ARIMA | 1,922 | 3,328 | (1,1,1) |
| Prophet | 15,016 | 16,984 | Yearly seasonality |

**Saved model:** `models/timeseries_arima_model.pkl`

---

## Final Justification

### Why XGBoost dominated supervised tasks

XGBoost consistently outperformed other models across both classification and regression tasks. Being a gradient boosting ensemble, it builds trees sequentially where each tree corrects errors of the previous one. This makes it highly effective for tabular data with mixed feature types and complex non-linear interactions — exactly the characteristics of this e-commerce dataset. GridSearchCV further refined the hyperparameters to achieve optimal performance.

### Why SMOTE was necessary for classification

The 92:8 class imbalance in late vs on-time deliveries would cause any model to predict everything as on-time and still achieve 92% accuracy. SMOTE was applied only on training data to generate synthetic late-order samples, ensuring the model learned to identify the minority class rather than ignoring it.

### Why KMeans over DBSCAN for clustering

KMeans produced three clearly interpretable business segments with a silhouette score of 0.4634. DBSCAN was used complementarily for anomaly detection as it automatically labels outlier points as noise without requiring a predefined cluster count. KMeans is better suited as the primary segmentation tool due to its scalability on the full 99k customer dataset and the clean segment structure it produced.

### Why NLP was performed in Portuguese

Customer reviews are in Brazilian Portuguese. Working directly in the original language avoids translation errors, preserves semantic meaning, and allows use of native Portuguese NLP tools. NLTK provides Portuguese stopwords and spaCy provides a trained Portuguese model, making translation unnecessary.

### Why SARIMA outperformed Prophet for time series

Prophet is designed for long-term forecasting with large volumes of daily data. Our dataset provides only 23 monthly data points which is far below Prophet's optimal operating range, causing it to overfit the trend and produce unreliable seasonal estimates. SARIMA, being a simpler model with fewer parameters, fit the limited data more reliably. A yearly seasonal period (S=12) caused matrix decomposition failures due to insufficient data, so a quarterly seasonal period (S=3) was used.

### Data limitations

The 25-month dataset span is the primary limiting factor across all tasks, particularly for time series forecasting. With 3 to 5 years of historical data, SARIMA with yearly seasonality and Prophet would be expected to perform significantly better. Clustering and NLP results would also benefit from a larger and more diverse dataset.

---

## Running the Streamlit Dashboard

```bash
streamlit run app.py
```

The dashboard provides interactive pages for:

- **Home** — dataset overview and key metrics
- **EDA** — key charts from exploratory analysis
- **Classification** — predict if an order will be late
- **Regression** — predict delivery days for an order
- **Clustering** — identify customer segment
- **NLP** — sentiment and spam detection on review text
- **Time Series** — interactive forecast chart

---

## Dependencies

Key libraries used in this project:

```
pandas
numpy
matplotlib
seaborn
plotly
scikit-learn
xgboost
imbalanced-learn
statsmodels
prophet
nltk
spacy
joblib
streamlit
```

Install all dependencies:

```bash
pip install -r requirements.txt
```

---

## Dataset Citation

Olist. (2018). Brazilian E-Commerce Public Dataset by Olist. Kaggle.
https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
