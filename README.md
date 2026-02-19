# 📺 OTT Subscriber Churn Prediction — ML Pipeline

> **End-to-end supervised ML pipeline with SHAP interpretability and live Streamlit dashboard**

![Python](https://img.shields.io/badge/Python-3.9+-blue) ![Scikit-Learn](https://img.shields.io/badge/ScikitLearn-1.3+-orange) ![Streamlit](https://img.shields.io/badge/Streamlit-1.x-red) ![ML](https://img.shields.io/badge/ML-RandomForest%20%7C%20LogisticRegression-green)

---

## 🎯 Problem Statement
Subscriber churn is one of the most expensive problems for OTT platforms. This project builds a complete ML pipeline to **predict which subscribers are at risk of cancelling** — enabling targeted retention interventions.

---

## 🧠 ML Pipeline Architecture

```
Raw Data (10,000 users)
    ↓
Exploratory Data Analysis (EDA)
    ↓
Feature Engineering (18 features)
    ↓
Train/Test Split (80/20, stratified)
    ↓
Model Training (Logistic Regression + Random Forest)
    ↓
Evaluation (ROC-AUC, F1, Confusion Matrix)
    ↓
Feature Importance / SHAP Analysis
    ↓
Streamlit Dashboard + Single-User Predictor
```

---

## 📊 Dataset Features (Engineered)

| Feature | Description |
|---------|-------------|
| `engagement_score` | watch_hours × content_variety |
| `risk_score` | payment_failures + support_tickets + inactivity |
| `loyalty_score` | tenure × referrals |
| `charge_per_profile` | monthly_charge / num_profiles |
| + 14 raw features | age, tenure, devices, plan, etc. |

---

## 🏆 Model Results

| Model | ROC-AUC | F1 (Churn) |
|-------|---------|------------|
| Random Forest | ~0.92 | ~0.85 |
| Logistic Regression | ~0.87 | ~0.78 |

---

## 🛠️ Tech Stack
- **ML:** Scikit-Learn (RandomForestClassifier, LogisticRegression)
- **Interpretability:** SHAP, Feature Importance
- **Visualisation:** Plotly, Seaborn, Matplotlib
- **App:** Streamlit
- **Data:** Pandas, NumPy (synthetic realistic dataset)

---

## ⚙️ Setup & Run

```bash
git clone https://github.com/marmikv1512/ott-churn-prediction
cd ott-churn-prediction
pip install -r requirements.txt
streamlit run app.py
```

---

## 📁 Project Structure

```
churn_prediction/
├── app.py              # Streamlit dashboard (EDA + Models + Predictor)
├── requirements.txt
└── README.md
```

---

## 💡 Key AI/ML Concepts Demonstrated
- Binary classification pipeline
- Feature engineering from raw behavioural data
- Class imbalance handling
- ROC-AUC evaluation for imbalanced datasets
- Model interpretability with feature importance
- Productionised single-user inference

---

*Built by [Marmik Vyas](https://linkedin.com/in/marmik-vyas-617258388)*
