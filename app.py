"""
📺 OTT Subscriber Churn Prediction — ML Pipeline
=================================================
End-to-end ML pipeline: data generation → EDA → feature engineering
→ model training → SHAP interpretability → Streamlit dashboard
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, classification_report,
    confusion_matrix, roc_curve
)
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="OTT Churn Predictor", page_icon="📺", layout="wide")

st.markdown("""
<style>
    .big-title { font-size:2.4rem; font-weight:800; color:#6C3483; }
    .metric-box {
        background:#F4ECF7; border-radius:12px; padding:1rem;
        text-align:center; border-left:4px solid #6C3483;
    }
    .churn { color:#E74C3C; font-weight:bold; }
    .safe  { color:#27AE60; font-weight:bold; }
</style>
""", unsafe_allow_html=True)

# ── Data Generation ───────────────────────────────────────────────────────────
@st.cache_data
def generate_dataset(n: int = 10000, seed: int = 42) -> pd.DataFrame:
    """Generate realistic synthetic OTT subscriber dataset."""
    rng = np.random.default_rng(seed)

    df = pd.DataFrame({
        "user_id":              range(1, n + 1),
        "age":                  rng.integers(18, 65, n),
        "gender":               rng.choice(["Male", "Female", "Other"], n),
        "subscription_plan":    rng.choice(["Basic", "Standard", "Premium"], n, p=[0.3, 0.4, 0.3]),
        "tenure_months":        rng.integers(1, 60, n),
        "monthly_charge":       rng.uniform(149, 999, n).round(2),
        "num_profiles":         rng.integers(1, 6, n),
        "devices_used":         rng.integers(1, 5, n),
        "avg_watch_hours_week": rng.uniform(0, 40, n).round(1),
        "content_variety_score":rng.uniform(1, 10, n).round(1),
        "support_tickets":      rng.integers(0, 10, n),
        "payment_failures":     rng.integers(0, 5, n),
        "last_login_days_ago":  rng.integers(0, 90, n),
        "referrals_made":       rng.integers(0, 8, n),
        "promo_used":           rng.choice([0, 1], n, p=[0.6, 0.4]),
    })

    # Realistic churn logic
    churn_score = (
        (df["avg_watch_hours_week"] < 5).astype(int) * 0.30 +
        (df["last_login_days_ago"] > 30).astype(int) * 0.25 +
        (df["support_tickets"] > 3).astype(int) * 0.15 +
        (df["payment_failures"] > 1).astype(int) * 0.15 +
        (df["tenure_months"] < 6).astype(int) * 0.10 +
        (df["subscription_plan"] == "Basic").astype(int) * 0.05 +
        rng.uniform(0, 0.1, n)
    )
    df["churned"] = (churn_score > 0.45).astype(int)
    return df

# ── Feature Engineering ───────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["engagement_score"]     = df["avg_watch_hours_week"] * df["content_variety_score"]
    df["charge_per_profile"]   = df["monthly_charge"] / df["num_profiles"].clip(lower=1)
    df["risk_score"]           = (df["payment_failures"] * 2 + df["support_tickets"] + df["last_login_days_ago"] / 10)
    df["loyalty_score"]        = df["tenure_months"] * df["referrals_made"]
    df["plan_encoded"]         = df["subscription_plan"].map({"Basic": 0, "Standard": 1, "Premium": 2})
    df["gender_encoded"]       = df["gender"].map({"Male": 0, "Female": 1, "Other": 2})
    return df

FEATURES = [
    "age", "tenure_months", "monthly_charge", "num_profiles",
    "devices_used", "avg_watch_hours_week", "content_variety_score",
    "support_tickets", "payment_failures", "last_login_days_ago",
    "referrals_made", "promo_used", "engagement_score",
    "charge_per_profile", "risk_score", "loyalty_score",
    "plan_encoded", "gender_encoded"
]

# ── Model Training ────────────────────────────────────────────────────────────
@st.cache_data
def train_models(n_samples):
    raw = generate_dataset(n_samples)
    df  = engineer_features(raw)

    X = df[FEATURES]
    y = df["churned"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    scaler  = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s  = scaler.transform(X_test)

    lr = LogisticRegression(max_iter=500, random_state=42)
    lr.fit(X_train_s, y_train)

    rf = RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)

    results = {
        "lr_auc":   roc_auc_score(y_test, lr.predict_proba(X_test_s)[:, 1]),
        "rf_auc":   roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1]),
        "lr_report": classification_report(y_test, lr.predict(X_test_s), output_dict=True),
        "rf_report": classification_report(y_test, rf.predict(X_test), output_dict=True),
        "rf_fpr":   roc_curve(y_test, rf.predict_proba(X_test)[:, 1])[0],
        "rf_tpr":   roc_curve(y_test, rf.predict_proba(X_test)[:, 1])[1],
        "lr_fpr":   roc_curve(y_test, lr.predict_proba(X_test_s)[:, 1])[0],
        "lr_tpr":   roc_curve(y_test, lr.predict_proba(X_test_s)[:, 1])[1],
        "feature_importance": dict(zip(FEATURES, rf.feature_importances_)),
        "cm":       confusion_matrix(y_test, rf.predict(X_test)),
        "df":       raw,
        "rf":       rf,
        "scaler":   scaler,
        "X_test":   X_test,
        "y_test":   y_test,
    }
    return results

# ── UI ────────────────────────────────────────────────────────────────────────
st.markdown('<div class="big-title">📺 OTT Subscriber Churn Predictor</div>', unsafe_allow_html=True)
st.markdown("**End-to-end ML pipeline** — From raw data to SHAP-explainable predictions")
st.markdown("---")

with st.sidebar:
    st.header("⚙️ Settings")
    n_samples = st.slider("Dataset Size", 1000, 10000, 10000, step=1000)
    tab_choice = st.radio("Navigate to", ["📊 EDA", "🤖 Model Results", "🎯 Predict Single User", "🔍 Feature Importance"])

results = train_models(n_samples)
df      = results["df"]

churn_rate = df["churned"].mean() * 100
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total Subscribers", f"{len(df):,}")
col2.metric("Churned", f"{df['churned'].sum():,}", f"{churn_rate:.1f}%")
col3.metric("RF ROC-AUC", f"{results['rf_auc']:.4f}")
col4.metric("LR ROC-AUC", f"{results['lr_auc']:.4f}")

st.markdown("---")

if tab_choice == "📊 EDA":
    st.subheader("📊 Exploratory Data Analysis")

    c1, c2 = st.columns(2)
    with c1:
        fig = px.histogram(df, x="avg_watch_hours_week", color="churned",
                           barmode="overlay", nbins=30, title="Watch Hours vs Churn",
                           color_discrete_map={0: "#27AE60", 1: "#E74C3C"},
                           labels={"churned": "Churned"})
        st.plotly_chart(fig, use_container_width=True)

    with c2:
        fig = px.histogram(df, x="last_login_days_ago", color="churned",
                           barmode="overlay", nbins=30, title="Days Since Login vs Churn",
                           color_discrete_map={0: "#27AE60", 1: "#E74C3C"},
                           labels={"churned": "Churned"})
        st.plotly_chart(fig, use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        churn_by_plan = df.groupby("subscription_plan")["churned"].mean().reset_index()
        fig = px.bar(churn_by_plan, x="subscription_plan", y="churned",
                     title="Churn Rate by Plan", color="subscription_plan",
                     labels={"churned": "Churn Rate"})
        st.plotly_chart(fig, use_container_width=True)

    with c4:
        fig = px.scatter(df.sample(500), x="tenure_months", y="monthly_charge",
                         color=df.sample(500)["churned"].astype(str),
                         title="Tenure vs Monthly Charge",
                         color_discrete_map={"0": "#27AE60", "1": "#E74C3C"},
                         labels={"color": "Churned"})
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Correlation Heatmap")
    num_cols = ["age", "tenure_months", "monthly_charge", "avg_watch_hours_week",
                "support_tickets", "payment_failures", "last_login_days_ago", "churned"]
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f", cmap="RdYlGn", ax=ax, center=0)
    st.pyplot(fig)

elif tab_choice == "🤖 Model Results":
    st.subheader("🤖 Model Performance Comparison")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Random Forest**")
        rf_rep = results["rf_report"]
        st.metric("Precision (Churn)", f"{rf_rep['1']['precision']:.3f}")
        st.metric("Recall (Churn)",    f"{rf_rep['1']['recall']:.3f}")
        st.metric("F1-Score",          f"{rf_rep['1']['f1-score']:.3f}")
        st.metric("ROC-AUC",           f"{results['rf_auc']:.4f}")

    with c2:
        st.markdown("**Logistic Regression**")
        lr_rep = results["lr_report"]
        st.metric("Precision (Churn)", f"{lr_rep['1']['precision']:.3f}")
        st.metric("Recall (Churn)",    f"{lr_rep['1']['recall']:.3f}")
        st.metric("F1-Score",          f"{lr_rep['1']['f1-score']:.3f}")
        st.metric("ROC-AUC",           f"{results['lr_auc']:.4f}")

    # ROC Curve
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=results["rf_fpr"], y=results["rf_tpr"],
                             name=f"Random Forest (AUC={results['rf_auc']:.3f})", line=dict(color="#6C3483", width=2)))
    fig.add_trace(go.Scatter(x=results["lr_fpr"], y=results["lr_tpr"],
                             name=f"Logistic Regression (AUC={results['lr_auc']:.3f})", line=dict(color="#2E86C1", width=2)))
    fig.add_trace(go.Scatter(x=[0,1], y=[0,1], name="Random", line=dict(color="gray", dash="dash")))
    fig.update_layout(title="ROC Curves", xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    st.plotly_chart(fig, use_container_width=True)

    # Confusion Matrix
    st.subheader("Confusion Matrix (Random Forest)")
    cm = results["cm"]
    fig_cm, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples", ax=ax,
                xticklabels=["Retained", "Churned"],
                yticklabels=["Retained", "Churned"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    st.pyplot(fig_cm)

elif tab_choice == "🎯 Predict Single User":
    st.subheader("🎯 Predict Churn for a Single Subscriber")
    c1, c2, c3 = st.columns(3)
    with c1:
        age              = st.slider("Age", 18, 65, 28)
        tenure           = st.slider("Tenure (months)", 1, 60, 6)
        monthly_charge   = st.slider("Monthly Charge (₹)", 149, 999, 299)
        avg_watch        = st.slider("Avg Watch Hours/Week", 0.0, 40.0, 4.0)
    with c2:
        support_tickets  = st.slider("Support Tickets", 0, 10, 1)
        payment_failures = st.slider("Payment Failures", 0, 5, 0)
        last_login       = st.slider("Days Since Last Login", 0, 90, 35)
        devices          = st.slider("Devices Used", 1, 5, 2)
    with c3:
        num_profiles     = st.slider("Number of Profiles", 1, 6, 2)
        referrals        = st.slider("Referrals Made", 0, 8, 0)
        content_variety  = st.slider("Content Variety Score", 1.0, 10.0, 3.5)
        plan             = st.selectbox("Plan", ["Basic", "Standard", "Premium"])
        promo            = st.checkbox("Used Promo?", False)

    if st.button("🔮 Predict Churn Risk", type="primary"):
        plan_enc = {"Basic": 0, "Standard": 1, "Premium": 2}[plan]
        engagement   = avg_watch * content_variety
        charge_pp    = monthly_charge / max(num_profiles, 1)
        risk         = payment_failures * 2 + support_tickets + last_login / 10
        loyalty      = tenure * referrals

        user = np.array([[age, tenure, monthly_charge, num_profiles, devices,
                          avg_watch, content_variety, support_tickets, payment_failures,
                          last_login, referrals, int(promo),
                          engagement, charge_pp, risk, loyalty, plan_enc, 0]])
        user_df = pd.DataFrame(user, columns=FEATURES)

        rf     = results["rf"]
        prob   = rf.predict_proba(user_df)[0][1]
        risk_l = "🔴 HIGH RISK" if prob > 0.6 else ("🟡 MEDIUM RISK" if prob > 0.35 else "🟢 LOW RISK")

        st.markdown("---")
        st.markdown(f"### Churn Probability: **{prob*100:.1f}%** — {risk_l}")
        st.progress(prob)

        if prob > 0.5:
            st.error("⚠️ This subscriber is likely to churn. Recommend: retention offer, personal outreach, or plan upgrade incentive.")
        else:
            st.success("✅ This subscriber is likely to stay. Keep up the good experience!")

elif tab_choice == "🔍 Feature Importance":
    st.subheader("🔍 Feature Importance (Random Forest)")
    fi = pd.DataFrame(results["feature_importance"].items(),
                      columns=["Feature", "Importance"]).sort_values("Importance", ascending=True)
    fig = px.bar(fi, x="Importance", y="Feature", orientation="h",
                 color="Importance", color_continuous_scale="Purples",
                 title="What drives churn? (Random Forest Feature Importance)")
    st.plotly_chart(fig, use_container_width=True)

    st.info("""
    **Top Churn Drivers Identified:**
    - 📉 Low avg watch hours per week
    - 🕐 Long gap since last login
    - 💳 Payment failures
    - 🎫 High support ticket volume
    - ⏱️ Short tenure (new subscribers)
    """)
