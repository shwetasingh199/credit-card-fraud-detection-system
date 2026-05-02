import streamlit as st
import pandas as pd
import numpy as np
import joblib
import time
import json
import os

from src.simulate_transactions import generate_transaction

# =========================
# 🔐 USER DATABASE
# =========================
USER_DB = "users.json"


def load_users():
    if not os.path.exists(USER_DB):
        with open(USER_DB, "w") as f:
            f.write("{}")

    try:
        with open(USER_DB, "r") as f:
            data = f.read().strip()
            if not data:
                return {}
            return json.loads(data)
    except:
        return {}


def save_users(users):
    with open(USER_DB, "w") as f:
        json.dump(users, f)


def register_user(username, password):
    users = load_users()

    if username in users:
        return False

    users[username] = {
        "password": password,
        "transactions": []
    }

    save_users(users)
    return True


def validate_user(username, password):
    users = load_users()

    return (
        username in users and
        users[username]["password"] == password
    )

# =========================
# SESSION STATE
# =========================
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

if "user" not in st.session_state:
    st.session_state.user = None

if "is_admin" not in st.session_state:
    st.session_state.is_admin = False
# =========================
# LOAD MODEL
# =========================
model = joblib.load("models/fraud_model.pkl")
scaler = joblib.load("models/scaler.pkl")


# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="Fraud System", layout="wide")

st.title("🏦 Real-Time Fraud Detection System")


# =========================
# AUTH SYSTEM
# =========================
if not st.session_state.logged_in:

    st.title("🔐 Bank Login System")

    option = st.radio("Select", ["Login", "Sign Up"])

    username = st.text_input("Username")
    password = st.text_input("Password", type="password")

    if option == "Sign Up":

        if st.button("Create Account"):
            if register_user(username, password):
                st.success("Account created!")
            else:
                st.error("User already exists")

    else:

        if st.button("Login"):
            if validate_user(username, password):
                st.session_state.logged_in = True
                st.session_state.user = username
                st.success("Login successful")
                st.rerun()
            else:
                st.error("Invalid credentials")

    st.stop()


# =========================
# USER PROFILE
# =========================
st.sidebar.title("👤 Profile")

country = st.sidebar.selectbox(
    "Country",
    ["India", "USA", "UK", "Canada", "Australia", "Other"]
)

st.sidebar.info(f"""
User: {st.session_state.user}
Country: {country}
""")


# =========================
# SIDEBAR CONTROLS
# =========================
st.sidebar.title("⚙️ Controls")

threshold = st.sidebar.slider("Fraud Threshold", 0.0, 1.0, 0.5)

if st.session_state.is_admin:

    mode = st.selectbox(
        "System Mode",
        [
            "Live Monitor",
            "Transaction Analyzer",
            "Risk Analytics",
            "Model Insights",
            "Transaction History",
            "Admin Dashboard"
        ]
    )

else:

    mode = st.selectbox(
        "System Mode",
        [
            "Live Monitor",
            "Transaction Analyzer",
            "Risk Analytics",
            "Model Insights",
            "Transaction History"
        ]
    )

# ==========================================================
# LIVE MONITOR (FIXED)
# ==========================================================
if mode == "Live Monitor":

    st.subheader("📡 Live Fraud Stream")

    if st.button("Start"):

        logs = []
        fraud_count = 0

        placeholder = st.empty()

        for i in range(20):

            df = generate_transaction()

            # =========================
            # ✅ FIX: extract FIRST
            # =========================
            amount = df["Amount"].values[0]

            input_df = df.drop("Class", axis=1)

            # =========================
            # scale amount
            # =========================
            input_df["Amount_Scaled"] = scaler.transform([[amount]])

            # IMPORTANT: drop AFTER using it safely
            input_df = input_df.drop("Amount", axis=1)

            # =========================
            # prediction
            # =========================
            prob = model.predict_proba(input_df)[0][1]
            pred = 1 if prob > threshold else 0

            logs.append({
                "Txn": i + 1,
                "Amount": amount,
                "Risk": round(prob, 3),
                "Status": "FRAUD" if pred else "SAFE"
            })

            if pred:
                fraud_count += 1

            with placeholder.container():

                c1, c2, c3 = st.columns(3)
                c1.metric("Transactions", i + 1)
                c2.metric("Frauds", fraud_count)
                c3.metric("Risk", round(prob, 3))

                st.dataframe(pd.DataFrame(logs))

            time.sleep(0.5)


# ==========================================================
# TRANSACTION ANALYZER
# ==========================================================
elif mode == "Transaction Analyzer":

    st.subheader("💳 Banking Analyzer")

    col1, col2 = st.columns(2)

    with col1:
        amount = st.number_input("Amount", 0.0, value=100.0)
        ttype = st.selectbox("Type", ["Online", "Offline", "ATM", "POS"])
        country = st.selectbox("Country", ["India", "USA", "UK", "Canada"])

    with col2:
        timeofday = st.selectbox("Time", ["Morning", "Afternoon", "Evening", "Night"])
        merchant = st.selectbox("Merchant", ["Grocery", "Electronics", "Travel", "Luxury"])

    # mapping (kept as you had)
    mapping = {
        "Online": 1,
        "Offline": 2,
        "ATM": 3,
        "POS": 4
    }

    if st.button("Analyze"):

        # =========================
        # CREATE INPUT DF
        # =========================
        input_df = pd.DataFrame([{
            "V1": mapping[ttype],
            "V2": hash(country) % 10,
            "V3": hash(timeofday) % 10,
            "V4": hash(merchant) % 10,
        }])

        # =========================
        # ADD REMAINING FEATURES
        # =========================
        for i in range(5, 29):
            input_df[f"V{i}"] = 0

        # =========================
        # SCALE AMOUNT
        # =========================
        input_df["Amount_Scaled"] = scaler.transform([[amount]])

        # =========================
        # PREDICTION
        # =========================
        prob = model.predict_proba(input_df)[0][1]

        st.progress(prob)

        st.subheader("Risk Result")

        if prob > 0.7:
            st.error(f"HIGH RISK {prob:.2f}")
        elif prob > 0.3:
            st.warning(f"MEDIUM RISK {prob:.2f}")
        else:
            st.success(f"SAFE {prob:.2f}")

        # =========================
        # SAVE TRANSACTION
        # =========================
        users = load_users()

        if st.session_state.user not in users:
            users[st.session_state.user] = {"password": "", "transactions": []}

        users[st.session_state.user]["transactions"].append({
            "Amount": amount,
            "Type": ttype,
            "Country": country,
            "Time": timeofday,
            "Merchant": merchant,
            "Risk": round(prob, 3),
            "Status": "FRAUD" if prob > 0.5 else "SAFE"
        })

        save_users(users)

# ==========================================================
# RISK ANALYTICS
# ==========================================================
elif mode == "Risk Analytics":

    st.subheader("📊 Advanced Fintech Risk Intelligence")

    users = load_users()
    history = users.get(st.session_state.user, {}).get("transactions", [])

    df = pd.DataFrame(history)

    if df.empty:
        st.warning("No transaction data available for analytics.")
    else:

        # =========================
        # CLEAN DATA
        # =========================
        df["Risk"] = pd.to_numeric(df["Risk"], errors="coerce")

        # Risk Buckets
        def risk_bucket(x):
            if x > 0.7:
                return "HIGH"
            elif x > 0.3:
                return "MEDIUM"
            return "LOW"

        df["Risk_Level"] = df["Risk"].apply(risk_bucket)

        # =========================
        # KPI SECTION
        # =========================
        st.markdown("### 📌 Key Performance Indicators")

        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Total Transactions", len(df))
        col2.metric("Fraud Cases", len(df[df["Status"] == "FRAUD"]))
        col3.metric("Avg Risk Score", round(df["Risk"].mean(), 3))
        col4.metric("High Risk Txns", len(df[df["Risk_Level"] == "HIGH"]))

        st.markdown("---")

        # =========================
        # RISK DISTRIBUTION
        # =========================
        st.markdown("### 📈 Risk Level Distribution")

        st.bar_chart(df["Risk_Level"].value_counts())

        st.markdown("---")

        # =========================
        # COUNTRY ANALYSIS
        # =========================
        st.markdown("### 🌍 Country-wise Fraud Risk")

        country_risk = df.groupby("Country")["Risk"].mean().sort_values(ascending=False)

        st.bar_chart(country_risk)

        st.markdown("---")

        # =========================
        # MERCHANT ANALYSIS
        # =========================
        st.markdown("### 🏪 Merchant Risk Analysis")

        merchant_risk = df.groupby("Merchant")["Risk"].mean().sort_values(ascending=False)

        st.bar_chart(merchant_risk)

        st.markdown("---")

        # =========================
        # TIME INSIGHT
        # =========================
        st.markdown("### ⏰ Time-based Fraud Pattern")

        time_risk = df.groupby("Time")["Risk"].mean()

        st.bar_chart(time_risk)

        st.markdown("---")

        # =========================
        # INSIGHT SUMMARY (VERY IMPORTANT FOR INTERVIEWS)
        # =========================
        st.markdown("### 🧠 AI Generated Insights")

        high_risk_country = country_risk.idxmax()
        high_risk_merchant = merchant_risk.idxmax()

        st.info(f"""
        🔴 Highest Risk Country: {high_risk_country}  
        🔴 Highest Risk Merchant: {high_risk_merchant}  
        🔴 System Status: {"ALERT MODE" if df["Risk"].mean() > 0.5 else "NORMAL"}
        """)

# ==========================================================
# MODEL INSIGHTS
# ==========================================================
elif mode == "Model Insights":

    st.subheader("🧠 Model Insights")

    imp = model.feature_importances_

    if hasattr(model, "feature_names_in_"):
        features = model.feature_names_in_
    else:
        features = [f"V{i}" for i in range(len(imp))]

    n = min(len(features), len(imp))

    df_imp = pd.DataFrame({
        "Feature": features[:n],
        "Importance": imp[:n]
    }).sort_values("Importance", ascending=False).head(10)

    st.bar_chart(df_imp.set_index("Feature"))
    st.dataframe(df_imp)


# ==========================================================
# TRANSACTION HISTORY
# ==========================================================
elif mode == "Transaction History":

    st.subheader("📜 History")

    users = load_users()
    history = users.get(st.session_state.user, {}).get("transactions", [])

    df = pd.DataFrame(history)

    if df.empty:
        st.info("No transactions yet")
    else:
        st.dataframe(df)

        c1, c2 = st.columns(2)
        c1.metric("Total", len(df))
        c2.metric("Fraud", len(df[df["Status"] == "FRAUD"]))




elif mode == "Admin Dashboard":
    if not st.session_state.is_admin:
        st.error("Access Denied")
        st.stop()
        st.subheader("🛡️ Admin Control Center")

    users = load_users()

    all_users = list(users.keys())

    st.markdown("### 👥 Registered Users")

    st.write(all_users)

    # =========================
    # GLOBAL METRICS
    # =========================

    total_txn = 0
    total_fraud = 0
    all_risks = []

    for u in users:

        txns = users[u].get("transactions", [])

        total_txn += len(txns)

        for t in txns:
            if t.get("Status") == "FRAUD":
                total_fraud += 1

            all_risks.append(float(t.get("Risk", 0)))

    st.markdown("### 📊 Global System Metrics")

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Users", len(all_users))
    col2.metric("Total Transactions", total_txn)
    col3.metric("Total Fraud Cases", total_fraud)

    st.markdown("---")

    # =========================
    # GLOBAL RISK VIEW
    # =========================

    if len(all_risks) > 0:

        st.markdown("### 📈 Global Risk Distribution")

        st.line_chart(all_risks)

        st.metric("Avg System Risk", round(np.mean(all_risks), 3))
        st.metric("Max Risk Spike", round(np.max(all_risks), 3))

    else:
        st.info("No transaction data available yet.")

    st.markdown("---")

    # =========================
    # TOP RISKY USERS
    # =========================

    st.markdown("### 🚨 Top Risky Users")

    user_risk = []

    for u in users:

        txns = users[u].get("transactions", [])

        if len(txns) > 0:

            avg_risk = np.mean([t.get("Risk", 0) for t in txns])

            user_risk.append((u, avg_risk, len(txns)))

    if user_risk:

        df_users = pd.DataFrame(user_risk, columns=["User", "Avg Risk", "Transactions"])

        df_users = df_users.sort_values(by="Avg Risk", ascending=False)

        st.dataframe(df_users)

    else:
        st.info("No users yet.")
        