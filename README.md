# 💳 Credit Card Fraud Detection System

A real-time **Machine Learning-based Fraud Detection System** built with Python and Streamlit.  
This project simulates banking transactions, detects fraudulent activity, and provides a fintech-style analytics dashboard with authentication, live monitoring, and risk analysis.

---

## 🚀 Project Overview

Credit card fraud is one of the biggest challenges in digital banking.  
This system uses **Machine Learning classification techniques** to detect fraudulent transactions in real-time using imbalanced financial data.

It provides:
- Live fraud detection
- User login system
- Transaction analyzer
- Risk analytics dashboard
- Admin monitoring panel

---

## 🧠 Problem Statement

Financial institutions face huge losses due to fraudulent transactions.  
The dataset is highly imbalanced, making detection difficult.

This project aims to:
- Detect fraud accurately
- Reduce false positives
- Simulate real banking systems
- Provide real-time insights

---

## ⚙️ Tech Stack

- Python 🐍
- Pandas & NumPy
- Scikit-learn 🤖
- Streamlit 🎯
- Matplotlib / Seaborn 📊
- Joblib

---

## 📊 Dataset

- Source: Kaggle Credit Card Fraud Dataset
- Features:
  - V1–V28 (PCA transformed features)
  - Amount
  - Time
  - Class (0 = Normal, 1 = Fraud)

---

## 🏗️ System Architecture

```
Transaction Input → Preprocessing → Feature Engineering → ML Model → Fraud Prediction → Dashboard UI
```

---

## 🎯 Features

### 🔐 Authentication System
- User signup/login
- Session-based access
- Admin role support

### 💳 Transaction Analyzer
- User-friendly banking inputs
- Risk scoring system
- Fraud prediction in real-time

### 📡 Live Fraud Monitoring
- Simulated transaction stream
- Real-time fraud alerts
- Dynamic dashboard updates

### 📊 Risk Analytics
- Country-wise risk analysis
- Merchant risk patterns
- Time-based fraud trends

### 🧠 Model Insights
- Feature importance visualization
- Model explainability

### 📜 Transaction History
- User-specific logs
- Fraud tracking

### 🛡️ Admin Dashboard
- View all users
- Global fraud statistics
- System-wide risk monitoring

---

## 🖼️ Screenshots

### 🔹 Login Page
![Login Page](images/login.png)

### 🔹 Dashboard Overview
![fraud_detection_ui](images/fraud_detection_ui.png)

### 🔹 Transaction Analyzer
![Analyzer](images/transaction_analyzer.png)

### 🔹 Risk Analytics
![Risk Analytics](images/risk_analytics.png)

### 🔹 risk_level_distribution
![risk_level_distribution](images/risk_level_distribution.png)

### 🔹 countrywise_rIsk
![countrywise_rIsk](images/countrywise_rIsk.png)

### 🔹 merchant_risk
![merchant_risk](images/merchant_risk.png)

### 🔹 time_based_fraud
![time_based_fraud](images/time_based_fraud.png)

### 🔹 model_insights
![model_insights](images/model_insights.png)

### 🔹 transaction_history
![transaction_history](images/transaction_history.png)

---

## 📈 Model Performance

- Algorithm: Random Forest / Logistic Regression
- Metric Focus:
  - Precision (Fraud detection accuracy)
  - Recall (Fraud capture rate)
  - F1 Score

---

## ⚡ How to Run Project

### 1️⃣ Clone Repository
```bash
git clone https://github.com/shwetasingh199/credit-card-fraud-detection-system
cd credit-card-fraud-detection-system
```

### 2️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 3️⃣ Run Streamlit App
```bash
streamlit run app.py
```

---

## 📂 Project Structure

```
Credit-Card-Fraud-Detection/
│
├── app.py
├── main.py
├── requirements.txt
├── users.json
│
├── models/
├── src/
├── data/
├── outputs/
├── images/
└── README.md
```

---

## 🧪 Future Improvements

- Deep Learning model (LSTM for fraud patterns)
- Real-time Kafka streaming
- Docker deployment
- Cloud deployment (AWS/GCP)
- Advanced SHAP explainability

---

## 👨‍💻 Author

- Developed by: SHWETA SINGH 
- Domain: Data Science / Machine Learning / AI  / ML

---

## ⭐ Project Impact

✔ Internship-ready ML project  
✔ Real-world banking simulation  
✔ Strong portfolio project for Data Science roles  
✔ Demonstrates end-to-end ML pipeline  

---

## 📌 Note

This project is built using **public dataset simulation** and does not interact with real banking systems.