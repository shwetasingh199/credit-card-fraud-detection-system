import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load data (use your CSV or Parquet)
df = pd.read_csv("data/raw/creditcard.csv")

# Clean column names
df.columns = df.columns.str.strip()

print(df.head())

# Convert time column
df["TransactionDate"] = pd.to_datetime(
    df["TransactionDate"], format="%M:%S.%f", errors="coerce"
)

# Add fake date (for continuity)
df["TransactionDate"] = df["TransactionDate"].apply(
    lambda x: x.replace(year=2023, month=1, day=1) if pd.notnull(x) else x
)

# Sort by time (VERY IMPORTANT)
df = df.sort_values(by="TransactionDate")

# Reset index
df = df.reset_index(drop=True)

# -----------------------------------
# 📊 EDA 1: Fraud distribution
# -----------------------------------
plt.figure(figsize=(6,4))
sns.countplot(x="IsFraud", data=df)
plt.title("Fraud vs Normal Distribution")
plt.savefig("outputs/fraud_distribution.png")
plt.show()

# -----------------------------------
# 📊 EDA 2: Transactions over time
# -----------------------------------
df["hour"] = df["TransactionDate"].dt.hour

plt.figure(figsize=(8,5))
sns.countplot(x="hour", data=df)
plt.title("Transactions by Hour")
plt.savefig("outputs/transactions_by_hour.png")
plt.show()

# -----------------------------------
# 📊 EDA 3: Fraud over time
# -----------------------------------
fraud_time = df[df["IsFraud"] == 1]

plt.figure(figsize=(8,5))
sns.histplot(fraud_time["hour"], bins=24)
plt.title("Fraud Transactions by Hour")
plt.savefig("outputs/fraud_by_hour.png")
plt.show()

# -----------------------------------
# 🧠 TIME-AWARE SPLIT (80/20)
# -----------------------------------

split_index = int(len(df) * 0.8)

train_df = df.iloc[:split_index]
test_df = df.iloc[split_index:]

print("\n✅ Data Split Done")
print("Train size:", len(train_df))
print("Test size:", len(test_df))

# Verify time order
print("\nTrain last time:", train_df["TransactionDate"].max())
print("Test first time:", test_df["TransactionDate"].min())

# -----------------------------------
# 🎯 Features & Target
# -----------------------------------

X_train = train_df.drop(["IsFraud", "TransactionDate"], axis=1)
y_train = train_df["IsFraud"]

X_test = test_df.drop(["IsFraud", "TransactionDate"], axis=1)
y_test = test_df["IsFraud"]

print("\n✅ Ready for model training (no leakage)")