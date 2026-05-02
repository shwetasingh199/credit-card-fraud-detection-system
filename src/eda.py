import matplotlib.pyplot as plt
import seaborn as sns
import os

# Ensure outputs folder exists
os.makedirs("outputs", exist_ok=True)

def plot_class_distribution(df):
    plt.figure()
    sns.countplot(x='Class', data=df)
    plt.title("Class Distribution (Fraud vs Normal)")
    plt.savefig("outputs/class_distribution.png")
    plt.close()

def plot_amount_distribution(df):
    plt.figure()
    sns.histplot(df['Amount'], bins=50, kde=True)
    plt.title("Transaction Amount Distribution")
    plt.savefig("outputs/amount_distribution.png")
    plt.close()

def correlation_heatmap(df):
    plt.figure(figsize=(12,10))
    sns.heatmap(df.corr(), cmap='coolwarm')
    plt.title("Correlation Heatmap")
    plt.savefig("outputs/correlation_heatmap.png")
    plt.close()