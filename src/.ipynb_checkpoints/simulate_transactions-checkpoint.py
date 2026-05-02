import numpy as np
import pandas as pd

def generate_transaction():
    transaction = {}

    # Generate V1–V28 (random but realistic distribution)
    for i in range(1, 29):
        transaction[f"V{i}"] = np.random.normal(0, 1)

    # Amount logic
    if np.random.rand() < 0.02:
        # Fraud (rare, high value)
        amount = np.random.uniform(2000, 5000)
        label = 1
    else:
        # Normal
        amount = np.random.uniform(1, 1000)
        label = 0

    transaction["Amount"] = amount
    transaction["Class"] = label

    return pd.DataFrame([transaction])