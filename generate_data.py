#!/usr/bin/env python3
"""
Generate a synthetic transactions CSV for demo purposes.
Columns: transaction_id, amount, time_delta, merchant_category, customer_age, is_fraud
"""
import argparse, csv, random
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

def generate(n=5000, out="data/sample_transactions.csv", random_state=42):
    X, y = make_classification(n_samples=n, n_features=5, n_informative=3, 
                               n_redundant=0, n_clusters_per_class=1, weights=[0.98,0.02],
                               flip_y=0.01, random_state=random_state)
    # scale and transform features to represent transaction-like columns
    amount = (np.abs(X[:,0]) * 200).round(2) + 1   # transaction amount
    time_delta = (np.abs(X[:,1]) * 60).astype(int) # minutes since last transaction
    merchant_cat = (np.abs(X[:,2]) * 10).astype(int) % 12
    customer_age = (np.abs(X[:,3]) * 20).astype(int) + 18
    device_score = (np.abs(X[:,4]) * 100).round(2)

    df = pd.DataFrame({
        "transaction_id": [f"T{100000+i}" for i in range(n)],
        "amount": amount,
        "time_delta": time_delta,
        "merchant_category": merchant_cat,
        "customer_age": customer_age,
        "device_score": device_score,
        "is_fraud": y.astype(int)
    })
    df.to_csv(out, index=False)
    print(f"Saved {n} rows to {out}")

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=5000)
    parser.add_argument("--out", type=str, default="data/sample_transactions.csv")
    args = parser.parse_args()
    generate(n=args.n, out=args.out)
