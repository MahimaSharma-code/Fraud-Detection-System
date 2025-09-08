#!/usr/bin/env python3
"""
Train a RandomForest model on the transactions dataset.
Saves model to model.pkl
"""
import argparse, joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

def train(data_path="data/sample_transactions.csv", out="model.pkl"):
    df = pd.read_csv(data_path)
    X = df[["amount","time_delta","merchant_category","customer_age","device_score"]]
    y = df["is_fraud"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced')
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    print(classification_report(y_test, y_pred, digits=4))
    try:
        auc = roc_auc_score(y_test, clf.predict_proba(X_test)[:,1])
        print("AUC:", auc)
    except Exception:
        pass
    joblib.dump(clf, out)
    print("Saved model to", out)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/sample_transactions.csv")
    parser.add_argument("--out", type=str, default="model.pkl")
    args = parser.parse_args()
    train(args.data, args.out)
