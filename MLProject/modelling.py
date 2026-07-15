"""
Retraining script dipanggil oleh MLflow Project (Kriteria 3 - Workflow CI).
Menggunakan hyperparameter terbaik hasil tuning pada tahap eksperimen
(lihat Membangun_model/modelling_tuning.py) dan MLflow autolog untuk
mencatat parameter, metrik, dan model ke MLflow Tracking (local file store).
"""

import argparse
import os

import mlflow
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

BEST_PARAMS = {"n_estimators": 100, "max_depth": 8, "min_samples_split": 5}


def load_train_test(data_dir: str):
    train_df = pd.read_csv(os.path.join(data_dir, "train.csv"))
    test_df = pd.read_csv(os.path.join(data_dir, "test.csv"))

    X_train = train_df.drop(columns=["Churn"])
    y_train = train_df["Churn"]
    X_test = test_df.drop(columns=["Churn"])
    y_test = test_df["Churn"]

    return X_train, X_test, y_train, y_test


def main(data_dir: str):
    # Nama experiment ditentukan lewat flag `--experiment-name` pada perintah
    # `mlflow run`, bukan di sini, supaya konsisten dengan run yang sudah
    # dibuat MLflow Project sebelum entry point ini dijalankan.
    mlflow.autolog()

    X_train, X_test, y_train, y_test = load_train_test(data_dir)

    with mlflow.start_run():
        model = RandomForestClassifier(random_state=42, **BEST_PARAMS)
        model.fit(X_train, y_train)
        model.score(X_test, y_test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="telco_churn_preprocessing")
    args = parser.parse_args()
    main(args.data_dir)
