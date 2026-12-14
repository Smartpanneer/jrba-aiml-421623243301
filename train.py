
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from prep import load_raw, clean_customers


# --------------------------------
# 1. Feature and target definitions
# --------------------------------

NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m"
]

CATEGORICAL = [
    "plan",
    "payment_mode"
]

FEATURES = NUMERIC + CATEGORICAL

TARGET = "churned"


# --------------------------------
# 2. Split the dataset
# --------------------------------

def split_data(df, features=FEATURES):

    X = df[features]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )

    return X_train, X_test, y_train, y_test


# --------------------------------
# 3. Build preprocessing pipeline
# --------------------------------

def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric),
        ("categorical", categorical_pipeline, categorical)
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipeline


# --------------------------------
# 4. Evaluate model
# --------------------------------

def evaluate(pipe, X_test, y_test):

    y_pred = pipe.predict(X_test)

    results = {
        "accuracy": round(accuracy_score(y_test, y_pred), 3),
        "precision": round(
            precision_score(y_test, y_pred, zero_division=0), 3
        ),
        "recall": round(
            recall_score(y_test, y_pred, zero_division=0), 3
        ),
        "f1": round(
            f1_score(y_test, y_pred, zero_division=0), 3
        ),
        "confusion": confusion_matrix(
            y_test, y_pred, labels=[0, 1]
        ).tolist()
    }

    return results


# --------------------------------
# 5. Group fairness report
# --------------------------------

def group_report(y_true, y_pred, groups):

    data = pd.DataFrame({
        "actual": np.asarray(y_true),
        "predicted": np.asarray(y_pred),
        "group": np.asarray(groups)
    })

    rows = []

    for group_name, group_data in data.groupby("group", sort=True):

        actual = group_data["actual"]
        predicted = group_data["predicted"]

        actual_churners = int((actual == 1).sum())

        if actual_churners == 0:
            group_recall = 0.0
        else:
            group_recall = recall_score(
                actual,
                predicted,
                zero_division=0
            )

        rows.append({
            "group": group_name,
            "customers": len(group_data),
            "actual_churn_pct": round(actual.mean() * 100, 1),
            "predicted_churn_pct": round(predicted.mean() * 100, 1),
            "recall": round(group_recall, 3)
        })

    report = pd.DataFrame(rows).set_index("group")

    return report[
        [
            "customers",
            "actual_churn_pct",
            "predicted_churn_pct",
            "recall"
        ]
    ]


# --------------------------------
# 6. Main function
# --------------------------------

def main():

    # Load and clean using Task 1 functions
    raw = load_raw("data/customers.csv")
    df = clean_customers(raw)

    # Split data
    X_train, X_test, y_train, y_test = split_data(df)

    print("Cleaned dataset shape:", df.shape)
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Churners in test set:", int(y_test.sum()))

    # Four required models
    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),

        "logistic": LogisticRegression(max_iter=1000),

        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        )
    }

    all_results = {}
    fitted_pipelines = {}

    # Train and evaluate all four models
    for name, model in models.items():

        pipe = build_pipeline(model)

        pipe.fit(X_train, y_train)

        results = evaluate(pipe, X_test, y_test)

        all_results[name] = results
        fitted_pipelines[name] = pipe

        print(f"\n{name}: {results}")

    # --------------------------------
    # 7. Cross-validation
    # --------------------------------

    balanced_pipeline = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    cv_scores = cross_val_score(
        balanced_pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring="f1"
    )

    cv_mean = cv_scores.mean()
    cv_std = cv_scores.std()

    print(
        f"\nBalanced Logistic CV F1: "
        f"{cv_mean:.3f} ± {cv_std:.3f}"
    )

    # --------------------------------
    # 8. Leakage experiment
    # --------------------------------

    leakage_categorical = CATEGORICAL + ["final_bill_raised"]

    leakage_features = NUMERIC + leakage_categorical

    X_train_leak = df.loc[X_train.index, leakage_features]
    X_test_leak = df.loc[X_test.index, leakage_features]

    leakage_pipeline = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=leakage_categorical
    )

    leakage_pipeline.fit(X_train_leak, y_train)

    leakage_results = evaluate(
        leakage_pipeline,
        X_test_leak,
        y_test
    )

    all_results["leakage"] = leakage_results

    print("\nLeakage run:", leakage_results)

    # --------------------------------
    # 9. Group fairness report
    # --------------------------------

    balanced_model = fitted_pipelines["logistic_balanced"]

    balanced_predictions = balanced_model.predict(X_test)

    groups = df.loc[X_test.index, "area_type"]

    fairness_report = group_report(
        y_test,
        balanced_predictions,
        groups
    )

    print("\nGroup fairness report:")
    print(fairness_report)

    # --------------------------------
    # 10. Save all five model results
    # --------------------------------

    Path("out").mkdir(exist_ok=True)

    with open("out/metrics.json", "w", encoding="utf-8") as file:
        json.dump(all_results, file, indent=4)

    print("\nResults saved to out/metrics.json")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
