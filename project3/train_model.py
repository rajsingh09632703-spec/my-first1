
import os
import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# PATHS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR,
    "..",
    "dataset",
    "student_depression_dataset.csv"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

MODEL_PATH = os.path.join(
    MODEL_DIR,
    "depression_model.pkl"
)

os.makedirs(MODEL_DIR, exist_ok=True)

# LOAD DATASET

print("\nLoading dataset...")

df = pd.read_csv("student_depression_dataset.csv")

print("Dataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

# CLEAN COLUMN NAMES

df.columns = df.columns.str.strip()


# Remove unnecessary ID column
if "id" in df.columns:
    df = df.drop(columns=["id"])

# REMOVE DUPLICATES

df = df.drop_duplicates()

print("\nShape after cleaning:", df.shape)

# TARGET

TARGET = "Depression"

if TARGET not in df.columns:
    raise ValueError(
        "Depression column not found in dataset."
    )

# FEATURE ENGINEERING

df["Total_Pressure"] = (
    df["Academic Pressure"]
    + df["Work Pressure"]
)

df["Total_Satisfaction"] = (
    df["Study Satisfaction"]
    + df["Job Satisfaction"]
)

df["Stress_Index"] = (
    df["Academic Pressure"]
    + df["Work Pressure"]
    + df["Financial Stress"]
)

df["Pressure_Satisfaction_Ratio"] = (
    df["Total_Pressure"]
    /
    (df["Total_Satisfaction"] + 1)
)

# FEATURES / TARGET

X = df.drop(columns=[TARGET])

y = df[TARGET]

# IDENTIFY FEATURES

categorical_features = X.select_dtypes(
    include=["object"]
).columns.tolist()

numerical_features = X.select_dtypes(
    exclude=["object"]
).columns.tolist()


print("\nNumerical features:")
print(numerical_features)

print("\nCategorical features:")
print(categorical_features)

# PREPROCESSING

numeric_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ]
)


categorical_pipeline = Pipeline(
    steps=[
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "onehot",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ]
)


preprocessor = ColumnTransformer(
    transformers=[
        (
            "numeric",
            numeric_pipeline,
            numerical_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ]
)

# TRAIN / TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


print("\nTraining data:", X_train.shape)
print("Testing data:", X_test.shape)


# LOGISTIC REGRESSION

lr_model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced"
            )
        )
    ]
)


print("\nTraining Logistic Regression...")

lr_model.fit(
    X_train,
    y_train
)


lr_prediction = lr_model.predict(X_test)

lr_accuracy = accuracy_score(
    y_test,
    lr_prediction
)

lr_f1 = f1_score(
    y_test,
    lr_prediction,
    zero_division=0
)

# RANDOM FOREST

rf_model = Pipeline(
    steps=[
        (
            "preprocessor",
            preprocessor
        ),
        (
            "classifier",
            RandomForestClassifier(
                n_estimators=400,
                max_depth=15,
                min_samples_split=5,
                min_samples_leaf=2,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            )
        )
    ]
)


print("\nTraining Random Forest...")

rf_model.fit(
    X_train,
    y_train
)


rf_prediction = rf_model.predict(X_test)

rf_accuracy = accuracy_score(
    y_test,
    rf_prediction
)

rf_precision = precision_score(
    y_test,
    rf_prediction,
    zero_division=0
)

rf_recall = recall_score(
    y_test,
    rf_prediction,
    zero_division=0
)

rf_f1 = f1_score(
    y_test,
    rf_prediction,
    zero_division=0
)

# MODEL COMPARISON

print("\n====================================")
print("MODEL COMPARISON")
print("====================================")

print(
    f"Logistic Regression Accuracy: "
    f"{lr_accuracy:.4f}"
)

print(
    f"Logistic Regression F1: "
    f"{lr_f1:.4f}"
)

print(
    f"Random Forest Accuracy: "
    f"{rf_accuracy:.4f}"
)

print(
    f"Random Forest Precision: "
    f"{rf_precision:.4f}"
)

print(
    f"Random Forest Recall: "
    f"{rf_recall:.4f}"
)

print(
    f"Random Forest F1: "
    f"{rf_f1:.4f}"
)

# SELECT BEST MODEL

if rf_f1 >= lr_f1:

    best_model = rf_model

    print("\nBest Model: Random Forest")

else:

    best_model = lr_model

    print("\nBest Model: Logistic Regression")

# CLASSIFICATION REPORT

best_prediction = best_model.predict(
    X_test
)

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        best_prediction,
        zero_division=0
    )
)

# SAVE MODEL

joblib.dump(
    best_model,
    MODEL_PATH
)

print("\n====================================")
print("MODEL SAVED SUCCESSFULLY")
print("====================================")

print(
    "Model path:",
    MODEL_PATH
)

