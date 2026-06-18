import pandas as pd
import numpy as np
import pickle
import os
import json

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

MODEL_FOLDER = 'models'

os.makedirs(MODEL_FOLDER, exist_ok=True)

ENCODER_PATH = os.path.join(MODEL_FOLDER, 'encoders.pkl')
FEATURE_NAMES_PATH = os.path.join(MODEL_FOLDER, 'feature_names.pkl')
SCALER_PATH = os.path.join(MODEL_FOLDER, 'scaler.pkl')

# --------------------------------------------------------
# TRAINING FUNCTION
# --------------------------------------------------------

def train_models_v2(dataset_path):

    df = pd.read_csv(dataset_path)

    # ---------------- TARGET ------------------
    target_col = 'Impact_Level'

    impact_mapping = {
        'Low': 0,
        'Medium': 1,
        'High': 2,
        'Critical': 3
    }

    encoders = {}

    if set(df[target_col].dropna().unique()).issubset(impact_mapping.keys()):
        df['target_encoded'] = df[target_col].map(impact_mapping)
        encoders['target_mapping'] = {v: k for k, v in impact_mapping.items()}
    else:
        le = LabelEncoder()
        df['target_encoded'] = le.fit_transform(df[target_col].astype(str))
        encoders['target'] = le

    # -------------- FEATURES -----------------

    # drop_cols = ['Sample_ID', 'Notes', 'Impact_Level']
    drop_cols = ['Sample_ID', 'Notes', 'Impact_Level', 'target_encoded']

    X = df.drop(columns=drop_cols, errors='ignore')
    y = df['target_encoded']

    X = X.fillna('Unknown')

    # Encode categorical columns
    X_encoded = X.copy()

    for col in X.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        X_encoded[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le

    # Save feature names
    feature_names = X.columns.tolist()

    with open(FEATURE_NAMES_PATH, 'wb') as f:
        pickle.dump(feature_names, f)

    with open(ENCODER_PATH, 'wb') as f:
        pickle.dump(encoders, f)

    # -------------- SPLIT -----------------

    X_train, X_test, y_train, y_test = train_test_split(
        X_encoded, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    with open(SCALER_PATH, 'wb') as f:
        pickle.dump(scaler, f)

    # ------------- MODELS -----------------

    algorithms = {
        'SVM': SVC(probability=True, kernel='rbf', C=10),
        'KNN': KNeighborsClassifier(n_neighbors=5),
        'Naive Bayes': GaussianNB(),
        'Decision Tree': DecisionTreeClassifier(),
        'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
        'Linear Model': LogisticRegression(max_iter=5000)
    }

    results = []

    for name, model in algorithms.items():

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted')
        rec = recall_score(y_test, y_pred, average='weighted')
        f1 = f1_score(y_test, y_pred, average='weighted')
        cm = confusion_matrix(y_test, y_pred).tolist()

        model_path = os.path.join(MODEL_FOLDER, f"{name.replace(' ', '_')}.pkl")

        with open(model_path, 'wb') as f:
            pickle.dump(model, f)

        results.append({
            'algorithm_name': name,
            'model_path': model_path,
            'accuracy': acc,
            'precision': prec,
            'recall': rec,
            'f1_score': f1,
            'confusion_matrix': json.dumps(cm)
        })

    return results

import random

NOTES_BY_IMPACT = {
    "Low": [
        "Limited impact attack",
        "Early-stage ransomware variant",
        "Low damage reported",
        "Contained quickly",
        "Minor data encryption"
    ],
    "Medium": [
        "Moderate disruption caused",
        "Partial system compromise",
        "Data recovery possible",
        "Targeted campaign",
        "Operational delays reported"
    ],
    "High": [
        "Highly targeted campaign",
        "Large-scale encryption",
        "Focus on data theft",
        "RDP brute force",
        "Email-based delivery",
        "Automated spreading"
    ],
    "Critical": [
        "Supply-chain attacks",
        "Used zero-day exploit",
        "Nation-state suspected",
        "Infrastructure shutdown",
        "Widespread system failure",
        "Colonial Pipeline–style attack"
    ]
}


def load_and_predict(input_data):

    # ---------------- LOAD ARTIFACTS ----------------

    if not os.path.exists(FEATURE_NAMES_PATH):
        return "Model not trained yet."

    with open(FEATURE_NAMES_PATH, 'rb') as f:
        feature_names = pickle.load(f)

    with open(ENCODER_PATH, 'rb') as f:
        encoders = pickle.load(f)

    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)

    model_path = os.path.join(MODEL_FOLDER, 'Random_Forest.pkl')

    if not os.path.exists(model_path):
        return "Model file not found."

    with open(model_path, 'rb') as f:
        model = pickle.load(f)

    # ---------------- BUILD INPUT DF ----------------

    data_dict = {}

    for col in feature_names:
        val = input_data.get(col)

        # If missing or empty → Unknown
        if val is None or str(val).strip() == "":
            val = "Unknown"

        data_dict[col] = val

    df = pd.DataFrame([data_dict])

    # ---------------- FORCE NUMERIC ----------------

    numeric_cols = ["Ransom_Amount_USD", "Year_Discovered"]

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)

    # ---------------- ENCODE CATEGORICAL ------------

    for col, le in encoders.items():

        if col in ["target", "target_mapping"]:
            continue

        if col in df.columns:

            df[col] = df[col].astype(str)

            # Map unseen labels safely
            df[col] = df[col].apply(
                lambda x: x if x in le.classes_ else le.classes_[0]
            )

            df[col] = le.transform(df[col])

    # ---------------- FINAL SAFETY CHECK ------------

    # If ANY object columns remain → crash early with info
    obj_cols = df.select_dtypes(include=["object"]).columns.tolist()

    if obj_cols:
        print("❌ STILL STRING COLUMNS BEFORE SCALING:", obj_cols)
        print(df[obj_cols])
        raise ValueError(f"Non-numeric columns remain: {obj_cols}")

    # ---------------- SCALE -------------------------

    X_scaled = scaler.transform(df)

    # ---------------- PREDICT ----------------------

    pred_idx = model.predict(X_scaled)[0]

    # if "target_mapping" in encoders:
    #     return encoders["target_mapping"].get(pred_idx, "Unknown")

    # else:
    #     le = encoders["target"]
    #     return le.inverse_transform([pred_idx])[0]
    if "target_mapping" in encoders:
        impact = encoders["target_mapping"].get(pred_idx, "Unknown")
    else:
        le = encoders["target"]
        impact = le.inverse_transform([pred_idx])[0]
    notes = random.choice(NOTES_BY_IMPACT.get(impact, ["No remarks available"]))
    return impact, notes

