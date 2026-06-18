import pandas as pd
import numpy as np
import pickle
import os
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

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
import json

MODEL_FOLDER = 'models'
ENCODER_PATH = os.path.join(MODEL_FOLDER, 'encoders.pkl')
FEATURE_NAMES_PATH = os.path.join(MODEL_FOLDER, 'feature_names.pkl')
SCALER_PATH = os.path.join(MODEL_FOLDER, 'scaler.pkl')

def train_models_v2(dataset_path):
    df = pd.read_csv(dataset_path)
    
    # --- Feature Engineering ---
    
    # 1. Target Mapping (Ordinal)
    # Using explicit mapping to preserve order which helps some models
    target_col = 'Impact_Level'
    impact_mapping = {'Low': 0, 'Medium': 1, 'High': 2, 'Critical': 3}
    
    # Check if target values match mapping, else fallback to LabelEncoder
    unique_targets = df[target_col].unique()
    use_custom_mapping = all([t in impact_mapping for t in unique_targets if pd.notna(t)])
    
    encoders = {}
    
    if use_custom_mapping:
        df['target_encoded'] = df[target_col].map(impact_mapping)
        # Store reverse mapping for prediction
        encoders['target_mapping'] = {v: k for k, v in impact_mapping.items()}
    else:
        le = LabelEncoder()
        df['target_encoded'] = le.fit_transform(df[target_col].astype(str))
        encoders['target'] = le
    
    # 2. Feature Selection
    # Including Malware_Name as it might be highly predictive
    # dropping Sample_ID (unique), Notes (text), Impact_Level (target)
    drop_cols = ['Sample_ID', 'Notes', 'Impact_Level']
    
    X = df.drop(columns=drop_cols, errors='ignore')
    y = df['target_encoded']
    
    # Handle missing
    X = X.fillna('Unknown')
    
    # 3. Encoding Features
    # We will use LabelEncoding for all categorical features to keep dimensionality manageable
    # and consistent with the previous approach, but we included Malware_Name now.
    
    X_encoded = X.copy()
    
    for col in X.select_dtypes(include=['object']).columns:
        le = LabelEncoder()
        # Fit on all data as string
        X_encoded[col] = le.fit_transform(X[col].astype(str))
        encoders[col] = le
        
    # Save Metadata
    feature_names = X.columns.tolist()
    with open(FEATURE_NAMES_PATH, 'wb') as f:
        pickle.dump(feature_names, f)
        
    with open(ENCODER_PATH, 'wb') as f:
        pickle.dump(encoders, f)
        
    # 4. Splitting and Scaling
    X_train, X_test, y_train, y_test = train_test_split(X_encoded, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    with open(SCALER_PATH, 'wb') as f:
        pickle.dump(scaler, f)

    # 5. Model Configuration (Tuned)
    algorithms = {
        'SVM': SVC(probability=True, kernel='rbf', C=10, gamma='scale'),
        'KNN': KNeighborsClassifier(n_neighbors=5, weights='distance'),
        'Naive Bayes': GaussianNB(), # Gaussian is simple, usually lower accuracy on complex data
        'Decision Tree': DecisionTreeClassifier(criterion='entropy', max_depth=None),
        'Random Forest': RandomForestClassifier(n_estimators=200, criterion='entropy', random_state=42),
        'Linear Model': LogisticRegression(max_iter=5000, solver='lbfgs', multi_class='multinomial')
    }
    
    results = []
    
    for name, model in algorithms.items():
        # Train
        model.fit(X_train, y_train)
        
        # Train Accuracy (metrics to verify overfitting)
        # train_pred = model.predict(X_train)
        # train_acc = accuracy_score(y_train, train_pred)
        
        # Test Accuracy
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        cm = confusion_matrix(y_test, y_pred).tolist()
        
        # Save Model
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

def load_and_predict(input_data):
    # Check artifacts
    if not (os.path.exists(FEATURE_NAMES_PATH) and os.path.exists(ENCODER_PATH) and os.path.exists(SCALER_PATH)):
        return "Model not trained yet."
        
    with open(FEATURE_NAMES_PATH, 'rb') as f:
        feature_names = pickle.load(f)
    with open(ENCODER_PATH, 'rb') as f:
        encoders = pickle.load(f)
    with open(SCALER_PATH, 'rb') as f:
        scaler = pickle.load(f)
        
    # Load optimal model (Random Forest is usually robust)
    model_path = os.path.join(MODEL_FOLDER, 'Random_Forest.pkl')
    if not os.path.exists(model_path):
        return "Model file not found."
        
    with open(model_path, 'rb') as f:
        model = pickle.load(f)
        
    # Create DataFrame from input
    # Ensure keys match expected feature names
    data_dict = {}
    for col in feature_names:
        data_dict[col] = input_data.get(col, 'Unknown')
        
    df = pd.DataFrame([data_dict])
    
    # Encode
    for col, le in encoders.items():
        if col in ['target', 'target_mapping']: continue
        if col in df.columns:
            # Handle unknown labels
            df[col] = df[col].astype(str)
            # Map valid labels, else assign '0' or most common (classes_[0])
            # A safe way is to map to a known class or handle exception
            # Here we map to classes_[0] if unknown
            df[col] = df[col].apply(lambda x: x if x in le.classes_ else le.classes_[0])
            df[col] = le.transform(df[col])
            
    # Scale
    X_scaled = scaler.transform(df)
    
    # Predict
    pred_idx = model.predict(X_scaled)[0]
    
    # Decode Target
    if 'target_mapping' in encoders:
        # Reverse mapping
        mapping = encoders['target_mapping']
        pred_label = mapping.get(pred_idx, "Unknown")
    else:
        le = encoders['target']
        pred_label = le.inverse_transform([pred_idx])[0]
    
    return pred_label
