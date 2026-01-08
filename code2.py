import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report, ConfusionMatrixDisplay
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from xgboost import XGBClassifier
from imblearn.over_sampling import RandomOverSampler

import warnings
warnings.filterwarnings('ignore')

# Load dataset
df = pd.read_csv('Rainfall(1).csv')

# Clean column names
df.rename(str.strip, axis='columns', inplace=True)

# Fill missing values with column mean (numeric only)
for col in df.select_dtypes(include=np.number).columns:
    df[col].fillna(df[col].mean(), inplace=True)

# Encode categorical rainfall column
df.replace({'yes': 1, 'no': 0}, inplace=True)

# Drop unwanted columns
df.drop(['maxtemp', 'mintemp'], axis=1, inplace=True)

# Features and target
X = df.drop(['day', 'rainfall'], axis=1)
y = df['rainfall']

# Train-test split
X_train, X_val, y_train, y_val = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=2
)

# Handle imbalance
ros = RandomOverSampler(sampling_strategy='minority', random_state=22)
X_train, y_train = ros.fit_resample(X_train, y_train)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

# Models
models = {
    "Logistic Regression": LogisticRegression(),
    "XGBoost": XGBClassifier(use_label_encoder=False, eval_metric='logloss'),
    "SVC": SVC(kernel='rbf', probability=True)
}

# Train & evaluate
for name, model in models.items():
    model.fit(X_train, y_train)
    train_preds = model.predict_proba(X_train)[:, 1]
    val_preds = model.predict_proba(X_val)[:, 1]

    print(f"\n{name}")
    print("Training ROC AUC:", roc_auc_score(y_train, train_preds))
    print("Validation ROC AUC:", roc_auc_score(y_val, val_preds))

# Confusion Matrix for best model (SVC here)
ConfusionMatrixDisplay.from_estimator(models["SVC"], X_val, y_val)
plt.show()

# Classification report
print("\nClassification Report (SVC):")
print(classification_report(y_val, models["SVC"].predict(X_val)))