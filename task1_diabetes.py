# task1_diabetes.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

def main():
    df = pd.read_csv('diabetes.csv')
    cols_with_zero = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
    for c in cols_with_zero:
        if c in df.columns:
            df[c] = df[c].replace(0, np.nan)
    for c in cols_with_zero:
        if c in df.columns:
            df[c].fillna(df[c].median(), inplace=True)
    if 'Outcome' not in df.columns:
        raise ValueError('diabetes.csv must contain Outcome column')
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train_s, y_train)
    y_pred_lr = lr.predict(X_test_s)
    print('Logistic Regression accuracy:', accuracy_score(y_test, y_pred_lr))
    print(classification_report(y_test, y_pred_lr))
    rf = RandomForestClassifier(n_estimators=100, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    print('Random Forest accuracy:', accuracy_score(y_test, y_pred_rf))
    print(classification_report(y_test, y_pred_rf))
    joblib.dump(lr, 'diabetes_lr.joblib')
    joblib.dump(rf, 'diabetes_rf.joblib')
    joblib.dump(scaler, 'diabetes_scaler.joblib')

if __name__ == '__main__':
    main()
