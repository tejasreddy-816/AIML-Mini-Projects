# task4_titanic_supervised.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib

def main():
    df = pd.read_csv('titanic_cleaned.csv')
    if 'Survived' not in df.columns:
        raise ValueError('titanic_cleaned.csv must contain Survived column')
    X = df.drop('Survived', axis=1)
    y = df['Survived']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train_s, y_train)
    ypred_lr = lr.predict(X_test_s)
    print('Logistic Regression accuracy:', accuracy_score(y_test, ypred_lr))
    print(classification_report(y_test, ypred_lr))
    dt = DecisionTreeClassifier(random_state=42)
    dt.fit(X_train, y_train)
    ypred_dt = dt.predict(X_test)
    print('Decision Tree accuracy:', accuracy_score(y_test, ypred_dt))
    print(classification_report(y_test, ypred_dt))
    joblib.dump(lr, 'titanic_logreg.joblib')
    joblib.dump(dt, 'titanic_dt.joblib')
    joblib.dump(scaler, 'titanic_scaler.joblib')

if __name__ == '__main__':
    main()
