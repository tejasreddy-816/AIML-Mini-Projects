# task2_advertising.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt

def main():
    ad = pd.read_csv('advertising.csv')
    if 'Advertising' in ad.columns and 'Sales' in ad.columns:
        X = ad[['Advertising']]
    elif 'TV' in ad.columns and 'Sales' in ad.columns:
        X = ad[['TV']]
    else:
        # fallback: use first numeric column except Sales
        cols = [c for c in ad.columns if c!='Sales' and pd.api.types.is_numeric_dtype(ad[c])]
        X = ad[[cols[0]]] if cols else ad.drop('Sales', axis=1)
    y = ad['Sales']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    lr = LinearRegression()
    lr.fit(X_train, y_train)
    y_pred = lr.predict(X_test)
    print('Coefficients:', lr.coef_)
    print('Intercept:', lr.intercept_)
    print('MSE:', mean_squared_error(y_test, y_pred))
    print('R2 score:', r2_score(y_test, y_pred))
    try:
        plt.scatter(X_test, y_test)
        plt.plot(X_test, y_pred, linewidth=2)
        plt.xlabel('Advertising')
        plt.ylabel('Sales')
        plt.title('Sales vs Advertising')
        plt.tight_layout()
        plt.savefig('sales_vs_advertising.png')
        print('Saved plot sales_vs_advertising.png')
    except Exception as e:
        print('Plotting failed:', e)

if __name__ == '__main__':
    main()
