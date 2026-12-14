# task5_titanic_unsupervised.py
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

def main():
    df = pd.read_csv('titanic_cleaned.csv')
    if 'Survived' in df.columns:
        X = df.drop('Survived', axis=1)
    else:
        X = df.copy()
    scaler = StandardScaler()
    X_s = scaler.fit_transform(X)
    pca = PCA(n_components=2, random_state=42)
    X_p = pca.fit_transform(X_s)
    print('Explained variance by 2 components:', pca.explained_variance_ratio_.sum())
    kmeans = KMeans(n_clusters=2, random_state=42)
    labels = kmeans.fit_predict(X_p)
    plt.scatter(X_p[:,0], X_p[:,1], c=labels)
    plt.xlabel('PC1')
    plt.ylabel('PC2')
    plt.title('KMeans clusters on Titanic (PCA 2D)')
    plt.tight_layout()
    plt.savefig('titanic_pca_kmeans.png')
    df['cluster'] = labels
    df.to_csv('titanic_pca_clusters.csv', index=False)
    print('Saved titanic_pca_clusters.csv and titanic_pca_kmeans.png')

if __name__ == '__main__':
    main()
