# Python ML Examples (main.py)
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Linear Regression Example
def linear_regression_demo():
    X = np.random.rand(100, 1) * 10
    y = 2 * X.flatten() + 1 + np.random.randn(100)
    model = LinearRegression().fit(X, y)
    y_pred = model.predict(X)
    plt.scatter(X, y, label='Data')
    plt.plot(X, y_pred, color='red', label='Regression')
    plt.title('Linear Regression')
    plt.legend()
    plt.savefig('linear_regression.png')
    plt.close()

# KMeans Clustering Example
def kmeans_demo():
    X = np.random.rand(100, 2)
    kmeans = KMeans(n_clusters=3).fit(X)
    labels = kmeans.labels_
    plt.scatter(X[:,0], X[:,1], c=labels)
    plt.title('KMeans Clustering')
    plt.savefig('kmeans.png')
    plt.close()

if __name__ == "__main__":
    linear_regression_demo()
    kmeans_demo()
    print("Plots saved: linear_regression.png, kmeans.png")
