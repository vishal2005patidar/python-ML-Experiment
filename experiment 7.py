# Step 1: Import Libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

# Step 2: Load Dataset
iris = load_iris()
X = iris.data[:, :2]   # use first two features for visualization

# Step 3: Elbow Method (Inertia vs K)
inertia_values = []
k_range = range(1,11)

for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X)
    inertia_values.append(kmeans.inertia_)

# Plot Elbow Graph
plt.figure()

plt.plot(k_range, inertia_values, marker='o')

plt.title("Elbow Method")
plt.xlabel("Number of Clusters (K)")
plt.ylabel("Inertia")

plt.show()

# Step 4: Apply K-Means (K = 3)
kmeans = KMeans(n_clusters=3, random_state=42)

labels = kmeans.fit_predict(X)

# Step 5: Evaluation Metrics
print("Inertia:", kmeans.inertia_)

silhouette = silhouette_score(X, labels)
print("Silhouette Score:", silhouette)

# Step 6: Visualize Clusters
plt.figure()

plt.scatter(X[:,0], X[:,1], c=labels)

# Plot Centroids
plt.scatter(kmeans.cluster_centers_[:,0],
            kmeans.cluster_centers_[:,1],
            marker='X',
            s=200)

plt.title("K-Means Clustering (Iris Dataset)")
plt.xlabel("Sepal Length")
plt.ylabel("Sepal Width")

plt.show()