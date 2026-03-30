# Step 1: Import Libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage

# Step 2: Load Dataset
iris = load_iris()
X = iris.data[:, :2]   # Use first two features for visualization

# Step 3: Draw Dendrogram
plt.figure(figsize=(8,5))

linked = linkage(X, method='ward')

dendrogram(linked)

plt.title("Dendrogram for Hierarchical Clustering")
plt.xlabel("Data Points")
plt.ylabel("Euclidean Distance")

plt.show()

# Step 4: Apply Agglomerative Clustering
model = AgglomerativeClustering(n_clusters=3)

labels = model.fit_predict(X)

# Step 5: Visualize Clusters
plt.figure()

plt.scatter(X[:,0], X[:,1], c=labels)

plt.title("Agglomerative Clustering Result")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.show()