# Step 1: Import Libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn import svm
from sklearn.datasets import make_blobs
from sklearn.model_selection import train_test_split

# Step 2: Create Binary Classification Dataset
X, y = make_blobs(n_samples=200,
                  centers=2,
                  random_state=42,
                  cluster_std=1.5)

# Step 3: Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Train SVM Model
model = svm.SVC(kernel='linear')
model.fit(X_train, y_train)

# Step 5: Plot Data Points
plt.figure()

plt.scatter(X[:,0], X[:,1], c=y)

# Step 6: Create Decision Boundary Grid
ax = plt.gca()
xlim = ax.get_xlim()
ylim = ax.get_ylim()

# create grid
xx = np.linspace(xlim[0], xlim[1], 30)
yy = np.linspace(ylim[0], ylim[1], 30)

YY, XX = np.meshgrid(yy, xx)
xy = np.vstack([XX.ravel(), YY.ravel()]).T

# decision function
Z = model.decision_function(xy).reshape(XX.shape)

# Step 7: Plot Decision Boundary
ax.contour(XX, YY, Z, levels=[0])

plt.title("SVM Decision Boundary")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")

plt.show()