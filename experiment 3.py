# Step 1: Import Libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Step 2: Load Iris Dataset
iris = load_iris()

X = iris.data      # Features
y = iris.target    # Labels

# Step 3: Split Dataset into Training and Testing
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Try Different Values of K
k_values = range(1, 11)
accuracy_list = []

for k in k_values:
    
    # Create KNN model
    knn = KNeighborsClassifier(n_neighbors=k)
    
    # Train model
    knn.fit(X_train, y_train)
    
    # Predict
    y_pred = knn.predict(X_test)
    
    # Calculate accuracy
    accuracy = accuracy_score(y_test, y_pred)
    
    accuracy_list.append(accuracy)
    
    print("K =", k, " Accuracy =", accuracy)

# Step 5: Plot Accuracy vs K
plt.figure()
plt.plot(k_values, accuracy_list, marker='o')
plt.title("Accuracy vs K value in KNN")
plt.xlabel("Number of Neighbors (K)")
plt.ylabel("Accuracy")
plt.show()