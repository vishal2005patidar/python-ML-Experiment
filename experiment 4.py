# Step 1: Import Libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score

# Step 2: Load Dataset
iris = load_iris()
X = iris.data
y = iris.target

# Step 3: Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Step 4: Train Decision Tree with Different Depths
depth_range = range(1, 10)

train_accuracy = []
test_accuracy = []

for depth in depth_range:
    
    model = DecisionTreeClassifier(max_depth=depth, random_state=42)
    
    # Train model
    model.fit(X_train, y_train)
    
    # Predictions
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    
    # Accuracy
    train_accuracy.append(accuracy_score(y_train, train_pred))
    test_accuracy.append(accuracy_score(y_test, test_pred))

# Step 5: Plot Accuracy vs Depth
plt.figure()

plt.plot(depth_range, train_accuracy, marker='o')
plt.plot(depth_range, test_accuracy, marker='o')

plt.title("Overfitting Check: Depth vs Accuracy")
plt.xlabel("Tree Depth")
plt.ylabel("Accuracy")
plt.legend(["Training Accuracy", "Testing Accuracy"])

plt.show()

# Step 6: Train Final Decision Tree
final_model = DecisionTreeClassifier(max_depth=3, random_state=42)
final_model.fit(X_train, y_train)

# Step 7: Visualize Decision Tree
plt.figure(figsize=(12,8))

plot_tree(final_model,
          feature_names=iris.feature_names,
          class_names=iris.target_names,
          filled=True)

plt.title("Decision Tree Visualization")
plt.show()