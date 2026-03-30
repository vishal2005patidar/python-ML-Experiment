# ===============================
# 1️⃣ Import Required Libraries
# ===============================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, LabelEncoder

# ===============================
# 2️⃣ Load Dataset
# ===============================

df = pd.read_csv("C:/Users/Asus/Desktop/Student_Dataset.csv")

print("First 5 rows:")
print(df.head())

print("\nMissing Values:")
print(df.isnull().sum())

# ===============================
# 3️⃣ Handle Missing Values
# (Using Mean Imputation)
# ===============================

df["Age"] = df["Age"].fillna(df["Age"].mean())
df["Math_Score"] = df["Math_Score"].fillna(df["Math_Score"].mean())
df["Science_Score"] = df["Science_Score"].fillna(df["Science_Score"].mean())

print("\nMissing Values After Handling:")
print(df.isnull().sum())

# ===============================
# 4️⃣ Encode Categorical Data
# ===============================

label_encoder = LabelEncoder()

df["Gender"] = label_encoder.fit_transform(df["Gender"])
df["Grade"] = label_encoder.fit_transform(df["Grade"])

print("\nAfter Encoding:")
print(df.head())

# ===============================
# 5️⃣ Normalize Numerical Features
# ===============================

scaler = MinMaxScaler()

df[["Age", "Math_Score", "Science_Score"]] = scaler.fit_transform(
    df[["Age", "Math_Score", "Science_Score"]]
)

print("\nAfter Normalization:")
print(df.head())

# ===============================
# 6️⃣ Visualization
# ===============================

# 🔹 Histogram (Math Score)
plt.figure()
plt.hist(df["Math_Score"], bins=5)
plt.title("Histogram of Normalized Math Score")
plt.xlabel("Math Score")
plt.ylabel("Frequency")
plt.show()

# 🔹 Scatter Plot (Math vs Science)
plt.figure()
plt.scatter(df["Math_Score"], df["Science_Score"])
plt.title("Scatter Plot: Math vs Science")
plt.xlabel("Math Score")
plt.ylabel("Science Score")
plt.show()

# 🔹 Correlation Heatmap
plt.figure()
correlation_matrix = df.corr()
plt.imshow(correlation_matrix)
plt.title("Correlation Heatmap")
plt.xticks(range(len(correlation_matrix.columns)), correlation_matrix.columns, rotation=45)
plt.yticks(range(len(correlation_matrix.columns)), correlation_matrix.columns)
plt.colorbar()
plt.show()
