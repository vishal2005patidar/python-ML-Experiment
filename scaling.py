import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler, LabelEncoder

# Load dataset
df = pd.read_csv("C:/Users/Asus/Desktop/car_dataset.csv")

print("Columns in dataset:\n", df.columns.tolist())

# -------------------------------
# 1. Encoding Categorical Columns
# -------------------------------
# Automatically detect categorical (object / string) columns
cat_cols = df.select_dtypes(include=['object']).columns.tolist()

label_encoded_df = df.copy()
le = LabelEncoder()

for col in cat_cols:
    label_encoded_df[col] = le.fit_transform(label_encoded_df[col])

# One-Hot Encoding
one_hot_encoded_df = pd.get_dummies(df, columns=cat_cols,dtype=int)

# Save encoded datasets
label_encoded_df.to_csv("car_dataset_label_encoded.csv", index=False)
one_hot_encoded_df.to_csv("car_dataset_one_hot_encoded.csv", index=False)

# -------------------------------
# 2. Scaling Numeric Columns
# -------------------------------
num_cols = df.select_dtypes(include=['int64','float64']).columns.tolist()

# Min-Max Normalization
minmax_scaler = MinMaxScaler()
normalized_data = pd.DataFrame(minmax_scaler.fit_transform(df[num_cols]), columns=num_cols)

# Standardization
standard_scaler = StandardScaler()
standardized_data = pd.DataFrame(standard_scaler.fit_transform(df[num_cols]), columns=num_cols)

# Save scaled datasets
normalized_data.to_csv("car_dataset_normalized.csv", index=False)
standardized_data.to_csv("car_dataset_standardized.csv", index=False)

print("✅ Encoding + Scaling completed. Files saved.")
