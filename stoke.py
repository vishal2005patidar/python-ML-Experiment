# 1. Import necessary libraries
import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout
from datetime import timedelta, date

# Helper function to suppress a common FutureWarnings from pandas
def suppress_warnings():
    import warnings
    warnings.simplefilter(action='ignore', category=FutureWarning)

suppress_warnings()

# 2. Configuration
# Define the stock ticker and the date range for the data.
stock_ticker = 'BSE.NS'
# Updated start date to increase training data for better model performance.
start_date = '2015-01-01'
# Dynamic end date to get the most recent data.
end_date = pd.to_datetime('today').strftime('%Y-%m-%d')

# 3. Fetch the data
# Use yfinance to download the historical stock data.
print(f"Fetching historical data for {stock_ticker} from {start_date} to {end_date}...")
df = yf.download(stock_ticker, start=start_date, end=end_date)

# Check if the dataframe is empty, which indicates no data was found.
if df.empty:
    print("\nError: Could not retrieve data. Please check the stock ticker and date range.")
    exit()

# Important: Drop any rows with missing values to prevent errors during scaling.
df.dropna(inplace=True)

# Check again if the dataframe is now empty after dropping NaNs
if df.empty:
    print("\nError: Dataframe is empty after cleaning. This can happen on weekends or holidays.")
    exit()

print("Data fetched successfully.")
print("\nFirst 5 rows of the data:")
print(df.head())

# Select the features we want to use for prediction.
# We will now use 'Open', 'High', 'Low', 'Volume', and 'Close' to predict 'Close'.
features = ['Open', 'High', 'Low', 'Volume', 'Close']
data = df[[f for f in features]]
# Convert DataFrame to a NumPy array. .values is already a 2D array.
dataset = data.values

# 4. Scale the data
# LSTMs are sensitive to the scale of the data. We'll scale the data to a range of 0 to 1.
# The scaler is fitted on all features.
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(dataset)

# 5. Create the training data
# We'll create sequences of 60 days of data to predict the 61st day's closing price.
training_data_len = int(np.ceil(len(scaled_data) * .8)) # Use 80% of the data for training
train_data = scaled_data[0:training_data_len, :]

x_train = []
y_train = []

for i in range(60, len(train_data)):
    # x_train contains the previous 60 days of all features
    x_train.append(train_data[i-60:i, :])
    # y_train is the target, which is the 'Close' price (last column) of the 61st day.
    y_train.append(train_data[i, -1])

# Convert the lists to numpy arrays and reshape for the LSTM model
x_train, y_train = np.array(x_train), np.array(y_train)

print(f"\nTraining data shape: {x_train.shape}")
print(f"Number of features being used: {x_train.shape[2]}")

# 6. Build the LSTM model
print("\nBuilding the LSTM model...")
model = Sequential()
# Increased LSTM units for better learning capacity
model.add(LSTM(100, return_sequences=True, input_shape=(x_train.shape[1], x_train.shape[2])))
model.add(Dropout(0.2)) # A dropout layer to prevent overfitting
model.add(LSTM(100, return_sequences=False))
model.add(Dropout(0.2))
model.add(Dense(25))
model.add(Dense(1))

# Compile the model
model.compile(optimizer='adam', loss='mean_squared_error')

# 7. Train the model
print("Training the model... This may take a few minutes.")
model.fit(x_train, y_train, batch_size=1, epochs=5) # Increased number of epochs

# 8. Create the testing data set
# Prepare the remaining 20% of the data for testing
test_data = scaled_data[training_data_len - 60:, :]

x_test = []
y_test = dataset[training_data_len:, -1] # The actual close prices for comparison
for i in range(60, len(test_data)):
    x_test.append(test_data[i-60:i, :])

x_test = np.array(x_test)

# 9. Make predictions
predictions = model.predict(x_test)

# Undo the scaling of the predictions to get the actual price values.
# To inverse transform, we need to create a temporary array with the same shape as the data
# that the scaler was trained on.
prediction_with_dummy_features = np.zeros((len(predictions), len(features)))
prediction_with_dummy_features[:, -1] = predictions.flatten() # Place predictions in the 'Close' column
predictions = scaler.inverse_transform(prediction_with_dummy_features)[:, -1]

# 10. Evaluate the model
# Calculate the Root Mean Squared Error (RMSE) to evaluate the model
rmse = np.sqrt(np.mean((predictions - y_test)**2))
print(f"\nRoot Mean Squared Error (RMSE): {rmse:.2f}")

# 11. Plot the results
# Plot the actual vs predicted prices to visualize the model's performance
train = data[:training_data_len]
valid = data[training_data_len:].copy()
valid['Predictions'] = predictions

plt.figure(figsize=(16,8))
plt.title(f'Stock Price Prediction for {stock_ticker}')
plt.xlabel('Date')
plt.ylabel('Close Price INR ($)')
plt.plot(train['Close'])
plt.plot(valid[['Close', 'Predictions']])
plt.legend(['Train', 'Validation', 'Predictions'], loc='lower right')
plt.grid(True)
# Add a date formatter for the x-axis to show months
plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
plt.show()

# 12. Make a prediction for the next trading day
print("\nMaking a prediction for the next trading day...")
# Get the last 60 days of data, including all features.
last_60_days = data[-60:].values
last_60_days_scaled = scaler.transform(last_60_days)
new_prediction_input = np.reshape(last_60_days_scaled, (1, 60, last_60_days_scaled.shape[1]))

next_day_prediction = model.predict(new_prediction_input)
# Inverse transform the single prediction
next_day_prediction_with_dummy_features = np.zeros((len(next_day_prediction), len(features)))
next_day_prediction_with_dummy_features[:, -1] = next_day_prediction.flatten()
next_day_prediction = scaler.inverse_transform(next_day_prediction_with_dummy_features)[:, -1]

# Get the date for the next trading day
last_date = df.index[-1]
next_day = last_date + timedelta(days=1)
# Handle weekends and holidays by finding the next weekday
while next_day.weekday() > 4: # Monday is 0 and Sunday is 6
    next_day += timedelta(days=1)
next_day_str = next_day.strftime('%Y-%m-%d')

print(f"Predicted price for the next trading day ({next_day_str}): INR {next_day_prediction[0]:.2f}")