import pandas as pd
from tensorflow.keras.models import load_model
from sklearn.preprocessing import MinMaxScaler
import numpy as np
import matplotlib.pyplot as plt

# Load the previously saved model
model = load_model('lstm_stock_model.h5')

# Load the entire dataset
data = pd.read_csv('C:\\Users\\hitesh\\OneDrive\\Desktop\\zomato-train-model\\ZOMATO2.CSV')

# Strip whitespace from column names
data.columns = data.columns.str.strip()

# Clean the 'close' column, ensuring it's numeric
data['close'] = pd.to_numeric(data['close'], errors='coerce')
data.dropna(subset=['close'], inplace=True)

# Resample data to 5-minute intervals
data['Date'] = pd.to_datetime(data['Date'], errors='coerce')
data.set_index('Date', inplace=True)
data = data.resample('5T').agg({'close': 'mean'}).interpolate()

# Scale the data (fit the scaler on the entire data)
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data['close'].values.reshape(-1, 1))

# Prepare the dataset for LSTM prediction
def create_test_dataset(data, time_step=1):
    X = []
    for i in range(len(data) - time_step):
        X.append(data[i:(i + time_step), 0])
    return np.array(X)

# Set time step (e.g., 5 time steps for each prediction)
time_step = 5
X_test = create_test_dataset(scaled_data, time_step)
X_test = X_test.reshape(X_test.shape[0], X_test.shape[1], 1)

# Use the last sequence of the current dataset for predictions
last_sequence = scaled_data[-time_step:].reshape(1, time_step, 1)

# Number of 5-minute intervals in the next day (78 intervals for 6.5 hours)
n_intervals = 78
predictions = []

# Predict the next day's stock prices for each 5-minute interval
for i in range(n_intervals):
    next_pred = model.predict(last_sequence)
    
    # Reshape next_pred to match the shape of last_sequence
    next_pred = next_pred.reshape(1, 1, 1)
    
    # Store the predicted value
    predictions.append(next_pred[0, 0, 0])
    
    # Append the predicted value to last_sequence and remove the first time step
    last_sequence = np.append(last_sequence[:, 1:, :], next_pred, axis=1)

# Inverse transform predictions to original scale
predictions = scaler.inverse_transform(np.array(predictions).reshape(-1, 1))

# Generate a time range for the next trading day (9:15 AM to 3:30 PM)
next_day_start = pd.Timestamp('09:15:00')
time_range = pd.date_range(start=next_day_start, periods=n_intervals, freq='5T')

# Create a DataFrame to store the next day's predictions with corresponding time
predicted_df = pd.DataFrame({'Time': time_range, 'Predicted': predictions.flatten()})

# Save results to CSV
predicted_df.to_csv('next_day_prediction_results.csv', index=False)
print("Next day's prediction results saved as 'next_day_prediction_results.csv'")

# Plot the results
plt.figure(figsize=(14, 7))
plt.plot(predicted_df['Time'], predicted_df['Predicted'], label='Predicted Prices for the Next Day', color='green')
plt.title('Predicted Prices for the Next Day (5-minute intervals)')
plt.xlabel('Time')
plt.ylabel('Stock Price')
plt.xticks(rotation=45)
plt.legend()
plt.grid()
plt.show()
