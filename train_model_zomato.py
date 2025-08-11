
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Bidirectional
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.callbacks import ReduceLROnPlateau, EarlyStopping, ModelCheckpoint

# Load data
data = pd.read_csv('C:\\Users\\hitesh\\OneDrive\\Desktop\\zomato-train-model\\ZOMATO.CSV')

# Strip whitespace from column names
data.columns = data.columns.str.strip()

# Clean the 'close' column, ensuring it's numeric
data['close'] = pd.to_numeric(data['close'], errors='coerce')
data.dropna(subset=['close'], inplace=True)

# Resample data to 5-minute intervals
data['Date'] = pd.to_datetime(data['Date'], errors='coerce')
data.set_index('Date', inplace=True)
data = data.resample('min').agg({'close': 'mean'}).interpolate()  # Changed '5T' to 'min'

# Feature Engineering: Add technical indicators (Moving Averages and RSI)
data['ma7'] = data['close'].rolling(window=7).mean()
data['ma21'] = data['close'].rolling(window=21).mean()

# RSI Calculation (Relative Strength Index)
delta = data['close'].diff(1)
gain = delta.where(delta > 0, 0)
loss = -delta.where(delta < 0, 0)
avg_gain = gain.rolling(14).mean()
avg_loss = loss.rolling(14).mean()
rs = avg_gain / avg_loss
data['rsi'] = 100 - (100 / (1 + rs))

# Drop NaN values created by rolling calculations
data.dropna(inplace=True)

# Prepare the features (including 'close', 'ma7', 'ma21', and 'rsi')
features = ['close', 'ma7', 'ma21', 'rsi']
scaler = MinMaxScaler(feature_range=(0, 1))
scaled_data = scaler.fit_transform(data[features])

# Prepare the dataset for LSTM
def create_dataset(data, time_step=1):
    X, y = [], []
    for i in range(len(data) - time_step - 1):
        X.append(data[i:(i + time_step), :])  # Use all features
        y.append(data[i + time_step, 0])  # Predict the 'close' price
    return np.array(X), np.array(y)

# Set time step
time_step = 5
X, y = create_dataset(scaled_data, time_step)
X = X.reshape(X.shape[0], X.shape[1], X.shape[2])

# Build the enhanced LSTM model with Bidirectional LSTM layers
model = Sequential()
model.add(Bidirectional(LSTM(100, return_sequences=True, input_shape=(X.shape[1], X.shape[2]))))
model.add(Dropout(0.3))
model.add(LSTM(100, return_sequences=False))
model.add(Dropout(0.3))
model.add(Dense(1))

# Compile the model
model.compile(optimizer='adam', loss='mean_squared_error')

# Callbacks: Learning rate scheduler, early stopping, and model checkpoint
lr_scheduler = ReduceLROnPlateau(monitor='loss', factor=0.5, patience=5, verbose=1)
early_stopping = EarlyStopping(monitor='loss', patience=10, verbose=1, restore_best_weights=True)
checkpoint = ModelCheckpoint('best_model.keras', monitor='loss', save_best_only=True, verbose=1)

# Train the model
model.fit(X, y, epochs=200, batch_size=32, callbacks=[lr_scheduler, early_stopping, checkpoint])

# Function to predict the next 5-minute intervals
def predict_next_intervals(model, last_data, num_predictions):
    predictions = []
    for _ in range(num_predictions):
        pred = model.predict(last_data.reshape(1, last_data.shape[0], last_data.shape[1]))
        predictions.append(pred[0, 0])  

        last_data = np.append(last_data[1:], [[pred[0, 0], last_data[-1, 1], last_data[-1, 2], last_data[-1, 3]]], axis=0)
    return np.array(predictions)

# Predict for the next 5-minute intervals (e.g., for the next trading day)
num_predictions = 78  # For a full trading day (9:15 AM to 3:30 PM), approximately 78 intervals
last_data = scaled_data[-time_step:]  # Get the last data points to start predictions
predictions = predict_next_intervals(model, last_data, num_predictions)

# Inverse transform predictions to original scale
predictions = scaler.inverse_transform(np.concatenate((predictions.reshape(-1, 1), last_data[-1, 1:].reshape(1, -1)), axis=1))[:, 0]

# Create a DataFrame to save predictions with corresponding timestamps
predicted_dates = pd.date_range(start=data.index[-1] + pd.Timedelta(minutes=5), periods=num_predictions, freq='5T')
predictions_df = pd.DataFrame({'Date': predicted_dates, 'Predicted Close': predictions})

# Save predictions to CSV
predictions_df.to_csv('predicted_stock_prices.csv', index=False)
print("Predicted stock prices saved to 'predicted_stock_prices.csv'.")

# Optionally, visualize predictions
plt.figure(figsize=(14, 7))
plt.plot(data['close'], label='Historical Close Prices', color='blue')
plt.plot(predictions_df['Date'], predictions_df['Predicted Close'], label='Predicted Close Prices', color='red')
plt.title('Predicted Stock Prices for Next Trading Day')
plt.xlabel('Date')
plt.ylabel('Price')
plt.legend()
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig('predicted_stock_prices_plot.png')
plt.show()
