# live_predictor.py
# Purpose: To train our model and then use it to make a prediction on the latest live data.

import yfinance as yf
import pandas_ta as ta
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import joblib # For saving and loading the model

# --- Part 1: Train and Save the Model ---
ticker = 'EURUSD=X'
data = yf.download(tickers=ticker, start='2025-01-01', interval='1h')

data.columns = ['open', 'high', 'low', 'close', 'volume']
data.ta.rsi(length=14, append=True)
data.ta.sma(length=50, append=True)
data.dropna(inplace=True)

data['signal'] = 0
buy_condition = (data['close'] > data['SMA_50']) & (data['RSI_14'] < 70)
# --- THIS IS THE CORRECTED LINE ---
sell_condition = (data['close'] < data['SMA_50']) & (data['RSI_14'] > 30)
data['signal'] = np.where(buy_condition, 1, 0)
data['signal'] = np.where(sell_condition, -1, data['signal'])

features = ['RSI_14', 'SMA_50']
X = data[features]
y = data['signal'].shift(-1)
X = X[:-1]
y = y[:-1]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)

print("Training the AI model...")
model.fit(X_train, y_train)
print("Training complete.")

accuracy = accuracy_score(y_test, model.predict(X_test))
print(f"Model Accuracy: {accuracy * 100:.2f}%")

# Save the trained model to a file
joblib.dump(model, 'forex_model.pkl')
print("Model saved to forex_model.pkl")


# --- Part 2: Load the Model and Make a Live Prediction ---
print("\n--- Making Live Prediction ---")

# Load the saved model
loaded_model = joblib.load('forex_model.pkl')

# Fetch the most recent data
latest_data = yf.download(tickers=ticker, period='10d', interval='1h')
latest_data.columns = ['open', 'high', 'low', 'close', 'volume']
latest_data.ta.rsi(length=14, append=True)
latest_data.ta.sma(length=50, append=True)
latest_data.dropna(inplace=True)

# Get the very last row of data
last_row = latest_data[features].tail(1)

# Make the prediction
prediction = loaded_model.predict(last_row)
prediction_proba = loaded_model.predict_proba(last_row)

# Interpret and display the prediction
print(f"Latest Data Point:\n{last_row}")

if prediction[0] == 1:
    signal_text = "BUY"
elif prediction[0] == -1:
    signal_text = "SELL"
else:
    signal_text = "HOLD"

print(f"\nModel Prediction for the next hour: {signal_text} ({prediction[0]})")
print(f"Prediction Confidence: Buy={prediction_proba[0][2]*100:.2f}%, Sell={prediction_proba[0][0]*100:.2f}%, Hold={prediction_proba[0][1]*100:.2f}%")