# model_trainer.py
# Purpose: The main script to train and evaluate the predictive AI model.

import yfinance as yf
import pandas_ta as ta
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# --- Part 1: Data Prep ---
ticker = 'EURUSD=X'
data = yf.download(tickers=ticker, start='2025-01-01', interval='1h')

data.columns = ['open', 'high', 'low', 'close', 'volume']
data.ta.rsi(length=14, append=True)
data.ta.sma(length=50, append=True)
data.dropna(inplace=True)

# --- Part 2: Signal Generation ---
data['signal'] = 0
buy_condition = (data['close'] > data['SMA_50']) & (data['RSI_14'] < 70)
sell_condition = (data['close'] < data['SMA_50']) & (data['RSI_14'] > 30)
data['signal'] = np.where(buy_condition, 1, 0)
data['signal'] = np.where(sell_condition, -1, data['signal'])

# --- Part 3: Prepare Data for the AI Model ---
features = ['RSI_14', 'SMA_50']
X = data[features]
y = data['signal'].shift(-1)
X = X[:-1]
y = y[:-1]

# --- Part 4: Split, Train, and Test the Model ---

# --- THIS IS THE NEW LINE ---
# We use X.shape[0] to get the total number of rows
print(f"Data prepared. Training model on {X.shape[0]} rows of data.")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = RandomForestClassifier(n_estimators=100, random_state=42)

print("Training the AI model...")
model.fit(X_train, y_train)
print("Training complete.")

predictions = model.predict(X_test)

# --- Part 5: Evaluate the Model's Performance ---
accuracy = accuracy_score(y_test, predictions)
print(f"Model Accuracy: {accuracy * 100:.2f}%")