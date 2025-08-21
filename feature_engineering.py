# feature_engineering.py
# Purpose: To download recent data and verify that the technical indicators are calculated correctly.

import yfinance as yf
import pandas_ta as ta

# Step 1: Define the asset and download the data
ticker = 'EURUSD=X'
data = yf.download(tickers=ticker, period='6mo', interval='1h')

# Step 2: Clean up and rename the columns to the standard format
data.columns = ['open', 'high', 'low', 'close', 'volume']

# Step 3: Calculate the technical indicators
data.ta.rsi(length=14, append=True)
data.ta.sma(length=50, append=True)

# Step 4: Clean up the data by removing rows with no indicator values
data.dropna(inplace=True)

# Step 5: Display the last 10 data points with the new indicators
print(f"Data for {ticker} with SMA and RSI indicators:")
print(data.tail(10))