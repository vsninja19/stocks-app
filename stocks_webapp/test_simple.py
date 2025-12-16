import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas_ta as ta
import numpy as np

# Test the exact notebook code
ticker = 'WGN.AX'
df = yf.Ticker(ticker).history(period='1y')[list(map(str.title, ['open', 'close', 'low', 'high', 'volume']))]
df.ta.macd(close='Close', fast=12, slow=26, append=True)
k = df['Close'].ewm(span=20, adjust=False, min_periods=20).mean()
df.columns = [x.lower() for x in df.columns]

print("Columns after lowercase:", df.columns.tolist())
print("Sample data:")
print(df[['open', 'high', 'low', 'close']].head())

if 'macd_12_26_9' in df.columns:
    print("MACD columns found!")
    print("MACD sample:", df['macd_12_26_9'].tail())
else:
    print("MACD columns NOT found!")
    print("Available columns:", [col for col in df.columns if 'macd' in col.lower()])