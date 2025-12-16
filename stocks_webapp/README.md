# Stock MACD Analyzer Web App

A Django web application that displays MACD (Moving Average Convergence Divergence) charts for any stock ticker.

## Setup

1. Install dependencies:
```bash
pip install -r requirements.txt
```

2. Run migrations:
```bash
python manage.py migrate
```

3. Start the server:
```bash
python manage.py runserver
```
Or double-click `run_server.bat`

4. Open your browser to: http://127.0.0.1:8000

## Usage

- Enter any stock ticker (e.g., AAPL, TSLA, BHP.AX)
- Click "Analyze" to generate the MACD chart
- The chart shows:
  - Top panel: Stock price with candlesticks and EMA(20)
  - Bottom panel: MACD line, Signal line, and Histogram

## Features

- Interactive Plotly charts
- Real-time stock data via yfinance
- MACD technical analysis
- Support for any stock ticker
- Responsive web interface