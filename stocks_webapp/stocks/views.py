from django.shortcuts import render
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas_ta as ta
import json
import plotly
import numpy as np
import requests
from bs4 import BeautifulSoup
import re
from datetime import datetime, timedelta
import time
import random
from functools import wraps

# Simple rate limiting
def add_delay():
    """Add small delay to avoid rate limiting"""
    time.sleep(random.uniform(0.1, 0.5))

def index(request):
    return render(request, 'stocks/index.html')

@csrf_exempt
def get_macd_data(request):
    ticker = request.GET.get('ticker', 'BHP.AX')
    try:
        add_delay()
        df = yf.Ticker(ticker).history(period='1y')[map(str.title, ['open', 'close', 'low', 'high', 'volume'])]
        df.ta.macd(close='Close', fast=12, slow=26, append=True)
        df.columns = [x.lower() for x in df.columns]
        
        # Get the last 50 rows of MACD data for testing
        macd_data = df[['macd_12_26_9', 'macds_12_26_9', 'macdh_12_26_9']].tail(50)
        
        # Convert to dictionary with date index
        data_dict = []
        for date, row in macd_data.iterrows():
            data_dict.append({
                'date': date.strftime('%Y-%m-%d'),
                'macd': round(row['macd_12_26_9'], 4) if pd.notna(row['macd_12_26_9']) else None,
                'signal': round(row['macds_12_26_9'], 4) if pd.notna(row['macds_12_26_9']) else None,
                'histogram': round(row['macdh_12_26_9'], 4) if pd.notna(row['macdh_12_26_9']) else None
            })
        
        return JsonResponse({'macd_data': data_dict})
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=400)

def calculate_signal_values(ticker):
    """Calculate enhanced composite signal values for a stock"""
    try:
        df = yf.Ticker(ticker).history(period='6mo')
        if len(df) < 50:
            return None
            
        # Calculate technical indicators
        df.ta.macd(close='Close', fast=12, slow=26, append=True)
        df.ta.rsi(close='Close', append=True)
        df.ta.bbands(close='Close', append=True)
        df.ta.stoch(append=True)
        
        ema_20 = df['Close'].ewm(span=20, adjust=False, min_periods=20).mean()
        ema_50 = df['Close'].ewm(span=50, adjust=False, min_periods=50).mean()
        sma_200 = df['Close'].rolling(200, min_periods=100).mean()
        
        # Get latest values
        latest = df.iloc[-1]
        prev = df.iloc[-2]
        
        price = latest['Close']
        macd_hist = latest.get('MACDh_12_26_9', 0)
        macd_line = latest.get('MACD_12_26_9', 0)
        signal_line = latest.get('MACDs_12_26_9', 0)
        rsi = latest.get('RSI_14', 50)
        stoch_k = latest.get('STOCHk_14_3_3', 50)
        bb_upper = latest.get('BBU_20_2.0', price)
        bb_lower = latest.get('BBL_20_2.0', price)
        
        # Volume analysis (enhanced)
        volume = latest['Volume']
        avg_volume_20 = df['Volume'].rolling(20).mean().iloc[-1]
        avg_volume_50 = df['Volume'].rolling(50).mean().iloc[-1]
        volume_trend = (avg_volume_20 / avg_volume_50) if pd.notna(avg_volume_50) and avg_volume_50 > 0 else 1
        
        # Price momentum (multiple timeframes)
        price_change_1d = ((price - prev['Close']) / prev['Close'] * 100) if pd.notna(prev['Close']) else 0
        price_change_5d = ((price - df['Close'].iloc[-6]) / df['Close'].iloc[-6] * 100) if len(df) >= 6 else 0
        price_change_20d = ((price - df['Close'].iloc[-21]) / df['Close'].iloc[-21] * 100) if len(df) >= 21 else 0
        
        # Trend strength
        price_vs_ema20 = ((price - ema_20.iloc[-1]) / ema_20.iloc[-1] * 100) if pd.notna(ema_20.iloc[-1]) else 0
        price_vs_ema50 = ((price - ema_50.iloc[-1]) / ema_50.iloc[-1] * 100) if pd.notna(ema_50.iloc[-1]) else 0
        price_vs_sma200 = ((price - sma_200.iloc[-1]) / sma_200.iloc[-1] * 100) if pd.notna(sma_200.iloc[-1]) else 0
        
        # Bollinger Band position
        bb_position = ((price - bb_lower) / (bb_upper - bb_lower) * 100) if bb_upper != bb_lower else 50
        
        # MACD momentum
        macd_momentum = 0
        if pd.notna(macd_line) and pd.notna(signal_line):
            macd_momentum = (macd_line - signal_line) * 100
        
        # Conservative composite score calculation
        signal_score = 50  # neutral base
        
        # Trend components (more conservative weighting)
        signal_score += price_vs_ema20 * 0.3  # Reduced from 0.8
        signal_score += price_vs_ema50 * 0.2  # Reduced from 0.6
        signal_score += price_vs_sma200 * 0.1  # Reduced from 0.2
        
        # Momentum components (reduced impact)
        signal_score += macd_momentum * 0.15  # Reduced from 0.3
        signal_score += price_change_5d * 0.2   # Reduced from 0.4
        signal_score += price_change_20d * 0.1  # Reduced from 0.2
        
        # Oscillator components (favor neutral zones)
        if pd.notna(rsi):
            if 40 <= rsi <= 60:  # Neutral zone gets bonus
                signal_score += 2
            elif 30 <= rsi <= 70:  # Normal range
                signal_score += 1
            elif rsi < 25:  # Very oversold
                signal_score += 3
            elif rsi > 75:  # Very overbought
                signal_score -= 5
        
        if pd.notna(stoch_k):
            if 40 <= stoch_k <= 60:
                signal_score += 1
            elif stoch_k < 20 or stoch_k > 80:
                signal_score -= 2
        
        # Volume confirmation (conservative)
        volume_ratio = volume / avg_volume_20 if pd.notna(avg_volume_20) and avg_volume_20 > 0 else 1
        if 1.2 <= volume_ratio <= 2.0:  # Healthy volume increase
            signal_score += 3
        elif volume_ratio > 3.0:  # Excessive volume (risky)
            signal_score -= 2
        
        # Bollinger Band penalties for extremes
        if bb_position < 10 or bb_position > 90:  # Extreme positions
            signal_score -= 3
        elif bb_position < 25:  # Oversold but not extreme
            signal_score += 2
        elif bb_position > 75:  # Overbought
            signal_score -= 2
        
        # Apply limits with higher ceiling for exceptional cases
        signal_score = max(15, min(85, signal_score))
        
        # Only allow extreme scores for very clear signals
        if signal_score > 65:
            # Require multiple confirmations for high scores
            confirmations = 0
            if price_vs_ema20 > 2 and price_vs_ema50 > 1: confirmations += 1
            if macd_momentum > 0 and pd.notna(rsi) and 30 <= rsi <= 70: confirmations += 1
            if volume_ratio > 1.2: confirmations += 1
            if price_change_5d > 0 and price_change_20d > 0: confirmations += 1
            
            if confirmations < 3:
                signal_score = min(65, signal_score)
        
        elif signal_score < 35:
            # Require multiple negative signals for low scores
            negatives = 0
            if price_vs_ema20 < -2 and price_vs_ema50 < -1: negatives += 1
            if macd_momentum < 0 and pd.notna(rsi) and (rsi > 70 or rsi < 30): negatives += 1
            if price_change_5d < -2 and price_change_20d < -5: negatives += 1
            
            if negatives < 2:
                signal_score = max(35, signal_score)
        
        # Determine signals
        macd_signal = 'BUY' if macd_momentum > 0 else 'SELL' if macd_momentum < 0 else 'NEUTRAL'
        
        rsi_signal = 'NEUTRAL'
        if pd.notna(rsi):
            if rsi < 30:
                rsi_signal = 'OVERSOLD'
            elif rsi > 70:
                rsi_signal = 'OVERBOUGHT'
        
        # Determine sell signal
        sell_signal = 'HOLD'
        if signal_score < 35:
            sell_signal = 'STRONG_SELL'
        elif signal_score < 45:
            sell_signal = 'WEAK_SELL'
        
        return {
            'macd_signal': macd_signal,
            'rsi_signal': rsi_signal,
            'rsi_value': round(rsi, 1) if pd.notna(rsi) else None,
            'price_vs_ema20': round(price_vs_ema20, 1),
            'volume_ratio': round(volume / avg_volume_20, 2) if pd.notna(avg_volume_20) and avg_volume_20 > 0 else 1,
            'signal_score': round(signal_score, 1),
            'momentum_5d': round(price_change_5d, 1),
            'trend_strength': round((price_vs_ema20 + price_vs_ema50) / 2, 1),
            'sell_signal': sell_signal
        }
    except:
        return None

@csrf_exempt
def get_stock_list(request):
    search_query = request.GET.get('search', '')
    
    if search_query:
        ticker = search_query.upper()
        if not ticker.endswith('.AX'):
            ticker += '.AX'
        
        try:
            hist = get_cached_stock_data(ticker, '2d')
            if len(hist) < 2:
                return JsonResponse({'stocks': []})
            
            current_price = hist['Close'].iloc[-1]
            prev_price = hist['Close'].iloc[-2]
            change_pct = ((current_price - prev_price) / prev_price) * 100
            
            signals = calculate_signal_values(ticker)
            
            stock_data = {
                'ticker': ticker.replace('.AX', ''),
                'price': round(current_price, 2),
                'change': round(change_pct, 2)
            }
            
            if signals:
                stock_data.update(signals)
            
            return JsonResponse({'stocks': [stock_data]})
        except:
            return JsonResponse({'stocks': []})
    
    all_tickers = ['A200.AX', 'A2M.AX', 'AAI.AX', 'ABB.AX', 'ABG.AX', 'ACDC.AX', 'ACF.AX', 'ACL.AX', 'AD8.AX', 'ADH.AX', 'ADT.AX', 'AEF.AX', 'AFG.AX', 'AFI.AX', 'AGL.AX', 'AGX1.AX', 'AIA.AX', 'ALD.AX', 'ALL.AX', 'ALQ.AX', 'ALX.AX', 'AMC.AX', 'AMP.AX', 'ANN.AX', 'ANZ.AX', 'AOF.AX', 'AOV.AX', 'APA.AX', 'APE.AX', 'ARB.AX', 'ARF.AX', 'ARG.AX', 'ASB.AX', 'ASG.AX', 'ASIA.AX', 'ASK.AX', 'ASX.AX', 'AUB.AX', 'AVH.AX', 'AVR.AX', 'AX1.AX', 'AZJ.AX', 'BAP.AX', 'BBN.AX', 'BBOZ.AX', 'BBUS.AX', 'BEAR.AX', 'BEN.AX', 'BGA.AX', 'BGL.AX', 'BHP.AX', 'BKW.AX', 'BMN.AX', 'BNDS.AX', 'BOE.AX', 'BOQ.AX', 'BPT.AX', 'BRG.AX', 'BSL.AX', 'BWP.AX', 'BXB.AX', 'CAR.AX', 'CBA.AX', 'CCP.AX', 'CDA.AX', 'CDP.AX', 'CGF.AX', 'CGS.AX', 'CHC.AX', 'CHN.AX', 'CIA.AX', 'CIP.AX', 'CKF.AX', 'CLW.AX', 'CMM.AX', 'CNI.AX', 'CNU.AX', 'COF.AX', 'COH.AX', 'COL.AX', 'CPU.AX', 'CQE.AX', 'CQR.AX', 'CRYP.AX', 'CSC.AX', 'CSL.AX', 'CTD.AX', 'CTT.AX', 'CU6.AX', 'CUV.AX', 'CVC.AX', 'CWY.AX', 'CYC.AX', 'D2O.AX', 'DACE.AX', 'DBI.AX', 'DDR.AX', 'DGCE.AX', 'DHHF.AX', 'DJRE.AX', 'DMP.AX', 'DOW.AX', 'DRR.AX', 'DTL.AX', 'DUG.AX', 'DUR.AX', 'DVP.AX', 'DXI.AX', 'DXS.AX', 'DYL.AX', 'EBO.AX', 'EDV.AX', 'ELD.AX', 'EMR.AX', 'EOS.AX', 'ETHI.AX', 'EVN.AX', 'EVT.AX', 'FANG.AX', 'FBU.AX', 'FEMX.AX', 'FID.AX', 'FLT.AX', 'FMG.AX', 'FPH.AX', 'FPR.AX', 'GDF.AX', 'GEM.AX', 'GGUS.AX', 'GLOB.AX', 'GMD.AX', 'GMG.AX', 'GMVW.AX', 'GNC.AX', 'GOLD.AX', 'GOR.AX', 'GOZ.AX', 'GPT.AX', 'GRNV.AX', 'GTK.AX', 'GWA.AX', 'GYG.AX', 'HACK.AX', 'HDN.AX', 'HLI.AX', 'HLO.AX', 'HLS.AX', 'HM1.AX', 'HMC.AX', 'HSN.AX', 'HUB.AX', 'HVN.AX', 'HYGG.AX', 'IAF.AX', 'IAG.AX', 'IDX.AX', 'IEL.AX', 'IEM.AX', 'IFL.AX', 'IFM.AX', 'IFT.AX', 'IGL.AX', 'IGO.AX', 'IIGF.AX', 'ILU.AX', 'IMD.AX', 'INA.AX', 'ING.AX', 'IOO.AX', 'IOZ.AX', 'IPH.AX', 'IPX.AX', 'IRE.AX', 'IVV.AX', 'IXJ.AX', 'JBH.AX', 'JDO.AX', 'JEPI.AX', 'JHX.AX', 'JIN.AX', 'JLG.AX', 'JPEQ.AX', 'KAR.AX', 'KCN.AX', 'KGN.AX', 'KLS.AX', 'KSL.AX', 'LGI.AX', 'LGL.AX', 'LIC.AX', 'LLC.AX', 'LNAS.AX', 'LNW.AX', 'LOV.AX', 'LPGD.AX', 'LSF.AX', 'LYC.AX', 'MAC.AX', 'MAET.AX', 'MAF.AX', 'MAQ.AX', 'MAU.AX', 'MFG.AX', 'MGH.AX', 'MGOC.AX', 'MGR.AX', 'MIN.AX', 'MMS.AX', 'MND.AX', 'MOAT.AX', 'MP1.AX', 'MPL.AX', 'MQAE.AX', 'MQG.AX', 'MSB.AX', 'MSTR.AX', 'MTS.AX', 'MVF.AX', 'MVW.AX', 'MYS.AX', 'NAB.AX', 'NAN.AX', 'NCK.AX', 'NDQ.AX', 'NEC.AX', 'NEM.AX', 'NEU.AX', 'NHC.AX', 'NHF.AX', 'NSR.AX', 'NST.AX', 'NUF.AX', 'NWH.AX', 'NWL.AX', 'NWS.AX', 'NXG.AX', 'NXL.AX', 'NXT.AX', 'OBL.AX', 'OFX.AX', 'OML.AX', 'OPT.AX', 'ORA.AX', 'ORG.AX', 'ORI.AX', 'PDN.AX', 'PEN.AX', 'PFP.AX', 'PIXX.AX', 'PLS.AX', 'PME.AX', 'PMV.AX', 'PNI.AX', 'PNV.AX', 'PPT.AX', 'PRG.AX', 'PRN.AX', 'PRU.AX', 'PWH.AX', 'PWR.AX', 'PXA.AX', 'QAN.AX', 'QBE.AX', 'QRI.AX', 'QUAL.AX', 'QUB.AX', 'RCAP.AX', 'RDV.AX', 'RDX.AX', 'REA.AX', 'REG.AX', 'REH.AX', 'RFF.AX', 'RGN.AX', 'RHC.AX', 'RHI.AX', 'RIC.AX', 'RIO.AX', 'RMD.AX', 'RMS.AX', 'RRL.AX', 'RUL.AX', 'RWC.AX', 'S32.AX', 'SCG.AX', 'SDF.AX', 'SDR.AX', 'SEK.AX', 'SEMI.AX', 'SFC.AX', 'SFR.AX', 'SGH.AX', 'SGM.AX', 'SGP.AX', 'SHL.AX', 'SHV.AX', 'SIG.AX', 'SIQ.AX', 'SKC.AX', 'SLC.AX', 'SLX.AX', 'SMR.AX', 'SNAS.AX', 'SOL.AX', 'SPK.AX', 'SSM.AX', 'SST.AX', 'STO.AX', 'STW.AX', 'SUBD.AX', 'SUL.AX', 'SUN.AX', 'SVR.AX', 'SXE.AX', 'SYI.AX', 'TCL.AX', 'TECH.AX', 'THL.AX', 'TLC.AX', 'TLS.AX', 'TLX.AX', 'TNE.AX', 'TPG.AX', 'TPW.AX', 'TUA.AX', 'TWE.AX', 'URW.AX', 'VAP.AX', 'VAS.AX', 'VBTC.AX', 'VCX.AX', 'VDHG.AX', 'VEA.AX', 'VGS.AX', 'VHY.AX', 'VNT.AX', 'VSL.AX', 'VTS.AX', 'VUL.AX', 'WA1.AX', 'WAF.AX', 'WAM.AX', 'WBC.AX', 'WBT.AX', 'WCMQ.AX', 'WDS.AX', 'WEB.AX', 'WES.AX', 'WGN.AX', 'WGX.AX', 'WHC.AX', 'WOR.AX', 'WOW.AX', 'WPR.AX', 'WTC.AX', 'XARO.AX', 'XRO.AX', 'XYZ.AX', 'YAL.AX', 'ZIP.AX']
    
    try:
        stock_data = []
        for ticker in all_tickers:
            try:
                hist = get_cached_stock_data(ticker, '2d')
                if len(hist) < 2:
                    continue
                
                current_price = hist['Close'].iloc[-1]
                prev_price = hist['Close'].iloc[-2]
                change_pct = ((current_price - prev_price) / prev_price) * 100
                
                signals = calculate_signal_values(ticker)
                
                stock_info = {
                    'ticker': ticker.replace('.AX', ''),
                    'price': round(current_price, 2),
                    'change': round(change_pct, 2)
                }
                
                if signals:
                    stock_info.update(signals)
                
                stock_data.append(stock_info)
            except:
                continue
        
        stock_data.sort(key=lambda x: abs(x['change']), reverse=True)
        return JsonResponse({'stocks': stock_data[:10]})
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=400)

@csrf_exempt
def get_macd_chart(request):
    ticker = request.GET.get('ticker', 'BHP.AX')
    period = request.GET.get('period', '1y')
    try:
        df = yf.Ticker(ticker).history(period=period)[map(str.title, ['open', 'close', 'low', 'high', 'volume'])]
        
        if len(df) < 26:
            return JsonResponse({'error': 'Not enough data for MACD calculation. Please select a longer period (3+ months).'})
        
        df.ta.macd(close='Close', fast=12, slow=26, append=True)
        ema_20 = df['Close'].ewm(span=20, adjust=False, min_periods=20).mean()
        df.columns = [x.lower() for x in df.columns]
        
        if 'macd_12_26_9' not in df.columns:
            return JsonResponse({'error': 'MACD calculation failed. Please select a longer period.'})
        
        dates = [date.strftime('%Y-%m-%d') for date in df.index]
        
        chart_data = {
            'ticker': ticker,
            'dates': dates,
            'macd': [round(val, 4) if pd.notna(val) else None for val in df['macd_12_26_9']],
            'signal': [round(val, 4) if pd.notna(val) else None for val in df['macds_12_26_9']],
            'histogram': [round(val, 4) if pd.notna(val) else None for val in df['macdh_12_26_9']],
            'open': [round(val, 2) if pd.notna(val) else None for val in df['open']],
            'high': [round(val, 2) if pd.notna(val) else None for val in df['high']],
            'low': [round(val, 2) if pd.notna(val) else None for val in df['low']],
            'close': [round(val, 2) if pd.notna(val) else None for val in df['close']],
            'ema_20': [round(val, 2) if pd.notna(val) else None for val in ema_20]
        }
        
        return JsonResponse({'chart_data': chart_data})
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=400)

@csrf_exempt
def get_interactive_chart(request):
    ticker = request.GET.get('ticker', 'BHP.AX')
    period = request.GET.get('period', '1y')
    try:
        df = yf.Ticker(ticker).history(period=period)
        
        if len(df) < 50:
            return JsonResponse({'error': 'Not enough data for analysis. Please select a longer period.'})
        
        # Calculate technical indicators
        df.ta.macd(close='Close', fast=12, slow=26, append=True)
        
        # Moving averages
        df['MA_20'] = df['Close'].rolling(20).mean()
        df['MA_50'] = df['Close'].rolling(50).mean()
        df['MA_100'] = df['Close'].rolling(100).mean()
        df['MA_200'] = df['Close'].rolling(200).mean()
        
        # Support and resistance levels
        high_period = 20
        low_period = 20
        df['Resistance'] = df['High'].rolling(high_period).max()
        df['Support'] = df['Low'].rolling(low_period).min()
        
        # Prepare data for Plotly
        dates = df.index.strftime('%Y-%m-%d').tolist()
        
        # Create interactive Plotly chart
        fig = make_subplots(
            rows=2, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.1,
            subplot_titles=(f'{ticker} Price Chart', 'MACD'),
            row_heights=[0.7, 0.3]
        )
        
        # Candlestick chart
        candlestick = go.Candlestick(
            x=dates,
            open=df['Open'],
            high=df['High'],
            low=df['Low'],
            close=df['Close'],
            name='Price',
            visible=True
        )
        fig.add_trace(candlestick, row=1, col=1)
        
        # Line chart (initially hidden)
        line_chart = go.Scatter(
            x=dates,
            y=df['Close'],
            mode='lines',
            name='Close Price',
            line=dict(color='blue', width=2),
            visible=False
        )
        fig.add_trace(line_chart, row=1, col=1)
        
        # Moving averages
        colors = ['orange', 'red', 'green', 'purple']
        mas = [('MA_20', '20-day MA'), ('MA_50', '50-day MA'), ('MA_100', '100-day MA'), ('MA_200', '200-day MA')]
        
        for i, (ma_col, ma_name) in enumerate(mas):
            if ma_col in df.columns:
                fig.add_trace(go.Scatter(
                    x=dates,
                    y=df[ma_col],
                    mode='lines',
                    name=ma_name,
                    line=dict(color=colors[i], width=1.5),
                    visible=True
                ), row=1, col=1)
        
        # Support and resistance lines
        fig.add_trace(go.Scatter(
            x=dates,
            y=df['Resistance'],
            mode='lines',
            name='Resistance',
            line=dict(color='red', width=1, dash='dash'),
            visible=True
        ), row=1, col=1)
        
        fig.add_trace(go.Scatter(
            x=dates,
            y=df['Support'],
            mode='lines',
            name='Support',
            line=dict(color='green', width=1, dash='dash'),
            visible=True
        ), row=1, col=1)
        
        # MACD indicators - use correct column names
        macd_col = 'MACD_12_26_9'
        signal_col = 'MACDs_12_26_9'
        hist_col = 'MACDh_12_26_9'  # Note: lowercase 'h'
        
        if macd_col in df.columns and signal_col in df.columns and hist_col in df.columns:
            fig.add_trace(go.Scatter(
                x=dates,
                y=df[macd_col],
                mode='lines',
                name='MACD',
                line=dict(color='blue', width=2)
            ), row=2, col=1)
            
            fig.add_trace(go.Scatter(
                x=dates,
                y=df[signal_col],
                mode='lines',
                name='Signal',
                line=dict(color='red', width=2)
            ), row=2, col=1)
            
            # MACD Histogram
            colors_hist = ['green' if val >= 0 else 'red' for val in df[hist_col]]
            fig.add_trace(go.Bar(
                x=dates,
                y=df[hist_col],
                name='Histogram',
                marker_color=colors_hist
            ), row=2, col=1)
        
        # Update layout with comprehensive controls
        total_traces = len(fig.data)
        
        fig.update_layout(
            title=f'{ticker} Interactive Chart - Hover for Values, Zoom & Pan Enabled',
            xaxis_title='Date',
            yaxis_title='Price ($)',
            height=700,
            showlegend=True,
            hovermode='x unified',
            updatemenus=[
                {
                    'buttons': [
                        {
                            'label': 'Candlesticks',
                            'method': 'update',
                            'args': [{'visible': [True, False] + [True] * (total_traces - 2)}]
                        },
                        {
                            'label': 'Line Chart',
                            'method': 'update', 
                            'args': [{'visible': [False, True] + [True] * (total_traces - 2)}]
                        }
                    ],
                    'direction': 'down',
                    'showactive': True,
                    'x': 0.02,
                    'xanchor': 'left',
                    'y': 1.02,
                    'yanchor': 'top'
                },
                {
                    'buttons': [
                        {
                            'label': 'All MAs',
                            'method': 'restyle',
                            'args': [{'visible': True}, [2, 3, 4, 5]]  # MA traces
                        },
                        {
                            'label': 'Hide MAs',
                            'method': 'restyle',
                            'args': [{'visible': False}, [2, 3, 4, 5]]
                        }
                    ],
                    'direction': 'down',
                    'showactive': True,
                    'x': 0.15,
                    'xanchor': 'left',
                    'y': 1.02,
                    'yanchor': 'top'
                },
                {
                    'buttons': [
                        {
                            'label': 'Show S/R',
                            'method': 'restyle',
                            'args': [{'visible': True}, [6, 7]]  # Support/Resistance traces
                        },
                        {
                            'label': 'Hide S/R',
                            'method': 'restyle',
                            'args': [{'visible': False}, [6, 7]]
                        }
                    ],
                    'direction': 'down',
                    'showactive': True,
                    'x': 0.28,
                    'xanchor': 'left',
                    'y': 1.02,
                    'yanchor': 'top'
                }
            ]
        )
        
        # Add range selector and improve interactivity
        fig.update_layout(
            xaxis=dict(
                rangeselector=dict(
                    buttons=list([
                        dict(count=1, label="1M", step="month", stepmode="backward"),
                        dict(count=3, label="3M", step="month", stepmode="backward"),
                        dict(count=6, label="6M", step="month", stepmode="backward"),
                        dict(count=1, label="1Y", step="year", stepmode="backward"),
                        dict(step="all")
                    ]),
                    x=0.02,
                    y=0.9
                ),
                rangeslider=dict(visible=False),
                type="date"
            ),
            # Improve hover information
            hoverlabel=dict(
                bgcolor="white",
                font_size=12,
                font_family="Arial"
            )
        )
        
        # Update y-axis for better price display
        fig.update_yaxes(title_text="Price ($)", row=1, col=1)
        fig.update_yaxes(title_text="MACD", row=2, col=1)
        
        # Add annotations for key features
        fig.add_annotation(
            text="💡 Use buttons above to toggle chart type, moving averages, and support/resistance lines",
            xref="paper", yref="paper",
            x=0.5, y=-0.15,
            showarrow=False,
            font=dict(size=10, color="gray")
        )
        
        # Convert to JSON
        chart_json = json.dumps(fig, cls=plotly.utils.PlotlyJSONEncoder)
        
        return JsonResponse({'chart_html': chart_json})
        
    except Exception as e:
        import traceback
        error_details = f"Error: {str(e)}\nColumns available: {list(df.columns) if 'df' in locals() else 'DataFrame not created'}"
        return JsonResponse({'error': error_details}, status=400)

# Global progress tracking
analysis_progress = {'current': 0, 'total': 0, 'status': 'idle'}

# Cache for top signal scores
cached_signal_scores = {'data': None, 'timestamp': None}

# Cache for stock data to reduce API calls
stock_data_cache = {}
CACHE_DURATION = 300  # 5 minutes

def get_cached_stock_data(ticker, period='1d'):
    """Get stock data with caching"""
    cache_key = f"{ticker}_{period}"
    current_time = time.time()
    
    if cache_key in stock_data_cache:
        cached_data, timestamp = stock_data_cache[cache_key]
        if current_time - timestamp < CACHE_DURATION:
            return cached_data
    
    try:
        add_delay()
        data = yf.Ticker(ticker).history(period=period)
        stock_data_cache[cache_key] = (data, current_time)
        return data
    except Exception as e:
        if cache_key in stock_data_cache:
            return stock_data_cache[cache_key][0]
        return pd.DataFrame()

@csrf_exempt
def get_analysis_progress(request):
    return JsonResponse(analysis_progress)

@csrf_exempt
def get_suggested_buys(request):
    global analysis_progress, cached_signal_scores
    
    # Check if we should use cached data
    force_refresh = request.GET.get('refresh', 'false').lower() == 'true'
    
    if not force_refresh and cached_signal_scores['data'] is not None:
        # Check if cache is still valid (less than 1 hour old)
        if cached_signal_scores['timestamp'] and datetime.now() - cached_signal_scores['timestamp'] < timedelta(hours=1):
            return JsonResponse({'suggested_buys': cached_signal_scores['data']})
    
    tickers = ['A200.AX', 'A2M.AX', 'AAI.AX', 'ABB.AX', 'ABG.AX', 'ACDC.AX', 'ACF.AX', 'ACL.AX', 'AD8.AX', 'ADH.AX', 'ADT.AX', 'AEF.AX', 'AFG.AX', 'AFI.AX', 'AGL.AX', 'AGX1.AX', 'AIA.AX', 'ALD.AX', 'ALL.AX', 'ALQ.AX', 'ALX.AX', 'AMC.AX', 'AMP.AX', 'ANN.AX', 'ANZ.AX', 'AOF.AX', 'AOV.AX', 'APA.AX', 'APE.AX', 'ARB.AX', 'ARF.AX', 'ARG.AX', 'ASB.AX', 'ASG.AX', 'ASIA.AX', 'ASK.AX', 'ASX.AX', 'AUB.AX', 'AVH.AX', 'AVR.AX', 'AX1.AX', 'AZJ.AX', 'BAP.AX', 'BBN.AX', 'BBOZ.AX', 'BBUS.AX', 'BEAR.AX', 'BEN.AX', 'BGA.AX', 'BGL.AX', 'BHP.AX', 'BKW.AX', 'BMN.AX', 'BNDS.AX', 'BOE.AX', 'BOQ.AX', 'BPT.AX', 'BRG.AX', 'BSL.AX', 'BWP.AX', 'BXB.AX', 'CAR.AX', 'CBA.AX', 'CCP.AX', 'CDA.AX', 'CDP.AX', 'CGF.AX', 'CGS.AX', 'CHC.AX', 'CHN.AX', 'CIA.AX', 'CIP.AX', 'CKF.AX', 'CLW.AX', 'CMM.AX', 'CNI.AX', 'CNU.AX', 'COF.AX', 'COH.AX', 'COL.AX', 'CPU.AX', 'CQE.AX', 'CQR.AX', 'CRYP.AX', 'CSC.AX', 'CSL.AX', 'CTD.AX', 'CTT.AX', 'CU6.AX', 'CUV.AX', 'CVC.AX', 'CWY.AX', 'CYC.AX', 'D2O.AX', 'DACE.AX', 'DBI.AX', 'DDR.AX', 'DGCE.AX', 'DHHF.AX', 'DJRE.AX', 'DMP.AX', 'DOW.AX', 'DRR.AX', 'DTL.AX', 'DUG.AX', 'DUR.AX', 'DVP.AX', 'DXI.AX', 'DXS.AX', 'DYL.AX', 'EBO.AX', 'EDV.AX', 'ELD.AX', 'EMR.AX', 'EOS.AX', 'ETHI.AX', 'EVN.AX', 'EVT.AX', 'FANG.AX', 'FBU.AX', 'FEMX.AX', 'FID.AX', 'FLT.AX', 'FMG.AX', 'FPH.AX', 'FPR.AX', 'GDF.AX', 'GEM.AX', 'GGUS.AX', 'GLOB.AX', 'GMD.AX', 'GMG.AX', 'GMVW.AX', 'GNC.AX', 'GOLD.AX', 'GOR.AX', 'GOZ.AX', 'GPT.AX', 'GRNV.AX', 'GTK.AX', 'GWA.AX', 'GYG.AX', 'HACK.AX', 'HDN.AX', 'HLI.AX', 'HLO.AX', 'HLS.AX', 'HM1.AX', 'HMC.AX', 'HSN.AX', 'HUB.AX', 'HVN.AX', 'HYGG.AX', 'IAF.AX', 'IAG.AX', 'IDX.AX', 'IEL.AX', 'IEM.AX', 'IFL.AX', 'IFM.AX', 'IFT.AX', 'IGL.AX', 'IGO.AX', 'IIGF.AX', 'ILU.AX', 'IMD.AX', 'INA.AX', 'ING.AX', 'IOO.AX', 'IOZ.AX', 'IPH.AX', 'IPX.AX', 'IRE.AX', 'IVV.AX', 'IXJ.AX', 'JBH.AX', 'JDO.AX', 'JEPI.AX', 'JHX.AX', 'JIN.AX', 'JLG.AX', 'JPEQ.AX', 'KAR.AX', 'KCN.AX', 'KGN.AX', 'KLS.AX', 'KSL.AX', 'LGI.AX', 'LGL.AX', 'LIC.AX', 'LLC.AX', 'LNAS.AX', 'LNW.AX', 'LOV.AX', 'LPGD.AX', 'LSF.AX', 'LYC.AX', 'MAC.AX', 'MAET.AX', 'MAF.AX', 'MAQ.AX', 'MAU.AX', 'MFG.AX', 'MGH.AX', 'MGOC.AX', 'MGR.AX', 'MIN.AX', 'MMS.AX', 'MND.AX', 'MOAT.AX', 'MP1.AX', 'MPL.AX', 'MQAE.AX', 'MQG.AX', 'MSB.AX', 'MSTR.AX', 'MTS.AX', 'MVF.AX', 'MVW.AX', 'MYS.AX', 'NAB.AX', 'NAN.AX', 'NCK.AX', 'NDQ.AX', 'NEC.AX', 'NEM.AX', 'NEU.AX', 'NHC.AX', 'NHF.AX', 'NSR.AX', 'NST.AX', 'NUF.AX', 'NWH.AX', 'NWL.AX', 'NWS.AX', 'NXG.AX', 'NXL.AX', 'NXT.AX', 'OBL.AX', 'OFX.AX', 'OML.AX', 'OPT.AX', 'ORA.AX', 'ORG.AX', 'ORI.AX', 'PDN.AX', 'PEN.AX', 'PFP.AX', 'PIXX.AX', 'PLS.AX', 'PME.AX', 'PMV.AX', 'PNI.AX', 'PNV.AX', 'PPT.AX', 'PRG.AX', 'PRN.AX', 'PRU.AX', 'PWH.AX', 'PWR.AX', 'PXA.AX', 'QAN.AX', 'QBE.AX', 'QRI.AX', 'QUAL.AX', 'QUB.AX', 'RCAP.AX', 'RDV.AX', 'RDX.AX', 'REA.AX', 'REG.AX', 'REH.AX', 'RFF.AX', 'RGN.AX', 'RHC.AX', 'RHI.AX', 'RIC.AX', 'RIO.AX', 'RMD.AX', 'RMS.AX', 'RRL.AX', 'RUL.AX', 'RWC.AX', 'S32.AX', 'SCG.AX', 'SDF.AX', 'SDR.AX', 'SEK.AX', 'SEMI.AX', 'SFC.AX', 'SFR.AX', 'SGH.AX', 'SGM.AX', 'SGP.AX', 'SHL.AX', 'SHV.AX', 'SIG.AX', 'SIQ.AX', 'SKC.AX', 'SLC.AX', 'SLX.AX', 'SMR.AX', 'SNAS.AX', 'SOL.AX', 'SPK.AX', 'SSM.AX', 'SST.AX', 'STO.AX', 'STW.AX', 'SUBD.AX', 'SUL.AX', 'SUN.AX', 'SVR.AX', 'SXE.AX', 'SYI.AX', 'TCL.AX', 'TECH.AX', 'THL.AX', 'TLC.AX', 'TLS.AX', 'TLX.AX', 'TNE.AX', 'TPG.AX', 'TPW.AX', 'TUA.AX', 'TWE.AX', 'URW.AX', 'VAP.AX', 'VAS.AX', 'VBTC.AX', 'VCX.AX', 'VDHG.AX', 'VEA.AX', 'VGS.AX', 'VHY.AX', 'VNT.AX', 'VSL.AX', 'VTS.AX', 'VUL.AX', 'WA1.AX', 'WAF.AX', 'WAM.AX', 'WBC.AX', 'WBT.AX', 'WCMQ.AX', 'WDS.AX', 'WEB.AX', 'WES.AX', 'WGN.AX', 'WGX.AX', 'WHC.AX', 'WOR.AX', 'WOW.AX', 'WPR.AX', 'WTC.AX', 'XARO.AX', 'XRO.AX', 'XYZ.AX', 'YAL.AX', 'ZIP.AX']
    
    # Initialize progress
    analysis_progress['current'] = 0
    analysis_progress['total'] = len(tickers)
    analysis_progress['status'] = 'analyzing'
    
    try:
        all_stocks = []
        for i, ticker in enumerate(tickers):
            try:
                # Update progress
                analysis_progress['current'] = i + 1
                
                stock = yf.Ticker(ticker)
                hist = stock.history(period='2d')
                if len(hist) >= 2:
                    current_price = hist['Close'].iloc[-1]
                    prev_price = hist['Close'].iloc[-2]
                    change_pct = ((current_price - prev_price) / prev_price) * 100
                    
                    stock_data = {
                        'ticker': ticker.replace('.AX', ''),
                        'price': round(current_price, 2),
                        'change': round(change_pct, 2)
                    }
                    
                    # Get comprehensive signal values
                    try:
                        signals = calculate_signal_values(ticker)
                        if signals and signals.get('signal_score'):
                            stock_data.update(signals)
                    except:
                        pass
                    
                    all_stocks.append(stock_data)
            except:
                continue
        
        # Mark as complete
        analysis_progress['status'] = 'complete'
        
        # Sort by composite score and return top 10
        all_stocks.sort(key=lambda x: x.get('signal_score', 0), reverse=True)
        top_stocks = all_stocks[:10]
        
        # Cache the results
        cached_signal_scores['data'] = top_stocks
        cached_signal_scores['timestamp'] = datetime.now()
        
        return JsonResponse({'suggested_buys': top_stocks})
        
    except Exception as e:
        analysis_progress['status'] = 'error'
        return JsonResponse({'error': str(e)}, status=400)

def get_analyst_data(ticker):
    """Fetch analyst recommendations and price targets from web sources"""
    try:
        # Remove .AX suffix for web searches
        clean_ticker = ticker.replace('.AX', '')
        
        # Try to get analyst data from Yahoo Finance
        stock = yf.Ticker(ticker)
        info = stock.info
        
        analyst_data = {
            'recommendations': [],
            'price_targets': {},
            'analyst_count': 0,
            'consensus': 'N/A'
        }
        
        # Get basic analyst info from yfinance
        if 'recommendationKey' in info:
            analyst_data['consensus'] = info['recommendationKey'].upper()
        
        if 'targetMeanPrice' in info and info['targetMeanPrice']:
            analyst_data['price_targets']['mean'] = round(info['targetMeanPrice'], 2)
        
        if 'targetHighPrice' in info and info['targetHighPrice']:
            analyst_data['price_targets']['high'] = round(info['targetHighPrice'], 2)
            
        if 'targetLowPrice' in info and info['targetLowPrice']:
            analyst_data['price_targets']['low'] = round(info['targetLowPrice'], 2)
            
        if 'numberOfAnalystOpinions' in info and info['numberOfAnalystOpinions']:
            analyst_data['analyst_count'] = info['numberOfAnalystOpinions']
        
        # Try to get recommendations summary
        try:
            recommendations = stock.recommendations
            if recommendations is not None and not recommendations.empty:
                recent_recs = recommendations.tail(5)
                for _, rec in recent_recs.iterrows():
                    analyst_data['recommendations'].append({
                        'date': rec.name.strftime('%Y-%m-%d') if hasattr(rec.name, 'strftime') else str(rec.name),
                        'firm': rec.get('Firm', 'Unknown'),
                        'action': rec.get('To Grade', rec.get('Action', 'N/A')),
                        'rating': rec.get('To Grade', 'N/A')
                    })
        except:
            pass
            
        return analyst_data
        
    except Exception as e:
        return {
            'recommendations': [],
            'price_targets': {},
            'analyst_count': 0,
            'consensus': 'N/A',
            'error': str(e)
        }

@csrf_exempt
def get_stock_details(request):
    """Get comprehensive stock details including all technical indicators and analyst data"""
    ticker = request.GET.get('ticker', 'BHP.AX')
    
    try:
        # Get stock data
        stock = yf.Ticker(ticker)
        hist = stock.history(period='1y')
        info = stock.info
        
        if len(hist) < 50:
            return JsonResponse({'error': 'Insufficient data for analysis'}, status=400)
        
        # Calculate all technical indicators
        df = hist.copy()
        df.ta.macd(close='Close', fast=12, slow=26, append=True)
        df.ta.rsi(close='Close', append=True)
        df.ta.bbands(close='Close', append=True)
        df.ta.stoch(append=True)
        df.ta.adx(append=True)
        df.ta.cci(append=True)
        df.ta.willr(append=True)
        
        # Moving averages
        df['EMA_20'] = df['Close'].ewm(span=20).mean()
        df['EMA_50'] = df['Close'].ewm(span=50).mean()
        df['SMA_200'] = df['Close'].rolling(200).mean()
        df['SMA_50'] = df['Close'].rolling(50).mean()
        
        # Get latest values
        latest = df.iloc[-1]
        prev = df.iloc[-2]
        
        # Basic price info
        current_price = latest['Close']
        prev_price = prev['Close']
        change_pct = ((current_price - prev_price) / prev_price) * 100
        
        # Volume analysis
        avg_volume_20 = df['Volume'].rolling(20).mean().iloc[-1]
        avg_volume_50 = df['Volume'].rolling(50).mean().iloc[-1]
        volume_ratio = latest['Volume'] / avg_volume_20 if avg_volume_20 > 0 else 1
        
        # Technical indicators
        technical_data = {
            'price': round(current_price, 2),
            'change': round(change_pct, 2),
            'volume': int(latest['Volume']),
            'avg_volume_20': int(avg_volume_20) if pd.notna(avg_volume_20) else 0,
            'volume_ratio': round(volume_ratio, 2),
            
            # MACD
            'macd_line': round(latest.get('MACD_12_26_9', 0), 4),
            'macd_signal': round(latest.get('MACDs_12_26_9', 0), 4),
            'macd_histogram': round(latest.get('MACDh_12_26_9', 0), 4),
            
            # RSI
            'rsi': round(latest.get('RSI_14', 50), 1),
            
            # Stochastic
            'stoch_k': round(latest.get('STOCHk_14_3_3', 50), 1),
            'stoch_d': round(latest.get('STOCHd_14_3_3', 50), 1),
            
            # ADX (trend strength)
            'adx': round(latest.get('ADX_14', 25), 1),
            'adx_plus': round(latest.get('DMP_14', 25), 1),
            'adx_minus': round(latest.get('DMN_14', 25), 1),
            
            # CCI
            'cci': round(latest.get('CCI_14_0.015', 0), 1),
            
            # Williams %R
            'williams_r': round(latest.get('WILLR_14', -50), 1),
            
            # Bollinger Bands
            'bb_upper': round(latest.get('BBU_20_2.0', current_price), 2),
            'bb_middle': round(latest.get('BBM_20_2.0', current_price), 2),
            'bb_lower': round(latest.get('BBL_20_2.0', current_price), 2),
            'bb_position': round(((current_price - latest.get('BBL_20_2.0', current_price)) / 
                                (latest.get('BBU_20_2.0', current_price) - latest.get('BBL_20_2.0', current_price)) * 100), 1) 
                                if latest.get('BBU_20_2.0', 0) != latest.get('BBL_20_2.0', 0) else 50,
            
            # Moving Averages
            'ema_20': round(latest.get('EMA_20', current_price), 2),
            'ema_50': round(latest.get('EMA_50', current_price), 2),
            'sma_50': round(latest.get('SMA_50', current_price), 2),
            'sma_200': round(latest.get('SMA_200', current_price), 2),
            
            # Price vs Moving Averages
            'price_vs_ema20': round(((current_price - latest.get('EMA_20', current_price)) / latest.get('EMA_20', current_price) * 100), 2),
            'price_vs_ema50': round(((current_price - latest.get('EMA_50', current_price)) / latest.get('EMA_50', current_price) * 100), 2),
            'price_vs_sma200': round(((current_price - latest.get('SMA_200', current_price)) / latest.get('SMA_200', current_price) * 100), 2),
            
            # Momentum
            'momentum_5d': round(((current_price - df['Close'].iloc[-6]) / df['Close'].iloc[-6] * 100), 2) if len(df) >= 6 else 0,
            'momentum_20d': round(((current_price - df['Close'].iloc[-21]) / df['Close'].iloc[-21] * 100), 2) if len(df) >= 21 else 0,
        }
        
        # Get composite signal score
        signals = calculate_signal_values(ticker)
        if signals:
            technical_data.update(signals)
        
        # Get company info
        company_info = {
            'name': info.get('longName', ticker),
            'sector': info.get('sector', 'N/A'),
            'industry': info.get('industry', 'N/A'),
            'market_cap': info.get('marketCap', 0),
            'pe_ratio': info.get('trailingPE', 0),
            'dividend_yield': info.get('dividendYield', 0),
            'beta': info.get('beta', 0),
            '52w_high': info.get('fiftyTwoWeekHigh', 0),
            '52w_low': info.get('fiftyTwoWeekLow', 0)
        }
        
        # Get analyst data
        analyst_data = get_analyst_data(ticker)
        
        return JsonResponse({
            'ticker': ticker,
            'technical': technical_data,
            'company': company_info,
            'analyst': analyst_data
        })
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=400)

# Portfolio simulation
@csrf_exempt
def get_portfolio(request):
    from .models import Portfolio, Position
    portfolio, created = Portfolio.objects.get_or_create(id=1)
    positions = Position.objects.filter(portfolio=portfolio)
    
    portfolio_data = []
    total_value = portfolio.cash
    
    for pos in positions:
        try:
            hist = get_cached_stock_data(pos.ticker + '.AX', '1d')
            if len(hist) == 0:
                continue
            current_price = hist['Close'].iloc[-1]
            
            position_value = pos.quantity * current_price
            total_value += position_value
            
            change_since_purchase = ((current_price - pos.purchase_price) / pos.purchase_price) * 100
            
            # Get signal values
            signals = calculate_signal_values(pos.ticker + '.AX')
            
            position_data = {
                'ticker': pos.ticker,
                'quantity': pos.quantity,
                'purchase_price': round(pos.purchase_price, 2),
                'current_price': round(current_price, 2),
                'position_value': round(position_value, 2),
                'change_since_purchase': round(change_since_purchase, 2),
                'purchase_date': pos.purchase_date.strftime('%Y-%m-%d')
            }
            
            if signals:
                position_data.update(signals)
            
            portfolio_data.append(position_data)
        except:
            continue
    
    return JsonResponse({
        'cash': round(portfolio.cash, 2),
        'total_value': round(total_value, 2),
        'positions': portfolio_data
    })

@csrf_exempt
def buy_stock(request):
    from .models import Portfolio, Position
    
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=400)
    
    try:
        data = json.loads(request.body)
        ticker = data['ticker'].upper().replace('.AX', '')
        quantity = int(data['quantity'])
        
        if quantity <= 0:
            return JsonResponse({'error': 'Quantity must be positive'}, status=400)
        
        # Get current price
        stock = yf.Ticker(ticker + '.AX')
        current_price = stock.history(period='1d')['Close'].iloc[-1]
        
        total_cost = (quantity * current_price) + 5  # $5 brokerage
        
        portfolio, created = Portfolio.objects.get_or_create(id=1)
        
        if portfolio.cash < total_cost:
            return JsonResponse({'error': 'Insufficient funds'}, status=400)
        
        # Execute trade
        portfolio.cash -= total_cost
        portfolio.save()
        
        # Combine with existing position if exists
        existing_position = Position.objects.filter(portfolio=portfolio, ticker=ticker).first()
        if existing_position:
            # Calculate weighted average price
            total_shares = existing_position.quantity + quantity
            total_value = (existing_position.quantity * existing_position.purchase_price) + (quantity * current_price)
            avg_price = total_value / total_shares
            
            existing_position.quantity = total_shares
            existing_position.purchase_price = avg_price
            existing_position.save()
        else:
            Position.objects.create(
                portfolio=portfolio,
                ticker=ticker,
                quantity=quantity,
                purchase_price=current_price
            )
        
        return JsonResponse({'success': True, 'remaining_cash': round(portfolio.cash, 2)})
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=400)

@csrf_exempt
def sell_stock(request):
    from .models import Portfolio, Position
    
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=400)
    
    try:
        data = json.loads(request.body)
        ticker = data['ticker'].upper().replace('.AX', '')
        quantity = int(data['quantity'])
        
        print(f"DEBUG: Sell request - ticker: {ticker}, quantity: {quantity}")
        
        portfolio = Portfolio.objects.get(id=1)
        position = Position.objects.filter(portfolio=portfolio, ticker=ticker).first()
        
        if not position:
            print(f"DEBUG: No position found for {ticker}")
            return JsonResponse({'error': f'No position found for {ticker}'}, status=400)
        
        print(f"DEBUG: Current position - ticker: {position.ticker}, quantity: {position.quantity}")
        
        if position.quantity < quantity:
            print(f"DEBUG: Insufficient shares - requested: {quantity}, available: {position.quantity}")
            return JsonResponse({'error': f'Insufficient shares. You have {position.quantity} shares, trying to sell {quantity}'}, status=400)
        
        # Get current price
        stock = yf.Ticker(ticker + '.AX')
        current_price = stock.history(period='1d')['Close'].iloc[-1]
        
        total_proceeds = (quantity * current_price) - 5  # $5 brokerage
        
        print(f"DEBUG: Selling {quantity} shares at ${current_price:.2f} each, total proceeds: ${total_proceeds:.2f}")
        
        # Execute trade
        portfolio.cash += total_proceeds
        portfolio.save()
        
        if position.quantity == quantity:
            print(f"DEBUG: Selling all shares, deleting position")
            position.delete()
        else:
            print(f"DEBUG: Partial sale, updating position from {position.quantity} to {position.quantity - quantity}")
            position.quantity -= quantity
            position.save()
        
        print(f"DEBUG: Sale completed successfully, remaining cash: ${portfolio.cash:.2f}")
        return JsonResponse({
            'success': True, 
            'remaining_cash': round(portfolio.cash, 2),
            'sold_quantity': quantity,
            'sold_ticker': ticker
        })
        
    except Exception as e:
        print(f"DEBUG: Error in sell_stock: {str(e)}")
        return JsonResponse({'error': str(e)}, status=400)

@csrf_exempt
def reset_portfolio(request):
    from .models import Portfolio, Position
    
    if request.method != 'POST':
        return JsonResponse({'error': 'POST required'}, status=400)
    
    try:
        portfolio, created = Portfolio.objects.get_or_create(id=1)
        portfolio.cash = 10000.0
        portfolio.save()
        
        Position.objects.filter(portfolio=portfolio).delete()
        
        return JsonResponse({'success': True, 'cash': 10000.0})
        
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=400)

@csrf_exempt
def get_trade_preview(request):
    ticker = request.GET.get('ticker', '').upper().replace('.AX', '')
    quantity = int(request.GET.get('quantity', 0))
    action = request.GET.get('action', 'buy')  # buy or sell
    
    try:
        stock = yf.Ticker(ticker + '.AX')
        current_price = stock.history(period='1d')['Close'].iloc[-1]
        
        if action == 'buy':
            total_cost = (quantity * current_price) + 5
            return JsonResponse({
                'cost': round(total_cost, 2),
                'price_per_share': round(current_price, 2),
                'brokerage': 5
            })
        else:  # sell
            total_proceeds = (quantity * current_price) - 5
            return JsonResponse({
                'proceeds': round(total_proceeds, 2),
                'price_per_share': round(current_price, 2),
                'brokerage': 5
            })
            
    except Exception as e:
        return JsonResponse({'error': str(e)}, status=400)

# Backtesting simulation
stock_data_cache = {}

def get_cached_stock_data(ticker, period):
    """Cache stock data to avoid repeated API calls"""
    cache_key = f"{ticker}_{period}"
    if cache_key not in stock_data_cache:
        try:
            stock_data_cache[cache_key] = yf.Ticker(ticker).history(period=period)
        except:
            stock_data_cache[cache_key] = pd.DataFrame()
    return stock_data_cache[cache_key]

def calculate_signal_values_for_date(ticker, date):
    """Calculate signal values for a specific date (used in backtesting)"""
    try:
        end_date = date + timedelta(days=1)
        start_date = date - timedelta(days=200)
        
        df = yf.Ticker(ticker).history(start=start_date, end=end_date)
        if len(df) < 50:
            return None
            
        # Calculate indicators
        df.ta.macd(close='Close', fast=12, slow=26, append=True)
        df.ta.rsi(close='Close', append=True)
        
        if len(df) == 0:
            return None
            
        latest = df.iloc[-1]
        price = latest['Close']
        
        # Simple signal calculation for backtesting
        macd_hist = latest.get('MACDh_12_26_9', 0)
        rsi = latest.get('RSI_14', 50)
        
        signal_score = 50
        if pd.notna(macd_hist) and macd_hist > 0:
            signal_score += 10
        if pd.notna(rsi) and 30 <= rsi <= 70:
            signal_score += 5
            
        sell_signal = 'HOLD'
        if signal_score < 40:
            sell_signal = 'WEAK_SELL'
        elif signal_score < 30:
            sell_signal = 'STRONG_SELL'
            
        return {
            'price': price,
            'signal_score': signal_score,
            'sell_signal': sell_signal
        }
    except:
        return None

def run_backtest(request):
    """Run comprehensive ASX 200 backtesting simulation"""
    def generate_backtest():
        try:
            # 1 year backtest with ASX 200 tickers
            start_date = datetime.now() - timedelta(days=365)
            end_date = datetime.now()
            
            cash = 10000.0
            positions = {}
            
            # ASX 200 sample tickers
            tickers = ['A200.AX', 'A2M.AX', 'AAI.AX', 'ABB.AX', 'ABG.AX', 'ACDC.AX', 'ACF.AX', 'ACL.AX', 'AD8.AX', 'ADH.AX',
                      'ADT.AX', 'AEF.AX', 'AFG.AX', 'AFI.AX', 'AGL.AX', 'AGX1.AX', 'AIA.AX', 'ALD.AX', 'ALL.AX', 'ALQ.AX',
                      'ALX.AX', 'AMC.AX', 'AMP.AX', 'ANN.AX', 'ANZ.AX', 'AOF.AX', 'AOV.AX', 'APA.AX', 'APE.AX', 'ARB.AX',
                      'ARF.AX', 'ARG.AX', 'ASB.AX', 'ASG.AX', 'ASIA.AX', 'ASK.AX', 'ASX.AX', 'AUB.AX', 'AVH.AX', 'AVR.AX',
                      'AX1.AX', 'AZJ.AX', 'BAP.AX', 'BBN.AX', 'BEN.AX', 'BGA.AX', 'BGL.AX', 'BHP.AX', 'BKW.AX', 'BMN.AX',
                      'BOE.AX', 'BOQ.AX', 'BPT.AX', 'BRG.AX', 'BSL.AX', 'BWP.AX', 'BXB.AX', 'CAR.AX', 'CBA.AX', 'CCP.AX',
                      'CDA.AX', 'CDP.AX', 'CGF.AX', 'CGS.AX', 'CHC.AX', 'CHN.AX', 'CIA.AX', 'CIP.AX', 'CKF.AX', 'CLW.AX',
                      'CMM.AX', 'CNI.AX', 'CNU.AX', 'COF.AX', 'COH.AX', 'COL.AX', 'CPU.AX', 'CQE.AX', 'CQR.AX', 'CSC.AX',
                      'CSL.AX', 'CTD.AX', 'CTT.AX', 'CU6.AX', 'CUV.AX', 'CVC.AX', 'CWY.AX', 'CYC.AX', 'DBI.AX', 'DDR.AX',
                      'DMP.AX', 'DOW.AX', 'DRR.AX', 'DTL.AX', 'DUG.AX', 'DUR.AX', 'DVP.AX', 'DXI.AX', 'DXS.AX', 'DYL.AX',
                      'EBO.AX', 'EDV.AX', 'ELD.AX', 'EMR.AX', 'EOS.AX', 'EVN.AX', 'EVT.AX', 'FANG.AX', 'FBU.AX', 'FID.AX']
            
            yield f"data: {{\"type\": \"start\", \"message\": \"Starting ASX 200 backtest (1 year, {len(tickers)} stocks)\"}}\n\n"
            
            # Weekly simulation
            current_date = start_date
            week_count = 0
            total_weeks = int((end_date - start_date).days / 7)
            
            while current_date < end_date:
                week_count += 1
                
                yield f"data: {{\"type\": \"progress\", \"message\": \"Week {week_count}/{total_weeks} - {current_date.strftime('%Y-%m-%d')}\"}}\n\n"
                
                try:
                    # Check sell signals using composite score
                    for ticker in list(positions.keys()):
                        pos = positions[ticker]
                        try:
                            signals = calculate_signal_values_for_date(ticker, current_date)
                            if signals:
                                current_price = signals['price']
                                change_pct = ((current_price - pos['purchase_price']) / pos['purchase_price']) * 100
                                
                                # Sell if composite score indicates sell or stop loss
                                if signals['sell_signal'] in ['STRONG_SELL', 'WEAK_SELL'] or change_pct < -15:
                                    proceeds = (pos['quantity'] * current_price) - 5
                                    cash += proceeds
                                    
                                    sell_reason = signals['sell_signal'] if signals['sell_signal'] != 'HOLD' else 'STOP_LOSS'
                                    yield f"data: {{\"type\": \"trade\", \"action\": \"SELL\", \"ticker\": \"{ticker.replace('.AX', '')}\", \"quantity\": {pos['quantity']}, \"price\": {round(current_price, 2)}, \"change\": {round(change_pct, 1)}, \"score\": {signals['signal_score']}, \"reason\": \"{sell_reason}\", \"cash\": {round(cash, 2)}}}\n\n"
                                    
                                    del positions[ticker]
                        except:
                            continue
                    
                    # Find best opportunities and potentially swap positions
                    if cash > 2000 or len(positions) > 0:
                        # Analyze all potential stocks using composite score
                        opportunities = []
                        for ticker in tickers[:30]:  # Check more stocks
                            if ticker not in positions:
                                try:
                                    signals = calculate_signal_values_for_date(ticker, current_date)
                                    if signals and signals['signal_score'] > 55:
                                        opportunities.append((ticker, signals['signal_score'], signals['price']))
                                except:
                                    continue
                        
                        # Sort by composite score (best opportunities first)
                        opportunities.sort(key=lambda x: x[1], reverse=True)
                        
                        # If we have great opportunities, consider swapping
                        if opportunities and len(opportunities) > 0:
                            best_ticker, best_score, best_price = opportunities[0]
                            
                            # If we have max positions, consider swapping weakest for best
                            if len(positions) >= 5 and best_score > 65:
                                # Find weakest current position by composite score
                                weakest_ticker = None
                                weakest_score = float('inf')
                                
                                for ticker, pos in positions.items():
                                    try:
                                        signals = calculate_signal_values_for_date(ticker, current_date)
                                        if signals:
                                            # Consider swapping if current position has low score and new opportunity is much better
                                            if signals['signal_score'] < 50 and best_score > signals['signal_score'] + 15:
                                                if signals['signal_score'] < weakest_score:
                                                    weakest_score = signals['signal_score']
                                                    weakest_ticker = ticker
                                    except:
                                        continue
                                
                                # Execute swap if beneficial
                                if weakest_ticker and weakest_score < 50:
                                    pos = positions[weakest_ticker]
                                    try:
                                        weak_signals = calculate_signal_values_for_date(weakest_ticker, current_date)
                                        if weak_signals:
                                            sell_price = weak_signals['price']
                                            change_pct = ((sell_price - pos['purchase_price']) / pos['purchase_price']) * 100
                                            proceeds = (pos['quantity'] * sell_price) - 5
                                            cash += proceeds
                                            
                                            yield f"data: {{\"type\": \"trade\", \"action\": \"SWAP_SELL\", \"ticker\": \"{weakest_ticker.replace('.AX', '')}\", \"quantity\": {pos['quantity']}, \"price\": {round(sell_price, 2)}, \"change\": {round(change_pct, 1)}, \"score\": {weakest_score}, \"cash\": {round(cash, 2)}}}\n\n"
                                            
                                            del positions[weakest_ticker]
                                            
                                            # Buy the better opportunity
                                            quantity = int(proceeds / best_price)
                                            if quantity > 0 and cash >= (quantity * best_price + 5):
                                                cash -= (quantity * best_price + 5)
                                                positions[best_ticker] = {
                                                    'quantity': quantity,
                                                    'purchase_price': best_price,
                                                    'purchase_date': current_date
                                                }
                                                
                                                yield f"data: {{\"type\": \"trade\", \"action\": \"SWAP_BUY\", \"ticker\": \"{best_ticker.replace('.AX', '')}\", \"quantity\": {quantity}, \"price\": {round(best_price, 2)}, \"score\": {best_score}, \"cash\": {round(cash, 2)}}}\n\n"
                                    except:
                                        continue
                            
                            # Regular buy if we have space and cash
                            elif len(positions) < 5 and cash > 2000 and best_score > 60:
                                quantity = int(2000 / best_price)
                                if quantity > 0 and cash >= (quantity * best_price + 5):
                                    cash -= (quantity * best_price + 5)
                                    positions[best_ticker] = {
                                        'quantity': quantity,
                                        'purchase_price': best_price,
                                        'purchase_date': current_date
                                    }
                                    
                                    yield f"data: {{\"type\": \"trade\", \"action\": \"BUY\", \"ticker\": \"{best_ticker.replace('.AX', '')}\", \"quantity\": {quantity}, \"price\": {round(best_price, 2)}, \"score\": {best_score}, \"cash\": {round(cash, 2)}}}\n\n"
                    
                    # Weekly portfolio update
                    if week_count % 4 == 0:  # Monthly summary
                        portfolio_value = cash
                        for ticker, pos in positions.items():
                            try:
                                stock = yf.Ticker(ticker)
                                hist = stock.history(start=current_date, end=current_date + timedelta(days=3))
                                if len(hist) > 0:
                                    current_price = hist['Close'].iloc[-1]
                                    portfolio_value += pos['quantity'] * current_price
                            except:
                                continue
                        
                        total_return = ((portfolio_value - 10000) / 10000) * 100
                        yield f"data: {{\"type\": \"summary\", \"date\": \"{current_date.strftime('%Y-%m-%d')}\", \"positions\": {len(positions)}, \"cash\": {round(cash, 2)}, \"portfolio_value\": {round(portfolio_value, 2)}, \"return\": {round(total_return, 1)}}}\n\n"
                    
                except Exception as e:
                    yield f"data: {{\"type\": \"error\", \"message\": \"Week {week_count}: {str(e)[:50]}\"}}\n\n"
                
                current_date += timedelta(days=7)
            
            # Final results
            final_portfolio_value = cash
            for ticker, pos in positions.items():
                try:
                    stock = yf.Ticker(ticker)
                    hist = stock.history(start=end_date - timedelta(days=5), end=end_date)
                    if len(hist) > 0:
                        current_price = hist['Close'].iloc[-1]
                        final_portfolio_value += pos['quantity'] * current_price
                except:
                    continue
            
            total_return = ((final_portfolio_value - 10000) / 10000) * 100
            yield f"data: {{\"type\": \"complete\", \"start_value\": 10000, \"end_value\": {round(final_portfolio_value, 2)}, \"total_return\": {round(total_return, 1)}, \"positions\": {len(positions)}}}\n\n"
            
        except Exception as e:
            yield f"data: {{\"type\": \"error\", \"message\": \"Backtest failed: {str(e)}\"}}\n\n"
    
    return StreamingHttpResponse(generate_backtest(), content_type='text/plain')