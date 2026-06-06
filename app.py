import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import requests
import io

st.set_page_config(page_title="Nifty 200 RSI Momentum Tracker", layout="wide")

def calculate_rsi(series, period):
    """Calculates the Relative Strength Index using Wilder's Smoothing Method."""
    delta = series.diff()
    gain = delta.where(delta > 0, 0)
    loss = -delta.where(delta < 0, 0)
    avg_gain = gain.ewm(com=period - 1, adjust=False).mean()
    avg_loss = loss.ewm(com=period - 1, adjust=False).mean()
    # Safely handle division by zero for RSI calculation
    rs = np.divide(avg_gain, avg_loss, out=np.zeros_like(avg_gain), where=avg_loss != 0)
    return np.where(avg_loss == 0, 100, 100 - (100 / (1 + rs)))

@st.cache_data(ttl=3600)
def get_nifty200_tickers():
    try:
        # Adding headers to prevent 403 Forbidden error from NSE
        url = 'https://archives.nseindia.com/content/indices/ind_nifty200list.csv'
        headers = {'User-Agent': 'Mozilla/5.0'}
        response = requests.get(url, headers=headers)
        df = pd.read_csv(io.StringIO(response.text))
        return [f"{symbol}.NS" for symbol in df['Symbol']]
    except Exception:
        return ["RELIANCE.NS", "TCS.NS", "INFY.NS", "HDFCBANK.NS", "ICICIBANK.NS"]

@st.cache_data(ttl=86400)
def fetch_historical_data(tickers, start_date):
    # We download extra data (200 days) before the start date to ensure RSI stability
    download_start = (pd.to_datetime(start_date) - timedelta(days=200)).strftime('%Y-%m-%d')
    data = yf.download(tickers, start=download_start, interval="1d", group_by='ticker', progress=False)
    if data.empty:
        return None
    return data

def get_momentum_snapshot(data, tickers, target_date, progress_bar=None):
    results = []
    target_dt = pd.to_datetime(target_date)
    # Get the list of tickers actually present in the download
    available_tickers = data.columns.get_level_values(0).unique()
    total_tickers = len(tickers)

    for i, ticker in enumerate(tickers):
        if progress_bar:
            progress_bar.progress((i + 1) / total_tickers)
            
        try:
            if ticker not in available_tickers:
                continue
                
            df = data[ticker]['Close'].dropna()
            # Filter data up to target date and take enough for the longest RSI (66)
            df_slice = df[df.index <= target_dt].tail(150)
            
            if len(df_slice) < 66:
                continue
                
            rsi22 = calculate_rsi(df_slice, 22).iloc[-1]
            rsi44 = calculate_rsi(df_slice, 44).iloc[-1]
            rsi66 = calculate_rsi(df_slice, 66).iloc[-1]
            avg_rsi = (rsi22 + rsi44 + rsi66) / 3
            
            results.append({
                "Ticker": ticker,
                "Momentum_Score": avg_rsi,
                "Price": df_slice.iloc[-1]
            })
        except:
            continue
            
    return pd.DataFrame(results).sort_values(by="Momentum_Score", ascending=False)

st.title("📈 Nifty 200 RSI Momentum: Week-on-Week Tracker")
st.sidebar.header("Configuration")

# Date Inputs
default_date = datetime.now() - timedelta(days=1)
current_week = st.sidebar.date_input("Current Week Date", default_date)
previous_week = st.sidebar.date_input("Previous Week Date", current_week - timedelta(days=7))
top_n = st.sidebar.slider("Top N Stocks to Track", 10, 50, 30)

if current_week > datetime.now().date():
    st.warning("⚠️ You have selected a future date. yfinance only provides historical data.")

if st.button("Run Comparison Scanner"):
    tickers = get_nifty200_tickers()
    
    with st.spinner(f"Analyzing {len(tickers)} stocks..."):
        # Fetch data globally for all tickers
        full_data = fetch_historical_data(tickers, previous_week)
        
        if full_data is None or full_data.empty:
            st.error("No data found for the selected dates. Check if the dates are in the future or if the market was closed.")
            st.stop()
        
        # Get snapshots for both weeks
        progress_text = st.empty()
        progress_bar = st.progress(0)
        
        progress_text.text("Calculating current week momentum...")
        df_curr = get_momentum_snapshot(full_data, tickers, current_week, progress_bar)
        
        progress_text.text("Calculating previous week momentum...")
        df_prev = get_momentum_snapshot(full_data, tickers, previous_week, progress_bar)
        
        progress_bar.empty()
        progress_text.empty()
        
        if not df_curr.empty and not df_prev.empty:
            top_curr = df_curr.head(top_n)
            top_prev = df_prev.head(top_n)
            
            curr_tickers = set(top_curr['Ticker'])
            prev_tickers = set(top_prev['Ticker'])
            
            additions = curr_tickers - prev_tickers
            drops = prev_tickers - curr_tickers
            
            # Display Metrics
            col1, col2, col3 = st.columns(3)
            col1.metric("Additions", len(additions))
            col2.metric("Drops", len(drops))
            col3.metric("Unchanged", len(curr_tickers.intersection(prev_tickers)))
            
            # Show Changes
            res_col1, res_col2 = st.columns(2)
            
            with res_col1:
                st.subheader(f"✅ New Additions (Top {top_n})")
                if additions:
                    added_df = top_curr[top_curr['Ticker'].isin(additions)]
                    st.dataframe(added_df[['Ticker', 'Momentum_Score', 'Price']], hide_index=True)
                else:
                    st.write("No new additions this week.")
                    
            with res_col2:
                st.subheader(f"❌ Drops (Left Top {top_n})")
                if drops:
                    dropped_df = df_prev[df_prev['Ticker'].isin(drops)]
                    st.dataframe(dropped_df[['Ticker', 'Momentum_Score', 'Price']], hide_index=True)
                else:
                    st.write("No drops this week.")
            
            st.divider()
            st.subheader(f"Full Rankings for {current_week}")
            st.dataframe(df_curr, use_container_width=True)
        else:
            st.error("Could not fetch enough data for the selected dates.")

st.info("Note: The scanner calculates the average of RSI 22, 44, and 66 using Wilder's Smoothing Method.")