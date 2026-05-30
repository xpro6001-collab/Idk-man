import streamlit as st
import yfinance as yf
import pandas as pd
import plotly.graph_objects as go
from transformers import pipeline

# --- PAGE CONFIG ---
st.set_page_config(page_title="Google Stock Tracker", layout="wide")
st.title("📈 Google ($GOOGL) AI Predictor")

# --- DATA FETCHING ---
@st.cache_data
def get_data():
    ticker = yf.Ticker("GOOGL")
    df = ticker.history(period="1y")
    return df

data = get_data()

# --- SENTIMENT ANALYSIS (THE AI) ---
# We use FinBERT, a model trained specifically for financial news
@st.cache_resource
def load_sentiment_model():
    return pipeline("sentiment-analysis", model="ProsusAI/finbert")

sentiment_analyzer = load_sentiment_model()

# --- LAYOUT: SIDEBAR ---
st.sidebar.header("Settings")
days_to_plot = st.sidebar.slider("Days to view", 10, 365, 90)

# --- LAYOUT: MAIN DASHBOARD ---
col1, col2 = st.columns([2, 1])

with col1:
    st.subheader("Price History")
    fig = go.Figure(data=[go.Candlestick(x=data.index[-days_to_plot:],
                open=data['Open'][-days_to_plot:],
                high=data['High'][-days_to_plot:],
                low=data['Low'][-days_to_plot:],
                close=data['Close'][-days_to_plot:])])
    st.plotly_chart(fig, use_container_width=True)

with col2:
    st.subheader("AI Sentiment Analysis")
    # Example headlines (In a real app, you'd fetch these via NewsAPI)
    headlines = [
        "Google Cloud revenue surges 28%",
        "Antitrust lawsuit threatens Google's search dominance"
    ]
    
    results = sentiment_analyzer(headlines)
    
    for i, res in enumerate(results):
        label = res['label']
        score = res['score']
        st.write(f"**News {i+1}:** {headlines[i]}")
        st.info(f"Sentiment: {label} (Confidence: {score:.2%})")

# --- SIMPLE PREDICTION LOGIC ---
st.divider()
st.subheader("Potential Trend Prediction")
last_close = data['Close'].iloc[-1]
ma_50 = data['Close'].rolling(50).mean().iloc[-1]

if last_close > ma_50:
    st.success(f"**Bullish Trend:** Google is trading above its 50-day average (${ma_50:.2f}). Potential for a rise.")
else:
    st.warning(f"**Bearish Trend:** Google is trading below its 50-day average (${ma_50:.2f}). Potential for a fall.")

st.caption("Disclaimer: This is for educational purposes only. Not financial advice.")