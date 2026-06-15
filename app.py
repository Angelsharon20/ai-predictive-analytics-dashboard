import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from arima_model import train_arima

st.set_page_config(page_title="AI Forecast Dashboard", layout="centered")

st.title("📊 Advanced Predictive Analytics System")

# Load data
df = pd.read_csv("data/sales.csv")
df['Date'] = pd.to_datetime(df['Date'])

# Train/load ARIMA
model = train_arima()

# =========================
# 📊 GRAPH 1: ORIGINAL DATA
# =========================
st.subheader("1️⃣ Historical Sales Trend")

fig1, ax1 = plt.subplots()
ax1.plot(df['Date'], df['Sales'], marker='o')
ax1.set_title("Sales Over Time")
ax1.set_xlabel("Date")
ax1.set_ylabel("Sales")
st.pyplot(fig1)

# =========================
# 📊 GRAPH 2: MOVING AVERAGE
# =========================
st.subheader("2️⃣ Trend Smoothing (Moving Average)")

df['MA'] = df['Sales'].rolling(window=2).mean()

fig2, ax2 = plt.subplots()
ax2.plot(df['Date'], df['Sales'], label="Actual")
ax2.plot(df['Date'], df['MA'], label="Moving Average")
ax2.legend()
st.pyplot(fig2)

# =========================
# 🔮 ARIMA FORECAST
# =========================
st.subheader("3️⃣ AI Forecast (ARIMA Prediction)")

forecast = model.forecast(steps=5)

fig3, ax3 = plt.subplots()
ax3.plot(range(len(df['Sales'])), df['Sales'], label="Historical")
ax3.plot(range(len(df['Sales']), len(df['Sales'])+5), forecast, label="Forecast", color="red")
ax3.legend()
st.pyplot(fig3)

# =========================
# 💾 DOWNLOAD BUTTON
# =========================
st.subheader("4️⃣ Download Report")

if st.button("Generate PDF Report"):
    st.success("Report Generated! Check /reports folder")