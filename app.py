import streamlit as st
import numpy as np
import pandas as pd
import yfinance as yf
import os
import matplotlib.pyplot as plt
from datetime import date
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import LSTM, Dense, Dropout
from tensorflow.keras import backend as K

st.set_page_config(page_title="Stock Forecasting ", layout="wide")
st.title(" Stock Forecasting ")

st.sidebar.header("Configuration")

use_upload = st.sidebar.checkbox("Upload CSV instead of Yahoo", value=False)
if use_upload:
    uploaded_file = st.sidebar.file_uploader("Upload CSV with Date & Close columns", type=["csv"])
else:
    ticker = st.sidebar.text_input("Ticker (Yahoo)", value="AAPL")
    start_date = st.sidebar.date_input("Start date", value=date(2015, 1, 1))
    end_date = st.sidebar.date_input("End date", value=date.today())

DEFAULT_HORIZON = 15
DEFAULT_SEQ_LEN = 60
DEFAULT_EPOCHS = 80
DEFAULT_BATCH = 32

horizon = st.sidebar.number_input("Forecast horizon (days)", 1, 180, DEFAULT_HORIZON)
seq_len = st.sidebar.number_input("Sequence length (days)", 20, 200, DEFAULT_SEQ_LEN, step=5)
epochs = st.sidebar.number_input("Train epochs", 5, 200, DEFAULT_EPOCHS, step=5)
batch_size = st.sidebar.number_input("Batch size", 8, 256, DEFAULT_BATCH, step=8)

save_model_flag = st.sidebar.checkbox("Save model per ticker", value=True)
st.sidebar.markdown("---")
st.sidebar.write("Signal rule: Trend across forecast horizon (volatility-adjusted).")
signal_threshold_pct = st.sidebar.slider("Signal threshold (%)", 0.1, 20.0, 1.0, 0.1)
st.sidebar.write("BUY if trend ↑ threshold, SELL if trend ↓ threshold, else HOLD")
st.sidebar.markdown("---")
st.sidebar.write("Tip: For NSE use .NS (e.g., TCS.NS)")

def download_data_yf(ticker_str, start_dt, end_dt):
    try:
        ticker_obj = yf.Ticker(ticker_str)
        df = ticker_obj.history(
            start=start_dt.strftime("%Y-%m-%d"),
            end=end_dt.strftime("%Y-%m-%d"),
            interval="1d",
            auto_adjust=False,
            actions=True
        )
        # Auto-adjust splits
        if "Stock Splits" in df.columns and df["Stock Splits"].sum() > 0:
            split_events = df[df["Stock Splits"] != 0]["Stock Splits"]
            st.warning("⚠ Stock split detected — adjusting price automatically")
            st.write(split_events)
            for split_date, ratio in split_events.items():
                df.loc[df.index < split_date, ["Open","High","Low","Close"]] /= ratio
        df = df.drop(columns=["Dividends","Stock Splits"], errors="ignore")
        return df
    except Exception:
        return pd.DataFrame()

def add_indicators(df):
    df = df.copy()
    df["SMA_10"] = df["Close"].rolling(10).mean()
    df["SMA_20"] = df["Close"].rolling(20).mean()
    df["EMA_10"] = df["Close"].ewm(span=10, adjust=False).mean()
    delta = df["Close"].diff()
    up = delta.clip(lower=0).rolling(14).mean()
    down = -delta.clip(upper=0).rolling(14).mean()
    rs = up / (down + 1e-9)
    df["RSI"] = 100 - (100 / (1 + rs))
    df["Return"] = df["Close"].pct_change()
    return df.dropna()

def build_lstm(input_shape):
    model = Sequential([
        LSTM(128, return_sequences=True, input_shape=input_shape),
        Dropout(0.25),
        LSTM(64, return_sequences=False),
        Dropout(0.2),
        Dense(32, activation="relu"),
        Dense(1)
    ])
    model.compile(optimizer="adam", loss="mse")
    return model

def prepare_xy(scaled_arr, seq_length):
    X, y = [], []
    for i in range(seq_length, len(scaled_arr)):
        X.append(scaled_arr[i-seq_length:i])
        y.append(scaled_arr[i][0])
    return np.array(X), np.array(y)

def inverse_close_scaling(scaler_obj, arr):
    arr = np.array(arr).reshape(-1,1)
    dummy = np.zeros((len(arr), scaler_obj.n_features_in_))
    dummy[:,0] = arr[:,0]
    return scaler_obj.inverse_transform(dummy)[:,0]

if st.button("Run Forecast"):

    
    if use_upload:
        if uploaded_file is None:
            st.error("Upload CSV first.")
            st.stop()
        raw = pd.read_csv(uploaded_file)
        if "Date" in raw.columns:
            raw["Date"] = pd.to_datetime(raw["Date"])
            raw = raw.sort_values("Date").set_index("Date")
        else:
            raw.index = pd.to_datetime(raw.index)
        if "Close" not in raw.columns:
            st.error("CSV must include Close column.")
            st.stop()
        df = raw.copy()
        ticker_for_save = "uploaded"
    else:
        with st.spinner("Downloading data…"):
            df = download_data_yf(ticker, start_date, end_date)
        ticker_for_save = ticker.replace(".", "_")

    if df.empty:
        st.error("No data found.")
        st.stop()

    st.success(f"Loaded {len(df)} rows ✔ Auto-split adjusted")
    st.write(df.tail())

    
    df_ind = add_indicators(df[["Close"]])
    features_df = df_ind[["Close","SMA_10","SMA_20","EMA_10","RSI","Return"]].copy()

    
    scaler = MinMaxScaler()
    scaled_features = scaler.fit_transform(features_df.values)

    if len(scaled_features) < seq_len + 5:
        st.error("Not enough data for this sequence length.")
        st.stop()

    X_all, y_all = prepare_xy(scaled_features, seq_len)
    split = int(0.8 * len(X_all))
    X_train, X_test = X_all[:split], X_all[split:]
    y_train, y_test = y_all[:split], y_all[split:]

   
    model_dir = "models"
    os.makedirs(model_dir, exist_ok=True)
    model_path = os.path.join(model_dir, f"{ticker_for_save}.keras")

    K.clear_session()
    model = None

    if (not use_upload) and os.path.exists(model_path):
        try:
            model = load_model(model_path)
            st.info("Loaded saved model.")
        except Exception:
            st.warning("Could not load model — retraining.")

    if model is None:
        st.info("Training LSTM model… (≈15 sec)")
        model = build_lstm((seq_len, X_all.shape[2]))
        model.fit(X_train, y_train, epochs=int(epochs), batch_size=int(batch_size), verbose=0)
        if (not use_upload) and save_model_flag:
            model.save(model_path)

    y_pred_scaled = model.predict(X_test, verbose=0)
    y_test_inv = inverse_close_scaling(scaler, y_test)
    y_pred_inv = inverse_close_scaling(scaler, y_pred_scaled)

    st.subheader("Actual vs Predicted (Test set)")
    fig, ax = plt.subplots(figsize=(10,4))
    ax.plot(y_test_inv, label="Actual")
    ax.plot(y_pred_inv, label="Predicted")
    ax.legend()
    st.pyplot(fig)

    future_scaled = []
    last_seq = scaled_features[-seq_len:].copy()
    for _ in range(int(horizon)):
        pred = model.predict(last_seq.reshape(1, seq_len, X_all.shape[2]), verbose=0)[0][0]
        future_scaled.append(pred)
        next_row = last_seq[-1].copy()
        next_row[0] = pred
        last_seq = np.vstack([last_seq[1:], next_row])

    forecast_prices = inverse_close_scaling(scaler, np.array(future_scaled).reshape(-1,1))
    last_date = features_df.index[-1]
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=horizon)
    forecast_df = pd.DataFrame({"Date": future_dates, "Predicted_Close": forecast_prices}).set_index("Date")

    pct_changes = forecast_df["Predicted_Close"].pct_change().fillna(0)
    pct_changes_clipped = pct_changes.clip(-0.05, 0.05)  # Clip extreme spikes ±5% per day
    adjusted_change = (1 + pct_changes_clipped).prod() - 1

    if adjusted_change*100 >= signal_threshold_pct:
        signal = f"BUY (trend ↑ {adjusted_change*100:.2f}%)"
    elif adjusted_change*100 <= -signal_threshold_pct:
        signal = f"SELL (trend ↓ {adjusted_change*100:.2f}%)"
    else:
        signal = f"HOLD (trend {adjusted_change*100:.2f}%)"

    st.markdown(f"###  Signal: **{signal}**")

    last_actual = float(features_df["Close"].iloc[-1])
    forecast_df["% Change vs Last Close"] = ((forecast_df["Predicted_Close"] - last_actual) / last_actual) * 100
    st.dataframe(forecast_df.head(30))
    st.download_button("Download forecast CSV", forecast_df.to_csv().encode(), f"{ticker_for_save}_forecast.csv","text/csv")

    
    hist_n = min(200, len(features_df))
    fig2, ax2 = plt.subplots(figsize=(12,5))
    ax2.plot(features_df.index[-hist_n:], features_df["Close"].values[-hist_n:], label="Historical Close")
    ax2.plot(forecast_df.index, forecast_df["Predicted_Close"].values, label="Forecast", marker="o")
    last_close_val = float(features_df["Close"].iloc[-1])
    ax2.axhline(last_close_val, color="gray", linestyle="--", alpha=0.6, label=f"Last Close: {last_close_val:.2f}")
    ax2.legend()
    st.pyplot(fig2)

    st.success("Forecast & trend signal generated successfully ")

