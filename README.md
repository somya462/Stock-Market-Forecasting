# 📈 LSTM Stock Market Forecaster

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.0+-orange.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B.svg?logo=streamlit&logoColor=white)

A machine learning web application that predicts future stock prices using a **Long Short-Term Memory (LSTM)** neural network. Built with Streamlit and TensorFlow, this tool pulls real-time market data, computes technical indicators, and generates automated trend signals to help analyze stock movements.

## ✨ Features

* **Deep Learning Engine:** Utilizes an LSTM architecture with Dropout layers to predict sequential time-series data while preventing model overfitting.
* **Live Market Integration:** Fetches historical and real-time data directly via the `yfinance` API (includes support for global markets like the NSE).
* **Custom Data Uploads:** Allows users to bypass live data and upload their own custom CSV files for offline analysis.
* **Automated Feature Engineering:** Dynamically calculates Simple Moving Averages (SMA 10, SMA 20), Exponential Moving Averages (EMA 10), and the Relative Strength Index (RSI).
* **Smart Signals:** Outputs a dynamic BUY, SELL, or HOLD signal based on projected, volatility-adjusted price trends.
* **Data Integrity:** Automatically detects historical stock splits and adjusts price data to maintain model accuracy.

## 🛠️ Tech Stack

* **Frontend:** Streamlit
* **Modeling:** TensorFlow, Keras, Scikit-learn (MinMaxScaler)
* **Data Manipulation:** Pandas, NumPy, yfinance
* **Data Visualization:** Matplotlib

## 🚀 How to Run Locally

**1. Clone the repository**
```bash
git clone [https://github.com/somya462/Stock-Market-Forecasting.git](https://github.com/somya462/Stock-Market-Forecasting.git)
cd Stock-Market-Forecasting/stock-forecast
