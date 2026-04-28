"""
train_model.py
--------------
Trains a stock prediction model for 10 NSE stocks using scikit-learn
(no TensorFlow required). Uses a feature-engineered LinearRegression
with technical indicators as features.

Run locally:
    pip install -r requirements.txt
    python train_model.py

Output: models/<TICKER>_model.pkl  (one file per stock)
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

warnings.filterwarnings("ignore")

import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error

# ─── CONFIGURATION ────────────────────────────────────────────────────────────
STOCKS = {
    "RELIANCE.NS":   "Reliance Industries",
    "TCS.NS":        "Tata Consultancy Services",
    "INFY.NS":       "Infosys",
    "HDFCBANK.NS":   "HDFC Bank",
    "ICICIBANK.NS":  "ICICI Bank",
    "WIPRO.NS":      "Wipro",
    "SBIN.NS":       "State Bank of India",
    "BAJFINANCE.NS": "Bajaj Finance",
    "HINDUNILVR.NS": "Hindustan Unilever",
    "ADANIENT.NS":   "Adani Enterprises",
}

LOOK_BACK   = 30    # days of lag features
FUTURE_DAYS = 7
END_DATE    = datetime.today().strftime("%Y-%m-%d")
START_DATE  = (datetime.today() - timedelta(days=5 * 365)).strftime("%Y-%m-%d")
MODEL_DIR   = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

# ─── FEATURE ENGINEERING ──────────────────────────────────────────────────────

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c = df["Close"]

    # moving averages
    df["ma7"]  = c.rolling(7).mean()
    df["ma21"] = c.rolling(21).mean()
    df["ma50"] = c.rolling(50).mean()

    # price momentum
    df["ret1"]  = c.pct_change(1)
    df["ret5"]  = c.pct_change(5)
    df["ret21"] = c.pct_change(21)

    # volatility
    df["std7"]  = c.rolling(7).std()
    df["std21"] = c.rolling(21).std()

    # RSI (14)
    delta = c.diff()
    gain  = delta.clip(lower=0).rolling(14).mean()
    loss  = (-delta.clip(upper=0)).rolling(14).mean()
    rs    = gain / (loss + 1e-9)
    df["rsi"] = 100 - 100 / (1 + rs)

    # MACD
    ema12 = c.ewm(span=12, adjust=False).mean()
    ema26 = c.ewm(span=26, adjust=False).mean()
    df["macd"]        = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()

    # Bollinger bands position
    bb_mid = c.rolling(20).mean()
    bb_std = c.rolling(20).std()
    df["bb_pos"] = (c - bb_mid) / (2 * bb_std + 1e-9)

    # lag features
    for lag in range(1, LOOK_BACK + 1):
        df[f"lag_{lag}"] = c.shift(lag)

    df.dropna(inplace=True)
    return df


def get_signal(current: float, predicted: float) -> str:
    pct = (predicted - current) / current * 100
    if pct > 1.5:  return "BUY"
    if pct < -1.5: return "SELL"
    return "HOLD"


# ─── TRAIN + SAVE ─────────────────────────────────────────────────────────────

def train_and_save(ticker: str, name: str):
    print(f"\n{'='*55}\n  {name} ({ticker})\n{'='*55}")

    raw = yf.download(ticker, start=START_DATE, end=END_DATE,
                      progress=False, auto_adjust=True)
    if raw.empty:
        raise ValueError("No data returned")

    # flatten MultiIndex columns if present
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()
    print(f"  Rows: {len(raw)}")

    df = add_features(raw)

    feature_cols = [c for c in df.columns if c != "Close"]
    X = df[feature_cols].values
    y = df["Close"].values

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    scaler_X = MinMaxScaler()
    scaler_y = MinMaxScaler()

    X_train_s = scaler_X.fit_transform(X_train)
    X_test_s  = scaler_X.transform(X_test)
    y_train_s = scaler_y.fit_transform(y_train.reshape(-1, 1)).ravel()

    model = Ridge(alpha=1.0)
    model.fit(X_train_s, y_train_s)

    y_pred_s = model.predict(X_test_s)
    y_pred   = scaler_y.inverse_transform(y_pred_s.reshape(-1, 1)).ravel()

    rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae  = float(mean_absolute_error(y_test, y_pred))
    print(f"  RMSE: {rmse:.2f}   MAE: {mae:.2f}")

    # ── predict next FUTURE_DAYS iteratively ──────────────────────────────────
    # We rebuild the feature row for each future step using updated lag values
    close_hist  = list(raw["Close"].values)
    vol_hist    = list(raw["Volume"].values)

    def make_feature_row(close_series: list, vol_series: list) -> np.ndarray:
        """Reconstruct one feature row from raw Close/Volume history."""
        temp = pd.DataFrame({
            "Open":   close_series,   # approx
            "High":   close_series,
            "Low":    close_series,
            "Close":  close_series,
            "Volume": vol_series,
        })
        feat = add_features(temp)
        if feat.empty:
            return None
        row = feat[feature_cols].iloc[-1].values
        return row

    future_prices = []
    ch = close_hist.copy()
    vh = vol_hist.copy()

    for _ in range(FUTURE_DAYS):
        row = make_feature_row(ch, vh)
        if row is None:
            future_prices.append(ch[-1])
            continue
        row_s  = scaler_X.transform(row.reshape(1, -1))
        pred_s = model.predict(row_s)[0]
        pred   = float(scaler_y.inverse_transform([[pred_s]])[0, 0])
        future_prices.append(pred)
        ch.append(pred)
        vh.append(vh[-1])   # carry last volume forward

    current_price = float(raw["Close"].iloc[-1])
    pred_price    = float(future_prices[-1])
    pct_change    = round((pred_price - current_price) / current_price * 100, 2)
    rec           = get_signal(current_price, pred_price)
    print(f"  Current ₹{current_price:.2f} → 7-day ₹{pred_price:.2f}  [{rec}] ({pct_change:+.2f}%)")

    # ── chart data ────────────────────────────────────────────────────────────
    hist = raw["Close"].tail(180).reset_index()
    hist.columns = ["Date", "Close"]
    hist["Date"] = hist["Date"].astype(str)

    future_dates = pd.date_range(
        start=raw.index[-1] + timedelta(days=1),
        periods=FUTURE_DAYS, freq="B",
    )

    last_year = raw["Close"].tail(252)

    bundle = {
        "ticker":          ticker,
        "name":            name,
        "model":           model,
        "scaler_X":        scaler_X,
        "scaler_y":        scaler_y,
        "feature_cols":    feature_cols,
        "rmse":            round(rmse, 2),
        "mae":             round(mae, 2),
        "current_price":   round(current_price, 2),
        "predicted_price": round(pred_price, 2),
        "pct_change":      pct_change,
        "recommendation":  rec,
        "high_52w":        round(float(last_year.max()), 2),
        "low_52w":         round(float(last_year.min()), 2),
        "avg_volume":      int(raw["Volume"].tail(30).mean()),
        "future_dates":    [d.strftime("%Y-%m-%d") for d in future_dates],
        "future_prices":   [round(p, 2) for p in future_prices],
        "hist_dates":      hist["Date"].tolist(),
        "hist_prices":     hist["Close"].round(2).tolist(),
        "last_updated":    datetime.now().strftime("%Y-%m-%d %H:%M"),
    }

    path = os.path.join(MODEL_DIR, f"{ticker.replace('.', '_')}_model.pkl")
    with open(path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"  Saved → {path}")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    errors = []
    for ticker, name in STOCKS.items():
        try:
            train_and_save(ticker, name)
        except Exception as e:
            print(f"  ERROR [{ticker}]: {e}")
            errors.append(ticker)

    print(f"\n{'='*55}")
    print(f"  Done! Failures: {errors or 'None'}")
    print(f"{'='*55}")
