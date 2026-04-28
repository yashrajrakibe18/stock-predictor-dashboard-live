"""
app.py  –  StockSage AI
------------------------
No pkl files needed. On startup, downloads live data from Yahoo Finance,
trains Ridge Regression models, and serves the dashboard.
First load takes ~2-3 minutes. Results are cached in memory.
"""

import os, warnings, threading
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from flask import Flask, render_template, jsonify

warnings.filterwarnings("ignore")

import yfinance as yf
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error

app = Flask(__name__)

# ─── STOCKS ──────────────────────────────────────────────────────────────────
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

LOOK_BACK   = 30
FUTURE_DAYS = 7
START_DATE  = (datetime.today() - timedelta(days=5 * 365)).strftime("%Y-%m-%d")
END_DATE    = datetime.today().strftime("%Y-%m-%d")

# In-memory cache
MODELS: dict = {}
STATUS = {"ready": False, "progress": 0, "total": len(STOCKS), "error": None}

# ─── FEATURE ENGINEERING ─────────────────────────────────────────────────────

def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    c = df["Close"]
    df["ma7"]         = c.rolling(7).mean()
    df["ma21"]        = c.rolling(21).mean()
    df["ma50"]        = c.rolling(50).mean()
    df["ret1"]        = c.pct_change(1)
    df["ret5"]        = c.pct_change(5)
    df["ret21"]       = c.pct_change(21)
    df["std7"]        = c.rolling(7).std()
    df["std21"]       = c.rolling(21).std()
    delta             = c.diff()
    gain              = delta.clip(lower=0).rolling(14).mean()
    loss              = (-delta.clip(upper=0)).rolling(14).mean()
    df["rsi"]         = 100 - 100 / (1 + gain / (loss + 1e-9))
    ema12             = c.ewm(span=12, adjust=False).mean()
    ema26             = c.ewm(span=26, adjust=False).mean()
    df["macd"]        = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    bb_mid            = c.rolling(20).mean()
    bb_std            = c.rolling(20).std()
    df["bb_pos"]      = (c - bb_mid) / (2 * bb_std + 1e-9)
    for lag in range(1, LOOK_BACK + 1):
        df[f"lag_{lag}"] = c.shift(lag)
    df.dropna(inplace=True)
    return df


def get_signal(current: float, predicted: float) -> str:
    pct = (predicted - current) / current * 100
    if pct > 1.5:  return "BUY"
    if pct < -1.5: return "SELL"
    return "HOLD"


# ─── TRAIN ONE STOCK ─────────────────────────────────────────────────────────

def train_stock(ticker: str, name: str) -> dict:
    raw = yf.download(ticker, start=START_DATE, end=END_DATE,
                      progress=False, auto_adjust=True)
    if raw.empty:
        raise ValueError(f"No data for {ticker}")

    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = raw.columns.get_level_values(0)

    raw = raw[["Open", "High", "Low", "Close", "Volume"]].dropna()
    df  = add_features(raw)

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
    rmse     = float(np.sqrt(mean_squared_error(y_test, y_pred)))
    mae      = float(mean_absolute_error(y_test, y_pred))

    # iterative future prediction
    close_hist = list(raw["Close"].values)
    vol_hist   = list(raw["Volume"].values)

    def make_row(ch, vh):
        tmp = pd.DataFrame({"Open": ch, "High": ch, "Low": ch,
                            "Close": ch, "Volume": vh})
        feat = add_features(tmp)
        if feat.empty: return None
        return feat[feature_cols].iloc[-1].values

    future_prices = []
    ch, vh = close_hist.copy(), vol_hist.copy()
    for _ in range(FUTURE_DAYS):
        row = make_row(ch, vh)
        if row is None:
            future_prices.append(ch[-1]); ch.append(ch[-1]); vh.append(vh[-1]); continue
        pred_s = model.predict(scaler_X.transform(row.reshape(1, -1)))[0]
        pred   = float(scaler_y.inverse_transform([[pred_s]])[0, 0])
        future_prices.append(pred)
        ch.append(pred); vh.append(vh[-1])

    current_price = float(raw["Close"].iloc[-1])
    pred_price    = float(future_prices[-1])
    pct_change    = round((pred_price - current_price) / current_price * 100, 2)

    hist = raw["Close"].tail(180).reset_index()
    hist.columns = ["Date", "Close"]
    hist["Date"] = hist["Date"].astype(str)

    future_dates = pd.date_range(
        start=raw.index[-1] + timedelta(days=1), periods=FUTURE_DAYS, freq="B")
    last_year = raw["Close"].tail(252)

    return {
        "ticker":          ticker,
        "name":            name,
        "rmse":            round(rmse, 2),
        "mae":             round(mae, 2),
        "current_price":   round(current_price, 2),
        "predicted_price": round(pred_price, 2),
        "pct_change":      pct_change,
        "recommendation":  get_signal(current_price, pred_price),
        "high_52w":        round(float(last_year.max()), 2),
        "low_52w":         round(float(last_year.min()), 2),
        "avg_volume":      int(raw["Volume"].tail(30).mean()),
        "future_dates":    [d.strftime("%Y-%m-%d") for d in future_dates],
        "future_prices":   [round(p, 2) for p in future_prices],
        "hist_dates":      hist["Date"].tolist(),
        "hist_prices":     hist["Close"].round(2).tolist(),
        "last_updated":    datetime.now().strftime("%Y-%m-%d %H:%M"),
    }


# ─── BACKGROUND TRAINING THREAD ──────────────────────────────────────────────

def train_all():
    global MODELS, STATUS
    print("[INFO] Starting background model training...")
    done = 0
    for ticker, name in STOCKS.items():
        try:
            print(f"[INFO] Training {ticker}...")
            bundle = train_stock(ticker, name)
            MODELS[ticker] = bundle
            done += 1
            STATUS["progress"] = done
            print(f"[OK]   {ticker} done ({done}/{STATUS['total']})")
        except Exception as e:
            print(f"[ERR]  {ticker}: {e}")
            done += 1
            STATUS["progress"] = done
    STATUS["ready"] = True
    print(f"[INFO] All done. {len(MODELS)} models ready.")


# Start training in background when app boots
threading.Thread(target=train_all, daemon=True).start()


# ─── ROUTES ──────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    stocks_meta = []
    for ticker, b in MODELS.items():
        stocks_meta.append({
            "ticker":          ticker,
            "name":            b["name"],
            "current_price":   b["current_price"],
            "predicted_price": b["predicted_price"],
            "pct_change":      b.get("pct_change", 0),
            "recommendation":  b["recommendation"],
            "rmse":            b["rmse"],
            "mae":             b["mae"],
            "last_updated":    b["last_updated"],
        })
    stocks_meta.sort(key=lambda x: x["name"])
    ready    = STATUS["ready"]
    progress = STATUS["progress"]
    total    = STATUS["total"]
    return render_template("index.html",
                           stocks=stocks_meta,
                           ready=ready,
                           progress=progress,
                           total=total)


@app.route("/api/status")
def api_status():
    return jsonify({
        "ready":    STATUS["ready"],
        "progress": STATUS["progress"],
        "total":    STATUS["total"],
        "loaded":   len(MODELS),
    })


@app.route("/api/stock/<path:ticker>")
def api_stock(ticker: str):
    b = MODELS.get(ticker)
    if not b:
        return jsonify({"error": f"'{ticker}' not found or not yet trained"}), 404
    return jsonify(b)


@app.route("/api/stocks")
def api_stocks():
    return jsonify(sorted(
        [{"ticker": t, "name": b["name"], "current_price": b["current_price"],
          "predicted_price": b["predicted_price"], "pct_change": b.get("pct_change", 0),
          "recommendation": b["recommendation"]} for t, b in MODELS.items()],
        key=lambda x: x["name"]
    ))


@app.route("/health")
def health():
    return jsonify({"status": "ok", "models_loaded": len(MODELS),
                    "ready": STATUS["ready"]})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
