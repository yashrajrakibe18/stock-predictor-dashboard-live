# ⚡ StockSage AI — Indian Stock Market Predictor

> AI-powered stock price prediction using Ridge Regression + technical indicators.  
> Deployed on Render via Flask + Gunicorn. **No TensorFlow required.**

---

## 📁 Project Structure

```
stock_predictor/
├── .python-version       ← Pins Python 3.11.9 for Render
├── train_model.py        ← Run locally to generate .pkl files
├── app.py                ← Flask web app
├── requirements.txt      ← Python dependencies
├── Procfile              ← Render start command
├── render.yaml           ← Render config
├── models/               ← Commit your .pkl files here!
│   ├── RELIANCE_NS_model.pkl
│   └── ...
└── templates/
    └── index.html
```

---

## 🚀 Local Setup

```bash
# 1. Create and activate virtual environment
python3.11 -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train models (generates pkl files — run ONCE)
python train_model.py

# 4. Run Flask app
python app.py
# → open http://localhost:5000
```

---

## ☁️ Deploy to Render

### Why it was failing before
Render defaulted to Python 3.14 which has no pre-built wheels for
numpy/pandas → they tried to compile from source → failed.

### The fix (already applied)
- `.python-version` file pins **Python 3.11.9**
- `requirements.txt` uses wheel-compatible package versions
- TensorFlow removed (too heavy, no free-tier wheels for Python 3.14)

### Step-by-step

**1. Commit pkl files to Git (critical!)**
```bash
git add models/
git status   # make sure *.pkl files appear
```

**2. Push to GitHub**
```bash
git init
git add .
git commit -m "StockSage AI — initial commit"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/stocksage-ai.git
git push -u origin main
```

**3. Create Web Service on Render**
- Go to https://dashboard.render.com
- New → Web Service → connect your GitHub repo
- Settings:

| Field | Value |
|---|---|
| Runtime | Python |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `gunicorn app:app --bind 0.0.0.0:$PORT --workers 2 --timeout 120` |

Render will auto-detect `.python-version` and use **Python 3.11.9**.

**4. Deploy!**
Build takes ~2 minutes. Your app is live at:
`https://stocksage-ai.onrender.com`

---

## 📊 10 Stocks Covered

| Ticker | Company |
|---|---|
| RELIANCE.NS | Reliance Industries |
| TCS.NS | Tata Consultancy Services |
| INFY.NS | Infosys |
| HDFCBANK.NS | HDFC Bank |
| ICICIBANK.NS | ICICI Bank |
| WIPRO.NS | Wipro |
| SBIN.NS | State Bank of India |
| BAJFINANCE.NS | Bajaj Finance |
| HINDUNILVR.NS | Hindustan Unilever |
| ADANIENT.NS | Adani Enterprises |

---

## 🧠 ML Approach

**Features:** 30-day lag prices + 10 technical indicators  
(MA7/21/50, RSI, MACD, Bollinger Band position, returns, volatility)

**Model:** Ridge Regression (scikit-learn)  
**Signal logic:**
- BUY  → 7-day predicted price > current by >1.5%
- SELL → 7-day predicted price < current by >1.5%
- HOLD → within ±1.5%

---

## ⚠️ Disclaimer

Educational project only. Not financial advice.
