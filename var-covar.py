import pandas as pd
import numpy as np
from scipy.stats import norm

# === 1. Load local CSVs (skip first 3 rows) ===
files = {
    'GOOGL': 'GOOGL.csv',
    'MSFT': 'MSFT.csv',
    'TSLA': 'TSLA.csv'
}

data = {}
for ticker, file in files.items():
    df = pd.read_csv(file, skiprows=3, header=None, names=['Date','Close','High','Low','Open','Volume'])
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    df = df.sort_index()
    data[ticker] = df['Close']

# === 2. Merge all price series ===
prices = pd.concat(data, axis=1)
prices.columns = files.keys()

# === 3. Compute daily returns ===
returns = prices.pct_change().dropna()

# === 4. Portfolio weights (equal-weighted) ===
weights = np.array([1/3, 1/3, 1/3])

# === 5. Compute portfolio mean and standard deviation ===
portfolio_mean = np.dot(weights, returns.mean())
cov_matrix = returns.cov()
portfolio_std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

# === 6. Compute VaR (Variance-Covariance / Parametric) ===
confidence_levels = [0.95, 0.99]

print("=== Variance-Covariance (Parametric) VaR ===")
for cl in confidence_levels:
    z_score = norm.ppf(1 - cl)  # negative tail
    var = portfolio_mean + z_score * portfolio_std
    print(f"{int(cl*100)}% one-day VaR: {var:.4f} ({var*100:.2f}%)")

# === 7. Optional: Annualized results ===
trading_days = 252
annualized_mean = portfolio_mean * trading_days
annualized_std = portfolio_std * np.sqrt(trading_days)

print("\nAnnualized Portfolio Stats:")
print(f"Expected annual return: {annualized_mean:.4f}")
print(f"Annualized volatility: {annualized_std:.4f}")
