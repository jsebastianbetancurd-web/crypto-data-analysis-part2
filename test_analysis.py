"""
End-to-end test: replicates every step of Crypto_Analysis_Part_II.ipynb
headlessly and saves plots to disk for verification.
"""

import matplotlib

matplotlib.use("Agg")

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from crypto_data import get_crypto_data_csv

os.makedirs("output", exist_ok=True)

print("=" * 60)
print("  Crypto Data Analysis Part II - End-to-End Test")
print("=" * 60)

# ---- Step 1: Bulk download ----
tickers = [
    "BTCUSDT",
    "ETHUSDT",
    "XRPUSDT",
    "LTCUSDT",
    "ADAUSDT",
    "DOTUSDT",
    "SOLUSDT",
    "AVAXUSDT",
    "LINKUSDT",
    "DOGEUSDT",
    "UNIUSDT",
    "NEARUSDT",
]

print("\n[1/7] Downloading bulk data for %d tickers..." % len(tickers))
for ticker in tickers:
    get_crypto_data_csv(ticker, interval="1d", limit=1000)
print("      [OK] All tickers downloaded.")

# ---- Step 2: Combine into single DataFrame ----
print("\n[2/7] Combining close prices into single DataFrame...")
crypto_df = pd.DataFrame()
for ticker in tickers:
    crypto_df[ticker] = pd.read_csv(
        f"data/{ticker}.csv", index_col="date", parse_dates=True
    )["close"]
crypto_df.dropna(inplace=True)
print(f"      [OK] Combined DataFrame shape: {crypto_df.shape}")
print(crypto_df.head())

# ---- Step 3: Normalized performance plot ----
print("\n[3/7] Plotting normalized performance -> output/normalized_performance.png")
crypto_df_norm = crypto_df.divide(crypto_df.iloc[0])
fig, ax = plt.subplots(figsize=(14, 7))
crypto_df_norm.plot(ax=ax, linewidth=1.5)
ax.set_title("Normalized Crypto Price Performance (Base = 1.0)")
ax.set_ylabel("Normalized Price")
ax.set_xlabel("Date")
ax.legend(loc="upper left", fontsize=8)
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("output/normalized_performance.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("      [OK] Saved.")

# ---- Step 4: Percentage returns & correlation matrix ----
print("\n[4/7] Computing returns correlation matrix -> output/correlation_matrix.png")
crypto_df_pct = crypto_df.pct_change().dropna()
corr = crypto_df_pct.corr()

fig, ax = plt.subplots(figsize=(12, 10))
sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="RdYlGn",
    xticklabels=corr.columns.values,
    yticklabels=corr.columns.values,
    vmin=-1,
    vmax=1,
    linewidths=0.5,
    ax=ax,
)
ax.set_title("Crypto Daily Returns Correlation Matrix")
fig.tight_layout()
fig.savefig("output/correlation_matrix.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("      [OK] Saved.")

# ---- Step 5: Scatter plot of two correlated assets ----
asset_x = "SOLUSDT"
asset_y = "ETHUSDT"
corr_val = corr[asset_x][asset_y]
print(
    f"\n[5/7] Scatter plot: {asset_x} vs {asset_y} (corr={corr_val:.4f}) -> output/scatter_plot.png"
)

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(crypto_df_pct[asset_x], crypto_df_pct[asset_y], alpha=0.5, s=15)
ax.set_xlabel(f"{asset_x} % Return")
ax.set_ylabel(f"{asset_y} % Return")
ax.set_title(f"{asset_x} vs {asset_y} Daily Returns")
ax.grid(True, alpha=0.3)
fig.savefig("output/scatter_plot.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("      [OK] Saved.")

# ---- Step 6: Linear regression ----
print(f"\n[6/7] OLS Regression: {asset_y} ~ {asset_x}")
model = sm.OLS(crypto_df_pct[asset_y], crypto_df_pct[asset_x]).fit()
print(f"      Slope coefficient: {model.params.iloc[0]:.4f}")
print(f"      R-squared:         {model.rsquared:.4f}")

# ---- Step 7: Scatter plot with regression line ----
print("\n[7/7] Scatter + regression line -> output/scatter_regression.png")
line = [model.params.iloc[0] * i for i in crypto_df_pct[asset_x].values]

fig, ax = plt.subplots(figsize=(8, 6))
ax.scatter(
    crypto_df_pct[asset_x],
    crypto_df_pct[asset_y],
    alpha=0.4,
    s=15,
    label="Daily Returns",
)
ax.plot(
    crypto_df_pct[asset_x],
    line,
    c="r",
    linewidth=2,
    label=f"OLS Fit (slope={model.params.iloc[0]:.4f})",
)
ax.set_xlabel(f"{asset_x} % Return")
ax.set_ylabel(f"{asset_y} % Return")
ax.set_title(f"Linear Regression: {asset_y} ~ {asset_x}")
ax.legend()
ax.grid(True, alpha=0.3)
fig.tight_layout()
fig.savefig("output/scatter_regression.png", dpi=150, bbox_inches="tight")
plt.close(fig)
print("      [OK] Saved.")

print("\n" + "=" * 60)
print("  ALL TESTS PASSED")
print("=" * 60)
