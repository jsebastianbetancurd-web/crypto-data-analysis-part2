import pandas as pd
import numpy as np
import statsmodels.api as sm
import os
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)

def run_audit():
    logger.info("Starting Deep Technical Audit...")
    
    # 1. Load Data
    data_dir = 'data'
    tickers = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT'] # Core representative sample
    crypto_df = pd.DataFrame()
    
    for ticker in tickers:
        path = os.path.join(data_dir, f"{ticker}.csv")
        if not os.path.exists(path):
            logger.error(f"Missing data file: {path}. Run the download first.")
            return
        crypto_df[ticker] = pd.read_csv(path, index_col='date', parse_dates=True)['close']
    
    crypto_df.dropna(inplace=True)
    
    # --- TEST 1: Data Integrity ---
    logger.info("Test 1: Data Integrity")
    assert not crypto_df.isnull().values.any(), "Audit Failed: Found NaN values after dropna"
    assert all(crypto_df.dtypes == 'float64'), f"Audit Failed: Unexpected dtypes: {crypto_df.dtypes}"
    logger.info("  [PASS] No NaNs and correct float64 types.")

    # --- TEST 2: Normalization Logic ---
    logger.info("Test 2: Normalization Logic")
    crypto_df_norm = crypto_df.divide(crypto_df.iloc[0])
    first_row = crypto_df_norm.iloc[0]
    assert np.allclose(first_row, 1.0), f"Audit Failed: Normalized first row is not 1.0: {first_row.values}"
    logger.info("  [PASS] Normalization base is correctly 1.0.")

    # --- TEST 3: Correlation Calculation ---
    logger.info("Test 3: Correlation Calculation")
    returns = crypto_df.pct_change().dropna()
    corr_matrix = returns.corr()
    
    # Manual correlation for SOL/ETH
    sol_ret = returns['SOLUSDT'].values
    eth_ret = returns['ETHUSDT'].values
    manual_corr = np.corrcoef(sol_ret, eth_ret)[0, 1]
    df_corr = corr_matrix.loc['SOLUSDT', 'ETHUSDT']
    
    assert np.isclose(manual_corr, df_corr), f"Audit Failed: Correlation mismatch. Manual: {manual_corr}, DF: {df_corr}"
    logger.info(f"  [PASS] Correlation verified. SOL/ETH: {df_corr:.4f}")

    # --- TEST 4: OLS Regression Residuals & Math ---
    logger.info("Test 4: Regression Validation")
    # Dependent: ETH, Independent: SOL
    y = returns['ETHUSDT']
    X = returns['SOLUSDT']
    model = sm.OLS(y, X).fit()
    
    # Manual Slope calculation (no intercept as per project notebook)
    # slope = sum(x*y) / sum(x^2)
    manual_slope = np.sum(X * y) / np.sum(X**2)
    
    assert np.isclose(model.params.iloc[0], manual_slope), f"Audit Failed: Slope mismatch. Model: {model.params.iloc[0]}, Manual: {manual_slope}"
    
    # R-squared verification
    # R^2 = 1 - SSR/SST
    y_hat = manual_slope * X
    ssr = np.sum((y - y_hat)**2)
    sst = np.sum(y**2) # Since no intercept, SST is sum of squares of y
    manual_r2 = 1 - (ssr / sst)
    
    assert np.isclose(model.rsquared, manual_r2), f"Audit Failed: R-squared mismatch. Model: {model.rsquared}, Manual: {manual_r2}"
    logger.info(f"  [PASS] Regression math verified. Slope: {model.params.iloc[0]:.4f}, R2: {model.rsquared:.4f}")

    print("\n" + "="*30)
    print("  TECHNICAL AUDIT PASSED")
    print("  Calculations are correct.")
    print("="*30)

if __name__ == "__main__":
    run_audit()
