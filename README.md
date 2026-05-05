# Cryptocurrency Data Analysis Part II
## Downloading, Manipulating and Analysing Bulk Data

A modern, GitHub-ready implementation of the tutorial *"Cryptocurrency Data Analysis Part II"*. This project extends Part I by fetching data for **multiple crypto-assets**, combining them into a single DataFrame, and performing exploratory data analysis including normalized performance charts, correlation heatmaps, and linear regression.

## Project Structure

- `crypto_data.py` - Data fetching module with CSV export for bulk downloads (Binance API).
- `Crypto_Analysis_Part_II.ipynb` - Jupyter Notebook walking through the full analysis.
- `data/` - Directory where downloaded CSV files are saved (auto-created).
- `output/` - Directory where test plots are saved.
- `requirements.txt` - Python dependencies.

## Setup Instructions

1. **Clone the repository:**
   ```bash
   git clone https://github.com/yourusername/crypto-data-analysis-part2.git
   cd crypto-data-analysis-part2
   ```

2. **Create a virtual environment (optional but recommended):**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install the required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch Jupyter Lab:**
   ```bash
   jupyter lab
   ```

5. **Open `Crypto_Analysis_Part_II.ipynb`** and run the cells!

## Analysis Covered

### 1. Bulk Download
Fetch daily OHLCV data for 12 major cryptocurrencies and save as CSVs.

### 2. Combined DataFrame
Merge closing prices into a single DataFrame for analysis.

### 3. Normalized Performance
Visualize relative performance across all assets.
![Normalized Performance](assets/normalized_performance.png)

### 4. Correlation Matrix
Seaborn heatmap of return correlations.
![Correlation Matrix](assets/correlation_matrix.png)

### 5. Scatter Plot & Linear Regression
Drill into the relationship between two correlated assets (e.g., SOL vs ETH) using OLS regression.
![Scatter Regression](assets/scatter_regression.png)

## Assets Analyzed

BTC, ETH, XRP, LTC, ADA, DOT, SOL, AVAX, LINK, DOGE, UNI, NEAR
