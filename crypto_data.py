import logging
import os
import requests
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

def get_crypto_data(
    symbol: str, interval: str = "1d", limit: int = 1000
) -> pd.DataFrame:
    """
    Fetches historical OHLCV data from Binance Public API.

    Args:
        symbol (str): Trading pair symbol (e.g., 'BTCUSDT', 'ETHUSDT').
        interval (str): Timeframe for the bars (e.g., '1d' for daily, '1h' for hourly).
        limit (int): Number of bars to return (max 1000).

    Returns:
        pd.DataFrame: A pandas DataFrame with datetime index and OHLCV columns.
        
    Raises:
        requests.exceptions.RequestException: If the API request fails.
    """
    url = "https://api.binance.com/api/v3/klines"
    params = {"symbol": symbol.upper(), "interval": interval, "limit": limit}

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
    except requests.exceptions.RequestException as e:
        logger.error(f"Failed to fetch data for {symbol}: {e}")
        raise

    data = response.json()

    df = pd.DataFrame(
        data,
        columns=[
            "timestamp",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_asset_volume",
            "num_trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ],
    )

    df = df[["timestamp", "open", "high", "low", "close", "volume"]]
    numeric_cols = ["open", "high", "low", "close", "volume"]
    df[numeric_cols] = df[numeric_cols].apply(pd.to_numeric, axis=1)

    df["date"] = pd.to_datetime(df["timestamp"], unit="ms")
    df.set_index("date", inplace=True)
    df.drop("timestamp", axis=1, inplace=True)

    return df


def get_crypto_data_csv(
    symbol: str, interval: str = "1d", limit: int = 1000, data_dir: str = "data"
) -> pd.DataFrame:
    """
    Fetches historical OHLCV data and saves it as a CSV file.

    Args:
        symbol (str): Trading pair symbol (e.g., 'BTCUSDT').
        interval (str): Timeframe for the bars.
        limit (int): Number of bars to return.
        data_dir (str): Directory to save CSV files.

    Returns:
        pd.DataFrame: The fetched data.
    """
    os.makedirs(data_dir, exist_ok=True)
    logger.info(f"Fetching data for {symbol}...")
    df = get_crypto_data(symbol, interval, limit)
    filepath = os.path.join(data_dir, f"{symbol}.csv")
    df.to_csv(filepath)
    logger.info(f"Processed: {symbol} -> {filepath}")
    return df


if __name__ == "__main__":
    # Quick test
    logger.info("Testing single fetch + CSV save...")
    df = get_crypto_data_csv("BTCUSDT", interval="1d", limit=5)
    print(df.head())
