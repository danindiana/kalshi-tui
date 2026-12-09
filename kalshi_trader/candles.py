"""
candles.py — Fetch live 1-minute BTC/USD candles from the Gemini REST API.
"""

from __future__ import annotations

import os

import pandas as pd
import requests

GEMINI_CANDLES_URL = os.environ.get(
    "GEMINI_CANDLES_URL", "https://api.gemini.com/v2/candles/btcusd/1m"
)


def fetch_live_candles(
    url: str = GEMINI_CANDLES_URL, timeout: float = 15.0
) -> pd.DataFrame:
    """Fetch 1m BTC/USD candles from Gemini and return a sorted DataFrame."""
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    raw = resp.json()  # list of [ts_ms, open, high, low, close, volume]

    df = pd.DataFrame(
        raw, columns=["timestampms", "open", "high", "low", "close", "volume"]
    )
    df = df.sort_values("timestampms").reset_index(drop=True)
    df["timestamp"] = df["timestampms"]
    df["price"] = df["close"]
    df["amount"] = df["volume"]
    return df


if __name__ == "__main__":
    df = fetch_live_candles()
    print(f"Fetched {len(df)} candles")
    print(f"Newest: ts={df['timestampms'].iloc[-1]}  price=${df['price'].iloc[-1]:,.2f}")
    print(f"Oldest: ts={df['timestampms'].iloc[0]}   price=${df['price'].iloc[0]:,.2f}")
