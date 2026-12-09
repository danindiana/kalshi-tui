"""
auth.py — RSA-PSS SHA-256 request signing for Kalshi v2 API.

Algorithm: RSA-PSS / SHA-256 / MGF1(SHA-256) / salt_length=32 (DIGEST_LENGTH)
Signed message: f"{timestamp_ms}{METHOD}{/trade-api/v2/path}"
Headers added: KALSHI-ACCESS-KEY, KALSHI-ACCESS-SIGNATURE, KALSHI-ACCESS-TIMESTAMP
"""

from __future__ import annotations

import base64
import time
import tomllib
from pathlib import Path
from urllib.parse import urlparse

import requests
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

from .config import KALSHI_BASE, AppPaths


class KalshiSigner:
    """Stateless RSA-PSS request signer with a pooled requests.Session."""

    def __init__(self, key_id: str, private_key_path: Path):
        self.key_id = key_id.strip()
        if not self.key_id:
            raise ValueError("Kalshi API key_id must not be empty")
        pem_path = Path(private_key_path).expanduser()
        pem = pem_path.read_bytes()
        self.private_key = serialization.load_pem_private_key(pem, password=None)
        self._session = requests.Session()

    @classmethod
    def from_config(cls, config_path: Path | None = None) -> "KalshiSigner":
        paths = AppPaths.from_env()
        cfg_file = Path(config_path).expanduser() if config_path else paths.config_toml
        with open(cfg_file, "rb") as f:
            cfg = tomllib.load(f)
        key_id = str(cfg.get("key_id", "")).strip()
        if not key_id:
            raise ValueError(
                f"key_id is empty in {cfg_file}. "
                "Set it from Kalshi portal -> Settings -> API Keys."
            )
        pem_raw = cfg.get("private_key_path", str(paths.private_key_pem))
        pem_path = Path(str(pem_raw)).expanduser()
        return cls(key_id, pem_path)

    def sign_message(self, timestamp_ms: int, method: str, path: str) -> str:
        message = f"{timestamp_ms}{method.upper()}{path}".encode("utf-8")
        sig = self.private_key.sign(
            message,
            padding.PSS(
                mgf=padding.MGF1(hashes.SHA256()),
                salt_length=32,  # DIGEST_LENGTH for SHA-256
            ),
            hashes.SHA256(),
        )
        return base64.b64encode(sig).decode("ascii")

    def auth_headers(self, method: str, url: str) -> dict[str, str]:
        ts = int(time.time() * 1000)
        path = urlparse(url).path
        sig = self.sign_message(ts, method, path)
        return {
            "KALSHI-ACCESS-KEY": self.key_id,
            "KALSHI-ACCESS-SIGNATURE": sig,
            "KALSHI-ACCESS-TIMESTAMP": str(ts),
            "Content-Type": "application/json",
        }

    def get(self, url: str, timeout: float = 15.0, **kwargs) -> requests.Response:
        headers = self.auth_headers("GET", url)
        return self._session.get(url, headers=headers, timeout=timeout, **kwargs)

    def post(
        self, url: str, json: dict, timeout: float = 15.0, **kwargs
    ) -> requests.Response:
        headers = self.auth_headers("POST", url)
        return self._session.post(url, headers=headers, json=json, timeout=timeout, **kwargs)

    def delete(self, url: str, timeout: float = 15.0, **kwargs) -> requests.Response:
        headers = self.auth_headers("DELETE", url)
        return self._session.delete(url, headers=headers, timeout=timeout, **kwargs)

    def close(self) -> None:
        self._session.close()


if __name__ == "__main__":
    signer = KalshiSigner.from_config()
    try:
        r = signer.get(f"{KALSHI_BASE}/portfolio/balance")
        print(r.status_code, r.text[:200])
    finally:
        signer.close()
