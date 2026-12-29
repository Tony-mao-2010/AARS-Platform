"""P1.2 Compliant public MarketDataProvider abstraction for aars-market-cloud.

Provides region-compliant, unauthenticated public market data adapters (OKX, Coinbase Exchange,
and optional legacy Binance) using Python standard library only. Strictly PAPER_ONLY; never uses
exchange trading keys or non-compliant proxies.
"""
from __future__ import annotations

import json
import os
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Protocol, Sequence

from .adapters import (
    fetch_binance_funding_history,
    fetch_binance_funding_info,
    fetch_binance_spot_history,
)
from .models import Candle, FundingCadenceObservation, FundingRate

USER_AGENT = "AARS-Market-Cloud/1.0 (Paper-Only Research)"


class MarketDataProvider(Protocol):
    name: str
    candle_source: str
    funding_source: str
    funding_info_source: str

    def fetch_candles(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> list[Candle]: ...

    def fetch_funding_history(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
    ) -> list[FundingRate]: ...

    def fetch_funding_info(
        self,
        *,
        observed_at: datetime,
        symbols: Sequence[str] = (),
    ) -> list[FundingCadenceObservation]: ...


def _http_get_json(url: str, params: dict[str, object] | None = None, timeout: float = 15.0) -> object:
    if params:
        qs = urllib.parse.urlencode(params)
        url = f"{url}?{qs}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _split_usdt_symbol(symbol: str) -> tuple[str, str]:
    s = symbol.upper().strip()
    if s.endswith("USDT"):
        return s[:-4], "USDT"
    if s.endswith("USD"):
        return s[:-3], "USD"
    return s, "USDT"


def parse_okx_candles(symbol: str, timeframe: str, payload: dict) -> list[Candle]:
    rows = payload.get("data") if isinstance(payload, dict) else []
    candles: list[Candle] = []
    for row in rows or []:
        if not isinstance(row, list) or len(row) < 6:
            continue
        ts_ms = int(row[0])
        candles.append(
            Candle(
                symbol=symbol.upper(),
                timeframe=timeframe,
                open_time=datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc),
                open=float(row[1]),
                high=float(row[2]),
                low=float(row[3]),
                close=float(row[4]),
                volume=float(row[5]),
            )
        )
    candles.sort(key=lambda c: c.open_time)
    return candles


def parse_okx_funding_history(symbol: str, payload: dict) -> list[FundingRate]:
    rows = payload.get("data") if isinstance(payload, dict) else []
    rates: list[FundingRate] = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        ts_raw = row.get("fundingTime")
        rate_raw = row.get("realizedRate") or row.get("fundingRate")
        if ts_raw is None or rate_raw is None or rate_raw == "":
            continue
        rates.append(
            FundingRate(
                symbol=symbol.upper(),
                funding_time=datetime.fromtimestamp(int(ts_raw) / 1000.0, tz=timezone.utc),
                funding_rate=float(rate_raw),
                mark_price=None,
                rate_type="Regular",
            )
        )
    rates.sort(key=lambda r: r.funding_time)
    return rates


def parse_coinbase_candles(symbol: str, timeframe: str, payload: list) -> list[Candle]:
    candles: list[Candle] = []
    for row in payload or []:
        if not isinstance(row, list) or len(row) < 6:
            continue
        # Coinbase format: [time, low, high, open, close, volume]
        ts_sec = int(row[0])
        candles.append(
            Candle(
                symbol=symbol.upper(),
                timeframe=timeframe,
                open_time=datetime.fromtimestamp(ts_sec, tz=timezone.utc),
                open=float(row[3]),
                high=float(row[2]),
                low=float(row[1]),
                close=float(row[4]),
                volume=float(row[5]),
            )
        )
    candles.sort(key=lambda c: c.open_time)
    return candles


class OkxPublicProvider:
    name = "okx"
    candle_source = "okx_public_spot_incremental"
    funding_source = "okx_public_swap_funding"
    funding_info_source = "okx_public_funding_cadence"

    _BAR_MAP = {
        "15m": "15m",
        "1h": "1H",
        "4h": "4H",
        "1d": "1D",
    }

    def fetch_candles(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> list[Candle]:
        base, quote = _split_usdt_symbol(symbol)
        inst_id = f"{base}-{quote}"
        bar = self._BAR_MAP.get(timeframe, "1H")
        payload = _http_get_json(
            "https://www.okx.com/api/v5/market/candles",
            {"instId": inst_id, "bar": bar, "limit": 100},
        )
        candles = parse_okx_candles(symbol, timeframe, payload if isinstance(payload, dict) else {})
        return [c for c in candles if start <= c.open_time <= end] or candles

    def fetch_funding_history(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
    ) -> list[FundingRate]:
        base, quote = _split_usdt_symbol(symbol)
        inst_id = f"{base}-{quote}-SWAP"
        payload = _http_get_json(
            "https://www.okx.com/api/v5/public/funding-rate-history",
            {"instId": inst_id, "limit": 100},
        )
        rates = parse_okx_funding_history(symbol, payload if isinstance(payload, dict) else {})
        return [r for r in rates if start <= r.funding_time <= end] or rates

    def fetch_funding_info(
        self,
        *,
        observed_at: datetime,
        symbols: Sequence[str] = (),
    ) -> list[FundingCadenceObservation]:
        return [
            FundingCadenceObservation(
                symbol=sym.upper(),
                observed_at=observed_at,
                interval_hours=8,
                source_status="OKX_PUBLIC_SWAP_8H",
            )
            for sym in symbols
        ]


class CoinbasePublicProvider:
    name = "coinbase"
    candle_source = "coinbase_public_spot_incremental"
    funding_source = "coinbase_spot_only_no_funding"
    funding_info_source = "coinbase_spot_only_no_funding"

    _GRANULARITY_MAP = {
        "15m": 900,
        "1h": 3600,
        "6h": 21600,
        "1d": 86400,
    }

    def fetch_candles(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> list[Candle]:
        base, _ = _split_usdt_symbol(symbol)
        product_id = f"{base}-USD"
        granularity = self._GRANULARITY_MAP.get(timeframe, 3600)
        payload = _http_get_json(
            f"https://api.exchange.coinbase.com/products/{product_id}/candles",
            {"granularity": granularity},
        )
        candles = parse_coinbase_candles(symbol, timeframe, payload if isinstance(payload, list) else [])
        return [c for c in candles if start <= c.open_time <= end] or candles

    def fetch_funding_history(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
    ) -> list[FundingRate]:
        return []

    def fetch_funding_info(
        self,
        *,
        observed_at: datetime,
        symbols: Sequence[str] = (),
    ) -> list[FundingCadenceObservation]:
        return [
            FundingCadenceObservation(
                symbol=sym.upper(),
                observed_at=observed_at,
                interval_hours=8,
                source_status="SPOT_ONLY_NO_FUNDING",
            )
            for sym in symbols
        ]


class BinancePublicProvider:
    name = "binance"
    candle_source = "binance_spot_public_incremental"
    funding_source = "binance_usdm_public_incremental"
    funding_info_source = "binance_usdm_public_funding_info"

    def fetch_candles(
        self,
        symbol: str,
        timeframe: str,
        start: datetime,
        end: datetime,
    ) -> list[Candle]:
        return fetch_binance_spot_history(symbol, timeframe, start, end)

    def fetch_funding_history(
        self,
        symbol: str,
        start: datetime,
        end: datetime,
    ) -> list[FundingRate]:
        return fetch_binance_funding_history(symbol, start, end)

    def fetch_funding_info(
        self,
        *,
        observed_at: datetime,
        symbols: Sequence[str] = (),
    ) -> list[FundingCadenceObservation]:
        return fetch_binance_funding_info(observed_at=observed_at)


def create_market_data_provider(name: str | None = None) -> MarketDataProvider:
    selected = (name or os.getenv("AARS_DATA_PROVIDER") or "okx").strip().lower()
    if selected == "okx":
        return OkxPublicProvider()
    if selected == "coinbase":
        return CoinbasePublicProvider()
    if selected == "binance":
        return BinancePublicProvider()
    raise ValueError(f"Unsupported AARS_DATA_PROVIDER: {selected!r} (expected okx|coinbase|binance)")
