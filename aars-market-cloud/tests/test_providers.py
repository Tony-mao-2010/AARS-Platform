from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from aars_market.ingestion import IncrementalIngestor
from aars_market.models import Candle, FundingCadenceObservation, FundingRate
from aars_market.providers import (
    CoinbasePublicProvider,
    OkxPublicProvider,
    create_market_data_provider,
    parse_coinbase_candles,
    parse_okx_candles,
    parse_okx_funding_history,
)
from aars_market.storage import MarketStore


def test_parse_okx_candles_and_funding() -> None:
    candle_payload = {
        "code": "0",
        "data": [
            ["1767000000000", "95000", "95500", "94800", "95200", "123.45", "0", "0", "1"],
            ["1766996400000", "94500", "95100", "94400", "95000", "98.10", "0", "0", "1"],
        ],
    }
    candles = parse_okx_candles("BTCUSDT", "1h", candle_payload)
    assert len(candles) == 2
    assert candles[0].open_time < candles[1].open_time
    assert candles[1].close == 95200.0

    funding_payload = {
        "code": "0",
        "data": [
            {"instId": "BTC-USDT-SWAP", "fundingTime": "1767000000000", "realizedRate": "0.00012"},
        ],
    }
    rates = parse_okx_funding_history("BTCUSDT", funding_payload)
    assert len(rates) == 1
    assert rates[0].funding_rate == pytest.approx(0.00012)


def test_parse_coinbase_candles_and_provider_factory() -> None:
    payload = [
        [1767000000, 94800.0, 95500.0, 95000.0, 95200.0, 45.2],
    ]
    candles = parse_coinbase_candles("BTCUSDT", "1h", payload)
    assert len(candles) == 1
    assert candles[0].open == 95000.0
    assert candles[0].high == 95500.0
    assert candles[0].low == 94800.0
    assert candles[0].close == 95200.0

    assert isinstance(create_market_data_provider("okx"), OkxPublicProvider)
    assert isinstance(create_market_data_provider("coinbase"), CoinbasePublicProvider)
    with pytest.raises(ValueError):
        create_market_data_provider("unknown_exchange")


def test_incremental_ingestor_runs_with_pluggable_provider(tmp_path: Path) -> None:
    class FakeCompliantProvider:
        name = "okx"
        candle_source = "okx_public_spot_incremental"
        funding_source = "okx_public_swap_funding"
        funding_info_source = "okx_public_funding_cadence"

        def fetch_candles(self, symbol, timeframe, start, end):
            return [
                Candle(symbol, timeframe, datetime(2026, 12, 29, 12, 0, tzinfo=timezone.utc), 100, 105, 99, 104, 10)
            ]

        def fetch_funding_history(self, symbol, start, end):
            return [
                FundingRate(symbol, datetime(2026, 12, 29, 8, 0, tzinfo=timezone.utc), 0.0001)
            ]

        def fetch_funding_info(self, *, observed_at, symbols=()):
            return [FundingCadenceObservation(s, observed_at, 8, source_status="OKX_PUBLIC_SWAP_8H") for s in symbols]

    store = MarketStore(tmp_path / "test.sqlite")
    store.init_db()
    ingestor = IncrementalIngestor(store, symbols=("BTCUSDT",), provider=FakeCompliantProvider())
    summary = ingestor.run_cycle(now=datetime(2026, 12, 29, 13, 0, tzinfo=timezone.utc))
    assert summary["status"] == "SUCCESS"
    assert summary["execution_mode"] == "PAPER_ONLY"
