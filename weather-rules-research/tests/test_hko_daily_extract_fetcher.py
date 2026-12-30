from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from weather_rules_research.official_obs.hko_daily_extract_fetcher import (
    archive_hko_daily_extract_append_only,
    hko_temp_matches_gamma_label,
    parse_hko_daily_extract_payload,
    reconcile_hko_record_with_gamma,
)
from weather_rules_research.official_obs.oracle_settlement_pipeline import load_oracle_spec

SAMPLE_HKO_PAYLOAD = json.dumps(
    {
        "stn": {
            "data": [
                {
                    "month": 12,
                    "dayData": [
                        ["21", "1025.4", "15.7", "12.6", " 9.5"],
                        ["22", "1021.4", "19.5", "17.0", "13.8"],
                        ["28", "1023.3", "17.0", "14.7", "12.1"],
                        ["29", "1021.4", "20.8", "18.0", "14.8"],
                        ["Mean/Total", "1019.3", "22.2", "20.1", "18.1"],
                    ],
                }
            ]
        }
    }
)


def test_parse_hko_daily_extract_preserves_exact_0_1c() -> None:
    recs = parse_hko_daily_extract_payload(SAMPLE_HKO_PAYLOAD, year=2026, month=12)
    assert set(recs.keys()) == {"2026-12-21", "2026-12-22", "2026-12-28", "2026-12-29"}
    assert recs["2026-12-21"]["absolute_daily_max_c"] == 15.7
    assert recs["2026-12-21"]["floor_bucket_c"] == 15
    assert recs["2026-12-21"]["rounding_mode"] == "none_0.1c_exact"
    assert recs["2026-12-29"]["absolute_daily_max_c"] == 20.8
    assert recs["2026-12-29"]["floor_bucket_c"] == 20


def test_hko_append_only_archive_writes_sha256_and_deduplicates_ledger(tmp_path: Path) -> None:
    res1 = archive_hko_daily_extract_append_only(
        SAMPLE_HKO_PAYLOAD,
        year=2026,
        month=12,
        archive_dir=tmp_path,
        source_url="https://www.weather.gov.hk/cis/dailyExtract/dailyExtract_202612.xml",
        fetched_at_utc=datetime(2026, 12, 30, 7, 0, 0, tzinfo=timezone.utc),
    )
    res2 = archive_hko_daily_extract_append_only(
        SAMPLE_HKO_PAYLOAD,
        year=2026,
        month=12,
        archive_dir=tmp_path,
        source_url="https://www.weather.gov.hk/cis/dailyExtract/dailyExtract_202612.xml",
        fetched_at_utc=datetime(2026, 12, 30, 8, 0, 0, tzinfo=timezone.utc),
    )
    assert res1["manifest"]["raw_sha256"] == res2["manifest"]["raw_sha256"]
    assert Path(res1["manifest"]["raw_file"]).exists()
    ledger_lines = (tmp_path / "HKO" / "hko_archive_ledger.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(ledger_lines) == 1


def test_hko_reconcile_floor_bucket_and_mismatch_quarantine() -> None:
    assert hko_temp_matches_gamma_label(15.7, "15°C") is True
    assert hko_temp_matches_gamma_label(15.7, "16°C") is False
    assert hko_temp_matches_gamma_label(20.8, "20°C") is True
    assert hko_temp_matches_gamma_label(12.9, "12°C or below") is True
    assert hko_temp_matches_gamma_label(22.4, "22°C or higher") is True

    recs = parse_hko_daily_extract_payload(SAMPLE_HKO_PAYLOAD, year=2026, month=12)
    matched = reconcile_hko_record_with_gamma(
        local_date="2026-12-21",
        hko_record=recs["2026-12-21"],
        gamma_event={
            "id": "1585319",
            "slug": "highest-temperature-in-hong-kong-on-december-21-2026",
            "closed": True,
            "markets": [{"groupItemTitle": "15°C", "outcomePrices": '["1", "0"]'}],
        },
    )
    assert matched["label_status"] == "VERIFIED_LABEL"
    assert matched["eligible_for_training"] is True

    mismatched = reconcile_hko_record_with_gamma(
        local_date="2026-12-21",
        hko_record=recs["2026-12-21"],
        gamma_event={
            "id": "1585319",
            "slug": "highest-temperature-in-hong-kong-on-december-21-2026",
            "closed": True,
            "markets": [{"groupItemTitle": "16°C", "outcomePrices": '["1", "0"]'}],
        },
    )
    assert mismatched["label_status"] == "QUARANTINED_ORACLE_MISMATCH"
    assert mismatched["eligible_for_training"] is False


def test_hko_oracle_spec_verified_and_forbids_metar_fallback() -> None:
    spec = load_oracle_spec("HKO")
    assert spec["verification_status"] == "VERIFIED_ORACLE"
    assert spec["rounding_mode"] == "none_0.1c_exact"
    assert spec["bucket_mapping"] == "floor_0.1c_bucket"
    assert spec["fallback_source"] is None
    assert spec["forbid_metar_fallback"] is True
