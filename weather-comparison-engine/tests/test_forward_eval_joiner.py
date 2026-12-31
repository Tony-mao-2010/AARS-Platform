from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

from weather_comparison_engine.validation.calibration_graduation_gate import (
    evaluate_family_graduation_and_breaker,
)

JOINER_PATH = Path(__file__).resolve().parents[1] / "scripts" / "join_forward_eval_samples.py"
PIPELINE_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_p1_pipeline_cycle.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_post_settlement_snapshot_is_strictly_rejected_zero_leakage(tmp_path: Path) -> None:
    comp_dir = tmp_path / "weather-comparison-engine" / "data" / "outputs"
    rules_dir = tmp_path / "weather-rules-research" / "data" / "outputs"
    comp_dir.mkdir(parents=True, exist_ok=True)
    rules_dir.mkdir(parents=True, exist_ok=True)

    # ZSPD 2026-12-30 settlement cutoff is 2026-12-31 00:00 Asia/Shanghai == 2026-12-30T16:00:00+00:00.
    # A snapshot captured at 2026-12-30T16:05:00+00:00 is POST-settlement and MUST be blocked.
    (comp_dir / "forward_forecast_ledger.jsonl").write_text(
        json.dumps(
            {
                "captured_at_utc": "2026-12-30T16:05:00+00:00",
                "capture_hour_utc": "2026-12-30T16:00:00Z",
                "station_code": "ZSPD",
                "target_date": "2026-12-30",
                "tz_name": "Asia/Shanghai",
                "bucket_unit": "celsius",
                "buckets": [{"label": "11C", "lower_c": 10.5, "upper_c": 11.5, "probability": 0.92}],
                "market_prices": {"11°C": 0.88, "12°C": 0.12},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    (rules_dir / "multisite_reconciliation_report.json").write_text(
        json.dumps(
            {
                "stations": {
                    "ZSPD": {
                        "unit": "celsius",
                        "tz_name": "Asia/Shanghai",
                        "reconciled_days": [
                            {
                                "local_date": "2026-12-30",
                                "event_id": "1629403",
                                "gamma_winning_label": "11°C",
                                "label_status": "VERIFIED_LABEL",
                                "eligible_for_training": True,
                            }
                        ],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    mod = _load("join_forward_eval_samples", JOINER_PATH)
    res = mod.join_forward_eval_samples(tmp_path)

    assert res["verified_labels_seen"] == 1
    assert res["joined_new"] == 0
    assert res["post_settlement_leakage_blocked"] == 1
    assert res["total_independent_events"] == 0
    assert not (comp_dir / "training_samples.jsonl").exists()


def test_pre_settlement_zspd_and_klga_join_idempotently_and_feed_graduation_gate(tmp_path: Path) -> None:
    comp_dir = tmp_path / "weather-comparison-engine" / "data" / "outputs"
    rules_dir = tmp_path / "weather-rules-research" / "data" / "outputs"
    comp_dir.mkdir(parents=True, exist_ok=True)
    rules_dir.mkdir(parents=True, exist_ok=True)

    ledger_rows = [
        # ZSPD 2026-12-30 at 04:00 UTC = 12:00 CST (strictly pre-settlement; 12h before cutoff)
        {
            "captured_at_utc": "2026-12-30T04:00:00+00:00",
            "capture_hour_utc": "2026-12-30T04:00:00Z",
            "station_code": "ZSPD",
            "target_date": "2026-12-30",
            "tz_name": "Asia/Shanghai",
            "bucket_unit": "celsius",
            "buckets": [
                {"label": "10C", "lower_c": 9.5, "upper_c": 10.5, "probability": 0.15},
                {"label": "11C", "lower_c": 10.5, "upper_c": 11.5, "probability": 0.75},
                {"label": "12C", "lower_c": 11.5, "upper_c": 12.5, "probability": 0.10},
            ],
            "market_prices": {"10°C": 0.20, "11°C": 0.65, "12°C": 0.15},
            "truncation_applied": True,
            "observed_max_so_far": 10,
        },
        # KLGA 2026-12-30 at 17:00 UTC = 12:00 EST (strictly pre-settlement; 12h before cutoff)
        {
            "captured_at_utc": "2026-12-30T17:00:00+00:00",
            "capture_hour_utc": "2026-12-30T17:00:00Z",
            "station_code": "KLGA",
            "target_date": "2026-12-30",
            "tz_name": "America/New_York",
            "bucket_unit": "fahrenheit",
            "buckets": [
                {"label": "42-43F", "lower_f": 41.5, "upper_f": 43.5, "probability": 0.25},
                {"label": "44-45F", "lower_f": 43.5, "upper_f": 45.5, "probability": 0.55},
                {"label": "46-47F", "lower_f": 45.5, "upper_f": 47.5, "probability": 0.20},
            ],
            "market_prices": {"42°F to 43°F": 0.30, "44°F to 45°F": 0.50, "46°F to 47°F": 0.20},
            "truncation_applied": False,
            "observed_max_so_far": None,
        },
        # Unverified station-day (must be skipped)
        {
            "captured_at_utc": "2026-12-30T04:00:00+00:00",
            "capture_hour_utc": "2026-12-30T04:00:00Z",
            "station_code": "ZBAA",
            "target_date": "2026-12-30",
            "tz_name": "Asia/Shanghai",
            "bucket_unit": "celsius",
            "buckets": [{"label": "2C", "lower_c": 1.5, "upper_c": 2.5, "probability": 0.80}],
            "market_prices": {"2°C": 0.70},
        },
    ]
    (comp_dir / "forward_forecast_ledger.jsonl").write_text(
        "\n".join(json.dumps(r) for r in ledger_rows) + "\n",
        encoding="utf-8",
    )
    (rules_dir / "multisite_reconciliation_report.json").write_text(
        json.dumps(
            {
                "stations": {
                    "ZSPD": {
                        "unit": "celsius",
                        "tz_name": "Asia/Shanghai",
                        "reconciled_days": [
                            {
                                "local_date": "2026-12-30",
                                "event_id": "1629403",
                                "gamma_winning_label": "11°C",
                                "label_status": "VERIFIED_LABEL",
                                "eligible_for_training": True,
                            }
                        ],
                    },
                    "KLGA": {
                        "unit": "fahrenheit",
                        "tz_name": "America/New_York",
                        "reconciled_days": [
                            {
                                "local_date": "2026-12-30",
                                "event_id": "1629801",
                                "gamma_winning_label": "42°F to 43°F",
                                "label_status": "VERIFIED_LABEL",
                                "eligible_for_training": True,
                            }
                        ],
                    },
                    "ZBAA": {
                        "unit": "celsius",
                        "tz_name": "Asia/Shanghai",
                        "reconciled_days": [
                            {
                                "local_date": "2026-12-30",
                                "event_id": "1629414",
                                "gamma_winning_label": "2°C",
                                "label_status": "QUARANTINED_ORACLE_MISMATCH",
                                "eligible_for_training": False,
                            }
                        ],
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    mod = _load("join_forward_eval_samples", JOINER_PATH)
    res1 = mod.join_forward_eval_samples(tmp_path)
    assert res1["verified_labels_seen"] == 2
    assert res1["skipped_unverified"] == 1
    assert res1["joined_new"] == 2
    assert res1["total_independent_events"] == 2

    rows = [
        json.loads(ln)
        for ln in (comp_dir / "training_samples.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(rows) == 2
    by_stn = {r["station_code"]: r for r in rows}
    # ZSPD: market favorite 11°C won -> YES
    assert by_stn["ZSPD"]["outcome"] == "YES"
    assert by_stn["ZSPD"]["model_probability"] == 0.75
    assert by_stn["ZSPD"]["market_probability"] == 0.65
    assert by_stn["ZSPD"]["hours_to_expiry"] == 12.0
    # KLGA: market favorite 44°F to 45°F lost to 42°F to 43°F -> NO
    assert by_stn["KLGA"]["outcome"] == "NO"
    assert by_stn["KLGA"]["model_probability"] == 0.55
    assert by_stn["KLGA"]["market_probability"] == 0.50

    gate = evaluate_family_graduation_and_breaker(rows, market_family="station_temperature")
    assert gate["independent_event_count"] == 2
    assert gate["deployment_mode"] == "SHADOW_ONLY"

    # Re-running joiner must be 100% idempotent
    res2 = mod.join_forward_eval_samples(tmp_path)
    assert res2["joined_new"] == 0
    assert res2["already_joined"] == 2
    assert res2["total_independent_events"] == 2


def test_p1_pipeline_appends_hourly_deduplicated_forward_ledger(tmp_path: Path) -> None:
    rules_dir = tmp_path / "weather-rules-research" / "data" / "outputs"
    comp_dir = tmp_path / "weather-comparison-engine" / "data" / "outputs"
    rules_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)

    (rules_dir / "zspd_taf_bias_snapshot.json").write_text(
        json.dumps(
            {
                "station_code": "ZSPD",
                "init_run_utc": "2026-12-30T00:00:00+00:00",
                "best_match_used": False,
                "rolling_7d_bias": {"days_evaluated": 0, "daily_records": []},
                "forward_outlook": [
                    {
                        "local_date": "2026-12-31",
                        "ecmwf_ifs025_max_c": 10.0,
                        "gfs_seamless_max_c": 10.4,
                        "taf_max_c": 10.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    mod = _load("run_p1_pipeline_cycle", PIPELINE_PATH)
    gamma_stub = {
        "highest-temperature-in-shanghai-on-december-31-2026": {
            "event_id": "1635000",
            "slug": "highest-temperature-in-shanghai-on-december-31-2026",
            "market_prices": {"10°C": 0.62, "11°C": 0.28},
        }
    }
    r1 = mod.run_p1_pipeline_cycle(
        tmp_path,
        now_utc=datetime(2026, 12, 31, 4, 10, tzinfo=timezone.utc),
        gamma_prices_by_slug=gamma_stub,
    )
    assert r1["forward_ledger_appended"] == 1
    # Same UTC hour 5 minutes later -> deduplicated (0 appended)
    r2 = mod.run_p1_pipeline_cycle(
        tmp_path,
        now_utc=datetime(2026, 12, 31, 4, 15, tzinfo=timezone.utc),
        gamma_prices_by_slug=gamma_stub,
    )
    assert r2["forward_ledger_appended"] == 0
    # Next UTC hour -> 1 new row appended
    r3 = mod.run_p1_pipeline_cycle(
        tmp_path,
        now_utc=datetime(2026, 12, 31, 5, 1, tzinfo=timezone.utc),
        gamma_prices_by_slug=gamma_stub,
    )
    assert r3["forward_ledger_appended"] == 1
