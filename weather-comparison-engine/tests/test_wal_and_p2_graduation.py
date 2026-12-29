from __future__ import annotations

import json
from pathlib import Path

from weather_comparison_engine.storage.wal_state_store import WalStateStore
from weather_comparison_engine.validation.calibration_graduation_gate import (
    compute_psi,
    evaluate_family_graduation_and_breaker,
)


def test_wal_state_store_enables_wal_and_exports_atomic_json(tmp_path: Path) -> None:
    store = WalStateStore(tmp_path / "aars_state.sqlite")
    assert store.journal_mode() == "wal"

    payload = {"schema_version": "gate_stack_api.v1", "can_execute": False, "status": "degraded"}
    store.put_state("gate_stack_api", payload, record_history=True)
    loaded = store.get_state("gate_stack_api")
    assert loaded == payload

    out_json = tmp_path / "snapshots" / "gate_stack_api.json"
    exported = store.export_readonly_json_snapshot("gate_stack_api", out_json)
    assert exported == out_json
    assert json.loads(out_json.read_text(encoding="utf-8")) == payload
    assert [p.name for p in out_json.parent.iterdir()] == ["gate_stack_api.json"]


def test_p2_station_graduation_deduplicates_events_and_enforces_120_threshold() -> None:
    # 150 snapshots of ONLY 2 unique station-days must count as N_event=2, NOT 150
    dup_events = [
        {
            "market_family": "station_temperature",
            "market_id": f"m_{i % 2}",
            "target_date": f"2026-12-{10 + (i % 2):02d}",
            "timestamp": f"2026-12-10T00:{i % 60:02d}:00Z",
            "hours_to_expiry": 10.0,
            "model_probability": 0.85,
            "market_probability": 0.55,
            "outcome": "YES",
        }
        for i in range(150)
    ]
    res = evaluate_family_graduation_and_breaker(dup_events, market_family="station_temperature")
    assert res["independent_event_count"] == 2
    assert res["graduated"] is False
    assert res["deployment_mode"] == "SHADOW_ONLY"


def test_p2_macro_family_forbids_two_param_platt() -> None:
    res = evaluate_family_graduation_and_breaker([], market_family="global_temperature_index")
    assert res["two_param_platt_allowed"] is False
    assert res["calibration_method_policy"] == "conservative_temperature_scaling_only"


def test_p2_station_graduation_passes_with_120_good_events_and_trips_circuit_breaker_on_drift() -> None:
    # Build genuinely calibrated events: for p=0.90, 9/10 are YES; for p=0.10, 1/10 are YES -> ECE=0.0
    good_events = []
    for i in range(120):
        is_high = i % 2 == 0
        group_idx = (i // 2) % 10
        if is_high:
            p_model = 0.90
            p_market = 0.60
            outcome = "YES" if group_idx < 9 else "NO"
        else:
            p_model = 0.10
            p_market = 0.40
            outcome = "YES" if group_idx == 0 else "NO"
        good_events.append(
            {
                "market_family": "station_temperature",
                "market_id": f"zspd_{i}",
                "target_date": f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}",
                "timestamp": f"2026-{(i // 28) + 1:02d}-{(i % 28) + 1:02d}T06:00:00Z",
                "hours_to_expiry": 8.0 if i % 3 == 0 else (18.0 if i % 3 == 1 else 36.0),
                "model_probability": p_model,
                "market_probability": p_market,
                "outcome": outcome,
            }
        )
    ok = evaluate_family_graduation_and_breaker(
        good_events,
        market_family="station_temperature",
        baseline_feature_values=[10.0, 12.0, 14.0, 16.0] * 10,
        live_feature_values=[10.2, 12.1, 13.9, 15.8] * 10,
    )
    assert ok["independent_event_count"] == 120
    assert ok["graduated"] is True
    assert ok["circuit_breaker_triggered"] is False
    assert ok["overall_metrics"]["bss"] > 0.03
    assert set(ok["horizon_metrics"].keys()) == {"<12h", "12-24h", "24-48h"}
    assert ok["live_execution_authorized"] is False

    # Inject PSI feature shift > 0.25 -> must trip circuit breaker and revert to SHADOW_ONLY
    tripped = evaluate_family_graduation_and_breaker(
        good_events,
        market_family="station_temperature",
        baseline_feature_values=[10.0, 11.0, 12.0, 13.0] * 10,
        live_feature_values=[25.0, 26.0, 27.0, 28.0] * 10,
    )
    assert compute_psi([10.0, 11.0, 12.0, 13.0] * 10, [25.0, 26.0, 27.0, 28.0] * 10) > 0.25
    assert tripped["circuit_breaker_triggered"] is True
    assert tripped["graduated"] is False
    assert tripped["deployment_mode"] == "SHADOW_ONLY"


def test_p2_multi_bucket_same_station_day_counts_as_one_independent_event() -> None:
    # 1 station-day (ZSPD 2026-12-30) with 8 distinct temperature-bucket market_ids must count as 1 event
    same_day_buckets = [
        {
            "market_family": "station_temperature",
            "event_id": "1629805",
            "station_id": "ZSPD",
            "market_id": f"808557{i}",
            "target_date": "2026-12-30",
            "timestamp": f"2026-12-29T12:0{i}:00Z",
            "hours_to_expiry": 16.0,
            "model_probability": 0.90 if i == 5 else 0.10,
            "market_probability": 0.60 if i == 5 else 0.40,
            "outcome": "YES" if i == 5 else "NO",
        }
        for i in range(8)
    ]
    res = evaluate_family_graduation_and_breaker(same_day_buckets, market_family="station_temperature")
    assert res["independent_event_count"] == 1
    assert res["graduated"] is False
    assert res["deployment_mode"] == "SHADOW_ONLY"
