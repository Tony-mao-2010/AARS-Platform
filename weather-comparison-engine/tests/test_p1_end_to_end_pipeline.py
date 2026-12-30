from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

from weather_comparison_engine.storage.wal_state_store import WalStateStore

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_p1_pipeline_cycle.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("run_p1_pipeline_cycle", SCRIPT_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_p1_end_to_end_pipeline_wires_bucket_engine_graduation_and_wal(tmp_path: Path) -> None:
    rules_dir = tmp_path / "weather-rules-research" / "data" / "outputs"
    comp_dir = tmp_path / "weather-comparison-engine" / "data" / "outputs"
    rules_dir.mkdir(parents=True, exist_ok=True)
    comp_dir.mkdir(parents=True, exist_ok=True)

    # Seed explicit NWP + TAF snapshot with 2.0C divergence (ZSPD 2026-12-30 case)
    (rules_dir / "zspd_taf_bias_snapshot.json").write_text(
        json.dumps(
            {
                "schema_version": "station_taf_bias_snapshot.v2",
                "station_code": "ZSPD",
                "init_run_utc": "2026-12-29T00:00:00+00:00",
                "best_match_used": False,
                "rolling_7d_bias": {
                    "days_evaluated": 7,
                    "daily_records": [{"local_date": "2026-12-28", "error_c": -0.8, "wind_deg": 310.0}],
                },
                "forward_outlook": [
                    {
                        "local_date": "2026-12-30",
                        "ecmwf_ifs025_max_c": 13.9,
                        "gfs_seamless_max_c": 14.1,
                        "taf_max_c": 12.0,
                        "wind_direction_deg": 130.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (comp_dir / "training_samples.jsonl").write_text(
        json.dumps(
            {
                "market_family": "station_temperature",
                "event_id": "ev_1",
                "station_id": "ZSPD",
                "market_id": "m_1",
                "target_date": "2026-12-29",
                "timestamp": "2026-12-29T06:00:00Z",
                "model_probability": 0.8,
                "market_probability": 0.6,
                "outcome": "YES",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    mod = _load_module()
    res = mod.run_p1_pipeline_cycle(
        tmp_path,
        now_utc=datetime(2026, 12, 29, 14, 0, 0, tzinfo=timezone.utc),
    )

    assert res["best_match_used"] is False
    assert res["regime_flag"] == "NO_TRADE_REGIME_DIVERGENCE"
    assert res["calibration_mode"] == "SHADOW_ONLY"
    assert res["live_execution_authorized"] is False
    assert res["wal_journal_mode"] == "wal"
    assert len(res["station_evaluations"]) == 1
    assert res["station_evaluations"][0]["position_scale"] == 0.0

    # Verify WAL persistence and atomic read-only JSON export
    exported_path = comp_dir / "p1_pipeline_status.json"
    assert exported_path.exists()
    exported = json.loads(exported_path.read_text(encoding="utf-8"))
    assert exported["best_match_used"] is False
    assert exported["regime_flag"] == "NO_TRADE_REGIME_DIVERGENCE"
    assert exported["calibration_mode"] == "SHADOW_ONLY"

    wal = WalStateStore(comp_dir / "aars_core_state.sqlite")
    stored = wal.get_state("p1_pipeline_status")
    assert stored is not None
    assert stored["regime_flag"] == "NO_TRADE_REGIME_DIVERGENCE"


def test_klga_2f_custom_bucket_integration_and_probability_sum() -> None:
    from weather_comparison_engine.probability.station_bucket_engine import (
        build_klga_2f_buckets,
        fahrenheit_to_celsius,
        integrate_discrete_buckets,
        parse_polymarket_bucket_spec,
    )

    spec_to = parse_polymarket_bucket_spec("46°F to 47°F")
    assert spec_to["lower_f"] == 45.5
    assert spec_to["upper_f"] == 47.5

    spec_dash = parse_polymarket_bucket_spec("48-49°F")
    assert spec_dash["lower_f"] == 47.5
    assert spec_dash["upper_f"] == 49.5

    spec_le = parse_polymarket_bucket_spec("<=45°F")
    assert spec_le["lower_f"] is None
    assert spec_le["upper_f"] == 45.5

    spec_ge = parse_polymarket_bucket_spec(">=58°F")
    assert spec_ge["lower_f"] == 57.5
    assert spec_ge["upper_f"] is None

    # Full custom partition mixing Polymarket formats
    custom_labels = [
        {"label": "<=45°F"},
        {"label": "46°F to 47°F"},
        {"label": "48-49°F"},
        {"label": "50°F to 51°F"},
        {"label": "52-53°F"},
        {"label": "54°F to 55°F"},
        {"label": "56-57°F"},
        {"label": ">=58°F"},
    ]
    probs = integrate_discrete_buckets(
        mean_c=fahrenheit_to_celsius(48.4),
        sigma_c=1.3,
        buckets=custom_labels,
        default_unit="fahrenheit",
    )
    total_p = sum(b["probability"] for b in probs)
    assert abs(total_p - 1.0) < 1e-6
    # Peak should be in 48-49°F bucket
    peak = max(probs, key=lambda b: b["probability"])
    assert peak["label"] == "48-49°F"

    # Helper builder also sums strictly to 1.0
    built = build_klga_2f_buckets(49)
    built_probs = integrate_discrete_buckets(
        mean_c=fahrenheit_to_celsius(49.0),
        sigma_c=1.2,
        buckets=built,
    )
    assert abs(sum(b["probability"] for b in built_probs) - 1.0) < 1e-6


def test_p1_pipeline_dual_site_zspd_and_klga_wal_export(tmp_path: Path) -> None:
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
                "rolling_7d_bias": {"daily_records": []},
                "forward_outlook": [
                    {
                        "local_date": "2026-12-30",
                        "ecmwf_ifs025_max_c": 12.0,
                        "gfs_seamless_max_c": 12.8,
                        "taf_max_c": 13.0,
                        "wind_direction_deg": 110.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (rules_dir / "klga_taf_bias_snapshot.json").write_text(
        json.dumps(
            {
                "station_code": "KLGA",
                "unit": "fahrenheit",
                "init_run_utc": "2026-12-30T00:00:00+00:00",
                "best_match_used": False,
                "rolling_7d_bias": {"daily_records": []},
                "forward_outlook": [
                    {
                        "local_date": "2026-12-30",
                        "ecmwf_ifs025_max_c": 8.9,  # ~48.0°F
                        "gfs_seamless_max_c": 9.4,  # ~48.9°F
                        "taf_max_c": 9.0,
                        "wind_direction_deg": 240.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    mod = _load_module()
    res = mod.run_p1_pipeline_cycle(
        tmp_path,
        now_utc=datetime(2026, 12, 30, 6, 0, 0, tzinfo=timezone.utc),
        allow_live_klga_fetch=False,
    )
    assert res["best_match_used"] is False
    assert res["stations_evaluated"] == ["ZSPD", "KLGA"]
    assert len(res["station_evaluations"]) == 2
    klga_ev = [e for e in res["station_evaluations"] if e["station_code"] == "KLGA"][0]
    assert klga_ev["bucket_unit"] == "fahrenheit"
    assert klga_ev["bucket_width_f"] == 2
    assert abs(sum(b["probability"] for b in klga_ev["buckets"]) - 1.0) < 1e-6
    assert any("°F to " in b["label"] for b in klga_ev["buckets"])

