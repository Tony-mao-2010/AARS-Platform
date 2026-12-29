from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "collect_actual_vs_forecast_eval.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("collect_actual_vs_forecast_eval", SCRIPT_PATH)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _seed_platform_fixture(root: Path) -> Path:
    rules_dir = root / "weather-rules-research" / "data" / "outputs"
    comp_dir = root / "weather-comparison-engine" / "data" / "outputs"
    ingest_dir = root / "polymarket-weather-ingest" / "data" / "outputs"
    for d in (rules_dir, comp_dir, ingest_dir):
        d.mkdir(parents=True, exist_ok=True)

    (rules_dir / "global_temperature_index_snapshot.json").write_text(
        json.dumps({"data_as_of": "2026-11", "ytd_anomaly_c": 1.3118, "rank": 1, "band": "top_1"}),
        encoding="utf-8",
    )
    (rules_dir / "sea_ice_extent_snapshot.json").write_text(
        json.dumps({"data_as_of": "2026-12-27", "min_extent": 4.574, "latest_extent": 11.896}),
        encoding="utf-8",
    )
    (rules_dir / "forecast_realtime_snapshot.json").write_text(
        json.dumps(
            {
                "timestamp": "2026-12-29T06:55:00+00:00",
                "market_id": "678686",
                "variable_name": "global_temperature_index",
                "value": 1,
                "model_band": "top_1",
                "confidence_score": 1.0,
                "source_mode": "Global temperature index snapshot",
            }
        ),
        encoding="utf-8",
    )
    (rules_dir / "official_label_summary.json").write_text(json.dumps({"record_count": 9}), encoding="utf-8")
    (rules_dir / "station_settlement_records.json").write_text(json.dumps([{"market_id": "m1"}]), encoding="utf-8")

    (ingest_dir / "market_realtime_simple_global_temperature_index.json").write_text(
        json.dumps(
            {
                "market_id": "678686",
                "market_family": "global_temperature_index",
                "market_question": "Will 2026 be the hottest year on record?",
                "updated_at": "2026-12-29T06:55:20+00:00",
                "market_probability": 0.983,
                "yes_price": 0.983,
                "no_price": 0.017,
                "market_band": "top_3",
            }
        ),
        encoding="utf-8",
    )
    (ingest_dir / "market_realtime_simple_station_temperature.json").write_text(
        json.dumps(
            {
                "market_id": "2290078",
                "market_family": "station_temperature",
                "market_question": "Will the highest temperature in Jinan be 15C or below?",
                "updated_at": "2026-12-29T06:55:20+00:00",
                "market_probability": None,
                "yes_price": None,
                "no_price": None,
                "market_band": None,
            }
        ),
        encoding="utf-8",
    )
    (ingest_dir / "market_realtime_simple_unknown.json").write_text(
        json.dumps(
            {
                "market_id": "1074058",
                "market_family": "unknown",
                "market_question": "Will any Category 5 hurricane make landfall in the US?",
                "updated_at": "2026-12-29T06:55:20+00:00",
                "market_probability": 0.001,
                "yes_price": 0.001,
                "no_price": 0.999,
                "market_band": "26_or_below",
            }
        ),
        encoding="utf-8",
    )

    (comp_dir / "comparison_history.json").write_text(
        json.dumps(
            [
                {
                    "timestamp": "2026-12-29T06:54:05+00:00",
                    "market_id": "678686",
                    "model_value": 1,
                    "model_band": "top_1",
                    "market_band": "top_3",
                    "confidence_adjusted_gap": 2.0,
                    "comparison_status": "strong_divergence",
                }
            ]
        ),
        encoding="utf-8",
    )
    (comp_dir / "latest_dashboard_rows.json").write_text(json.dumps([{"market_id": "678686"}]), encoding="utf-8")
    (comp_dir / "label_coverage_report.json").write_text(
        json.dumps(
            {
                "status": "blocked",
                "tracked_rows": 40,
                "labeled_rows": 4,
                "labeled_ratio": 0.1,
                "minimum_labeled_rows": 25,
                "minimum_labeled_ratio": 0.2,
                "blockers": ["labeled_rows_below_min"],
            }
        ),
        encoding="utf-8",
    )
    (comp_dir / "model_validation_report.json").write_text(
        json.dumps(
            {
                "generated_at": "2026-12-29T06:55:30+00:00",
                "model_id": "heuristic_shadow_probability_v1",
                "deployment_mode": "shadow",
                "approved_for_live": False,
                "calibration_status": "not_calibrated",
                "sample_count": 40,
                "labeled_sample_count": 4,
                "validation_metrics": {"brier_score": 0.1628, "calibration_error": 0.3933},
            }
        ),
        encoding="utf-8",
    )
    (comp_dir / "source_policy_status.json").write_text(
        json.dumps({"overall_status": "healthy", "counts": {"fresh": 13, "stale": 0, "unavailable": 0}}),
        encoding="utf-8",
    )
    (comp_dir / "monitoring_status.json").write_text(
        json.dumps({"overall_status": "degraded", "counts": {"healthy": 8, "warning": 0, "blocked": 2}}),
        encoding="utf-8",
    )
    (comp_dir / "gate_stack_api.json").write_text(
        json.dumps({"can_execute": False, "primary_block_reason": "monitoring_not_healthy", "block_reasons": ["execution_not_ready"]}),
        encoding="utf-8",
    )
    (comp_dir / "schema_validation_report.json").write_text(
        json.dumps({"generated_at": "2026-04-17T12:41:38+00:00", "status": "valid"}),
        encoding="utf-8",
    )

    omb_receipt = root / "last_sync_summary.json"
    omb_receipt.write_text(
        json.dumps({"synced_at": "2026-12-29T06:45:53+00:00", "total_omb_tasks": 3, "execution_authorized": False}),
        encoding="utf-8",
    )
    return omb_receipt


def test_tc01_collect_evaluation_extracts_actual_and_forecast(tmp_path: Path) -> None:
    mod = _load_module()
    omb_receipt = _seed_platform_fixture(tmp_path)
    report = mod.collect_evaluation(
        tmp_path,
        omb_receipt,
        now=datetime(2026, 12, 29, 6, 56, 0, tzinfo=timezone.utc),
    )

    assert report["schema_version"] == "actual_vs_forecast_eval.v1"
    assert report["actual_observations"]["nasa_giss"]["rank"] == 1
    assert report["actual_observations"]["nsidc_sea_ice"]["min_extent"] == 4.574
    assert len(report["market_cases"]) == 3
    assert report["runtime_health"]["omb_bridge"]["total_omb_tasks"] == 3


def test_tc02_detects_market_band_mapping_and_unpriced_station_anomalies(tmp_path: Path) -> None:
    mod = _load_module()
    omb_receipt = _seed_platform_fixture(tmp_path)
    report = mod.collect_evaluation(tmp_path, omb_receipt)
    finding_ids = {f["id"] for f in report["findings"]}

    assert "FIND-BAND-ORDINAL-678686" in finding_ids
    assert "FIND-BAND-UNKNOWN-1074058" in finding_ids
    assert "FIND-UNPRICED-STATION-2290078" in finding_ids


def test_tc03_detects_label_coverage_calibration_and_stale_schema(tmp_path: Path) -> None:
    mod = _load_module()
    omb_receipt = _seed_platform_fixture(tmp_path)
    report = mod.collect_evaluation(tmp_path, omb_receipt)
    finding_ids = {f["id"] for f in report["findings"]}

    assert "FIND-LABEL-COVERAGE-LOW" in finding_ids
    assert "FIND-CALIBRATION-ERROR-HIGH" in finding_ids
    assert "FIND-STALE-SCHEMA-REPORT" in finding_ids


def test_tc04_preserves_safety_gate_invariants(tmp_path: Path) -> None:
    mod = _load_module()
    omb_receipt = _seed_platform_fixture(tmp_path)
    report = mod.collect_evaluation(tmp_path, omb_receipt)

    assert report["runtime_health"]["gate_stack_can_execute"] is False
    assert report["model_validation"]["approved_for_live"] is False
    assert report["runtime_health"]["omb_bridge"]["execution_authorized"] is False


def test_tc05_atomic_write_leaves_no_tmp_and_no_secret(tmp_path: Path) -> None:
    mod = _load_module()
    omb_receipt = _seed_platform_fixture(tmp_path)
    report = mod.collect_evaluation(tmp_path, omb_receipt)
    out = tmp_path / "out" / "actual_vs_forecast_eval.json"
    mod._write_json_atomic(out, report)

    raw = out.read_text(encoding="utf-8")
    assert "apiKey" not in raw
    assert [p.name for p in out.parent.iterdir()] == ["actual_vs_forecast_eval.json"]


def test_tc06_leakage_free_calibrated_ece_below_threshold_clears_high_finding(tmp_path: Path) -> None:
    mod = _load_module()
    omb_receipt = _seed_platform_fixture(tmp_path)
    mv_path = tmp_path / "weather-comparison-engine" / "data" / "outputs" / "model_validation_report.json"
    mv = json.loads(mv_path.read_text(encoding="utf-8"))
    mv["calibrated_shadow_evaluation"] = {
        "method": "walk_forward_platt_l2",
        "status": "evaluated",
        "leakage_free": True,
        "out_of_fold_sample_count": 15,
        "calibrated_metrics": {"calibration_error": 0.0893, "brier_score": 0.0088},
    }
    mv_path.write_text(json.dumps(mv), encoding="utf-8")

    report = mod.collect_evaluation(tmp_path, omb_receipt)
    finding_ids = {f["id"] for f in report["findings"]}
    assert "FIND-CALIBRATION-ERROR-HIGH" not in finding_ids
    assert report["model_validation"]["approved_for_live"] is False
