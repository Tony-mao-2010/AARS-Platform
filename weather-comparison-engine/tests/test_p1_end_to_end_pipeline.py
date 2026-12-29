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
