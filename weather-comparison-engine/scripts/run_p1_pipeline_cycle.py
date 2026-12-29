"""P1/P2 Main Pipeline Wiring: explicit NWP + Student-t bucket engine + graduation gate -> SQLite WAL + read-only JSON.

Eliminates isolated modules by wiring station_bucket_engine, calibration_graduation_gate,
and WalStateStore into a single auditable cycle invoked by ops-sync.
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from weather_comparison_engine.probability.station_bucket_engine import (
    ModelForecastInput,
    evaluate_station_bucket_distribution,
)
from weather_comparison_engine.storage.wal_state_store import WalStateStore
from weather_comparison_engine.validation.calibration_graduation_gate import (
    evaluate_family_graduation_and_breaker,
)

DEFAULT_PLATFORM_ROOT = Path("/home/antigravity/bujjikojinki-Tony/AARS-Platform")


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _default_celsius_buckets(center: int) -> list[dict[str, Any]]:
    buckets = [{"label": f"<={center - 3}C", "lower_c": None, "upper_c": center - 2.5}]
    for k in range(center - 2, center + 3):
        buckets.append({"label": f"{k}C", "lower_c": k - 0.5, "upper_c": k + 0.5})
    buckets.append({"label": f">={center + 3}C", "lower_c": center + 2.5, "upper_c": None})
    return buckets


def run_p1_pipeline_cycle(
    platform_root: Path,
    *,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    rules_dir = platform_root / "weather-rules-research" / "data" / "outputs"
    comp_dir = platform_root / "weather-comparison-engine" / "data" / "outputs"
    comp_dir.mkdir(parents=True, exist_ok=True)

    taf_bias = _read_json(rules_dir / "zspd_taf_bias_snapshot.json") or {}
    training_path = comp_dir / "training_samples.jsonl"
    training_events: list[dict[str, Any]] = []
    if training_path.exists():
        for line in training_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                training_events.append(json.loads(line))

    # 1. Run P0.1 station_bucket_engine on ZSPD forward outlook using explicit named NWP models
    station_evaluations: list[dict[str, Any]] = []
    init_run = str(taf_bias.get("init_run_utc") or now.replace(minute=0, second=0, microsecond=0).isoformat())
    daily_records = (taf_bias.get("rolling_7d_bias") or {}).get("daily_records") or []
    history_records = [
        {
            "error_c": rec.get("error_c"),
            "age_days": float(idx),
            "wind_deg": rec.get("wind_deg"),
        }
        for idx, rec in enumerate(reversed(daily_records))
        if isinstance(rec, dict) and rec.get("error_c") is not None
    ]

    for row in (taf_bias.get("forward_outlook") or [])[:2]:
        if not isinstance(row, dict):
            continue
        models: list[ModelForecastInput] = []
        if row.get("ecmwf_ifs025_max_c") is not None:
            models.append(ModelForecastInput("ecmwf_ifs025", init_run, float(row["ecmwf_ifs025_max_c"]), 0.4))
        if row.get("gfs_seamless_max_c") is not None:
            models.append(ModelForecastInput("gfs_seamless", init_run, float(row["gfs_seamless_max_c"]), 0.5))
        if not models:
            continue
        center = round(sum(m.forecast_max_c for m in models) / len(models))
        ev = evaluate_station_bucket_distribution(
            station_code=str(taf_bias.get("station_code") or "ZSPD"),
            target_date=str(row.get("local_date") or ""),
            model_forecasts=models,
            taf_max_c=row.get("taf_max_c"),
            wind_direction_deg=row.get("wind_direction_deg"),
            history_records=history_records,
            buckets=_default_celsius_buckets(center),
            has_t_group_precision=False,
            metar_trend_confirmed=False,
        )
        station_evaluations.append(ev)

    primary_regime = station_evaluations[0]["regime_flag"] if station_evaluations else "NO_EXPLICIT_FORECAST"

    # 2. Run P2 calibration graduation gate + circuit breaker per family
    family_gates = {
        fam: evaluate_family_graduation_and_breaker(training_events, market_family=fam)
        for fam in ("station_temperature", "global_temperature_index", "sea_ice_extent")
    }
    station_cal_mode = family_gates["station_temperature"]["deployment_mode"]

    status_payload = {
        "schema_version": "p1_pipeline_status.v1",
        "generated_at": now.isoformat(),
        "best_match_used": False,
        "regime_flag": primary_regime,
        "calibration_mode": station_cal_mode,
        "live_execution_authorized": False,
        "station_evaluations": station_evaluations,
        "family_graduation_gates": family_gates,
    }

    # 3. Persist transactionally into SQLite WAL and export atomic read-only JSON snapshot
    wal = WalStateStore(comp_dir / "aars_core_state.sqlite")
    wal.put_state("p1_pipeline_status", status_payload, record_history=True, updated_at_utc=now.isoformat())
    for key in ("source_policy_status", "monitoring_status", "gate_stack_api", "actual_vs_forecast_eval"):
        p = comp_dir / f"{key}.json"
        if p.exists():
            wal.put_state(key, json.loads(p.read_text(encoding="utf-8")), record_history=False, updated_at_utc=now.isoformat())
    exported_json = wal.export_readonly_json_snapshot("p1_pipeline_status", comp_dir / "p1_pipeline_status.json")

    status_payload["wal_journal_mode"] = wal.journal_mode()
    status_payload["exported_snapshot"] = str(exported_json)
    return status_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run integrated P0/P1/P2 main pipeline cycle.")
    parser.add_argument("--platform-root", type=Path, default=DEFAULT_PLATFORM_ROOT)
    args = parser.parse_args()
    res = run_p1_pipeline_cycle(args.platform_root)
    print(
        f"[p1-pipeline] best_match_used={res['best_match_used']} "
        f"regime_flag={res['regime_flag']} calibration_mode={res['calibration_mode']} "
        f"wal={res['wal_journal_mode']} evals={len(res['station_evaluations'])} "
        f"live_exec={res['live_execution_authorized']}"
    )


if __name__ == "__main__":
    main()
