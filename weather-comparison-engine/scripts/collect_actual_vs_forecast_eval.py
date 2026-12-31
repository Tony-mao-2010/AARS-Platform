"""Collect live actual observations vs model/market forecasts for system diagnosis and optimization.

Read-only on upstream outputs; never fabricates missing settlement labels or overrides safety gates.
"""
from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_PLATFORM_ROOT = Path("/home/antigravity/bujjikojinki-Tony/AARS-Platform")
DEFAULT_OMB_RECEIPT = Path(
    "/home/antigravity/Tony-mao-2010/AARS-Platform/omb/.devdata/weather-ops/last_sync_summary.json"
)


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_atomic(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
    return path


def _age_seconds(ts: str | None, now: datetime) -> int | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return max(0, int((now - dt).total_seconds()))
    except ValueError:
        return None


def detect_anomalies(
    *,
    market_cases: list[dict[str, Any]],
    label_coverage: dict[str, Any],
    model_validation: dict[str, Any],
    source_policy: dict[str, Any],
    schema_report: dict[str, Any],
) -> list[dict[str, Any]]:
    """Run deterministic diagnostic checks against collected actual vs forecast records."""
    findings: list[dict[str, Any]] = []

    for case in market_cases:
        mid = case.get("market_id")
        family = case.get("market_family")
        prob = case.get("market_probability")
        m_band = case.get("market_band")
        question = str(case.get("market_question") or "").lower()

        if family == "unknown" and m_band in {"26_or_below", "27", "28", "29_plus"}:
            findings.append(
                {
                    "id": f"FIND-BAND-UNKNOWN-{mid}",
                    "severity": "high",
                    "category": "market_band_mapping",
                    "market_id": mid,
                    "message": f"Unknown-family market {mid} was assigned temperature band '{m_band}'.",
                }
            )
        if (
            family == "global_temperature_index"
            and "hottest year" in question
            and "second" not in question
            and isinstance(prob, (int, float))
            and prob >= 0.8
            and m_band not in (None, "top_1")
        ):
            findings.append(
                {
                    "id": f"FIND-BAND-ORDINAL-{mid}",
                    "severity": "high",
                    "category": "market_band_mapping",
                    "market_id": mid,
                    "message": (
                        f"Market {mid} ('hottest year') has YES prob={prob} "
                        f"but market_band='{m_band}' instead of 'top_1'."
                    ),
                }
            )
        if family == "station_temperature" and prob is None:
            findings.append(
                {
                    "id": f"FIND-UNPRICED-STATION-{mid}",
                    "severity": "medium",
                    "category": "market_selection",
                    "market_id": mid,
                    "message": f"Station temperature snapshot selected unpriced market {mid} (prob=None).",
                }
            )

    labeled = label_coverage.get("labeled_rows")
    min_labeled = label_coverage.get("minimum_labeled_rows", 25)
    ratio = label_coverage.get("labeled_ratio")
    min_ratio = label_coverage.get("minimum_labeled_ratio", 0.2)
    if isinstance(labeled, int) and labeled < min_labeled:
        findings.append(
            {
                "id": "FIND-LABEL-COVERAGE-LOW",
                "severity": "high",
                "category": "label_coverage",
                "message": (
                    f"Only {labeled}/{label_coverage.get('tracked_rows')} rows labeled "
                    f"(ratio={ratio}, min_rows={min_labeled}, min_ratio={min_ratio})."
                ),
            }
        )

    metrics = model_validation.get("validation_metrics") or {}
    ece = metrics.get("calibration_error")
    cal_shadow = model_validation.get("calibrated_shadow_evaluation") or {}
    cal_metrics = cal_shadow.get("calibrated_metrics") or {}
    cal_ece = cal_metrics.get("calibration_error")
    cal_resolved = (
        cal_shadow.get("status") == "evaluated"
        and cal_shadow.get("leakage_free") is True
        and isinstance(cal_shadow.get("out_of_fold_sample_count"), int)
        and cal_shadow["out_of_fold_sample_count"] >= 10
        and isinstance(cal_ece, (int, float))
        and cal_ece <= 0.15
    )
    if isinstance(ece, (int, float)) and ece > 0.15 and not cal_resolved:
        findings.append(
            {
                "id": "FIND-CALIBRATION-ERROR-HIGH",
                "severity": "high",
                "category": "calibration",
                "message": f"Calibration error (ECE) is {ece:.4f} (> 0.15); status={model_validation.get('calibration_status')}.",
            }
        )

    if source_policy.get("overall_status") not in (None, "healthy"):
        findings.append(
            {
                "id": "FIND-SOURCE-POLICY-DEGRADED",
                "severity": "medium",
                "category": "data_freshness",
                "message": f"Source policy overall_status={source_policy.get('overall_status')}, problems={source_policy.get('problem_sources')}.",
            }
        )

    schema_gen = schema_report.get("generated_at")
    if schema_gen and str(schema_gen).startswith("2026-04-"):
        findings.append(
            {
                "id": "FIND-STALE-SCHEMA-REPORT",
                "severity": "low",
                "category": "ops_hygiene",
                "message": f"schema_validation_report.json is stale (generated_at={schema_gen}).",
            }
        )

    return findings


def collect_evaluation(
    platform_root: Path,
    omb_receipt_path: Path | None = None,
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Collect real actual observations, model/market forecasts, validation metrics, and diagnostics."""
    now_utc = now or datetime.now(timezone.utc)
    rules_dir = platform_root / "weather-rules-research" / "data" / "outputs"
    comp_dir = platform_root / "weather-comparison-engine" / "data" / "outputs"
    ingest_dir = platform_root / "polymarket-weather-ingest" / "data" / "outputs"

    giss = _read_json(rules_dir / "global_temperature_index_snapshot.json") or {}
    sea_ice = _read_json(rules_dir / "sea_ice_extent_snapshot.json") or {}
    zspd_taf_bias = _read_json(rules_dir / "zspd_taf_bias_snapshot.json") or {}
    forecast_rt = _read_json(rules_dir / "forecast_realtime_snapshot.json") or {}
    official_summary = _read_json(rules_dir / "official_label_summary.json") or {}
    station_records = _read_json(rules_dir / "station_settlement_records.json") or []

    model_val = _read_json(comp_dir / "model_validation_report.json") or {}
    label_cov = _read_json(comp_dir / "label_coverage_report.json") or {}
    backtest = _read_json(comp_dir / "backtest_report.json") or {}
    source_policy = _read_json(comp_dir / "source_policy_status.json") or {}
    monitoring = _read_json(comp_dir / "monitoring_status.json") or {}
    gate_stack = _read_json(comp_dir / "gate_stack_api.json") or {}
    schema_report = _read_json(comp_dir / "schema_validation_report.json") or {}
    comp_history = _read_json(comp_dir / "comparison_history.json") or []
    latest_rows = _read_json(comp_dir / "latest_dashboard_rows.json") or []
    omb_receipt = _read_json(omb_receipt_path) if omb_receipt_path else None

    # Latest comparison per market_id
    latest_comp_by_market: dict[str, dict[str, Any]] = {}
    if isinstance(comp_history, list):
        for row in comp_history:
            if isinstance(row, dict) and row.get("market_id"):
                latest_comp_by_market[str(row["market_id"])] = row

    # Collect per-family real-time ingest snapshots
    market_cases: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    if ingest_dir.exists():
        for f in sorted(ingest_dir.glob("market_realtime_simple*.json")):
            d = _read_json(f)
            if not isinstance(d, dict) or not d.get("market_id"):
                continue
            mid = str(d["market_id"])
            if mid in seen_ids:
                continue
            seen_ids.add(mid)
            comp = latest_comp_by_market.get(mid, {})
            market_cases.append(
                {
                    "source_file": f.name,
                    "market_id": mid,
                    "market_family": d.get("market_family"),
                    "market_question": d.get("market_question"),
                    "updated_at": d.get("updated_at"),
                    "age_seconds": _age_seconds(d.get("updated_at"), now_utc),
                    "market_probability": d.get("market_probability"),
                    "yes_price": d.get("yes_price"),
                    "no_price": d.get("no_price"),
                    "market_band": d.get("market_band"),
                    "model_band": comp.get("model_band"),
                    "model_value": comp.get("model_value"),
                    "confidence_adjusted_gap": comp.get("confidence_adjusted_gap"),
                    "comparison_status": comp.get("comparison_status"),
                    "settlement_status": "pending_settlement",
                }
            )

    actual_observations = {
        "nasa_giss": {
            "source_file": "global_temperature_index_snapshot.json",
            "data_as_of": giss.get("data_as_of") or giss.get("as_of"),
            "updated_at": giss.get("updated_at") or giss.get("timestamp"),
            "value": giss.get("ytd_anomaly_c") or giss.get("value"),
            "rank": giss.get("rank") or giss.get("ordinal_rank"),
            "resolved_band": giss.get("band") or giss.get("model_band"),
        },
        "nsidc_sea_ice": {
            "source_file": "sea_ice_extent_snapshot.json",
            "data_as_of": sea_ice.get("data_as_of") or sea_ice.get("as_of"),
            "updated_at": sea_ice.get("updated_at") or sea_ice.get("timestamp"),
            "min_extent": sea_ice.get("min_extent") or sea_ice.get("minimum_extent"),
            "latest_extent": sea_ice.get("latest_extent") or sea_ice.get("value"),
        },
        "zspd_taf_bias": {
            "source_file": "zspd_taf_bias_snapshot.json",
            "updated_at": zspd_taf_bias.get("updated_at"),
            "rolling_7d_bias": {
                k: (zspd_taf_bias.get("rolling_7d_bias") or {}).get(k)
                for k in ("days_evaluated", "mean_bias_c", "mae_c", "exact_hit_rate", "within_1c_hit_rate")
            },
            "source_divergence_detected": zspd_taf_bias.get("source_divergence_detected"),
            "advisory_note": zspd_taf_bias.get("advisory_note"),
            "forward_outlook": zspd_taf_bias.get("forward_outlook") or [],
        },
        "official_label_summary": official_summary,
        "station_settlement_record_count": len(station_records) if isinstance(station_records, list) else 0,
    }

    findings = detect_anomalies(
        market_cases=market_cases,
        label_coverage=label_cov,
        model_validation=model_val,
        source_policy=source_policy,
        schema_report=schema_report,
    )

    return {
        "schema_version": "actual_vs_forecast_eval.v1",
        "generated_at": now_utc.isoformat(),
        "platform_root": str(platform_root),
        "actual_observations": actual_observations,
        "realtime_forecast_snapshot": {
            "timestamp": forecast_rt.get("timestamp"),
            "market_id": forecast_rt.get("market_id"),
            "variable_name": forecast_rt.get("variable_name"),
            "value": forecast_rt.get("value"),
            "model_band": forecast_rt.get("model_band"),
            "confidence_score": forecast_rt.get("confidence_score"),
            "source_mode": forecast_rt.get("source_mode"),
        },
        "market_cases": market_cases,
        "latest_dashboard_row_count": len(latest_rows) if isinstance(latest_rows, list) else 0,
        "comparison_history_count": len(comp_history) if isinstance(comp_history, list) else 0,
        "model_validation": {
            "generated_at": model_val.get("generated_at"),
            "model_id": model_val.get("model_id"),
            "deployment_mode": model_val.get("deployment_mode"),
            "approved_for_live": model_val.get("approved_for_live"),
            "calibration_status": model_val.get("calibration_status"),
            "sample_count": model_val.get("sample_count"),
            "labeled_sample_count": model_val.get("labeled_sample_count"),
            "validation_metrics": model_val.get("validation_metrics"),
            "calibrated_shadow_evaluation": model_val.get("calibrated_shadow_evaluation"),
        },
        "label_coverage": {
            "status": label_cov.get("status"),
            "tracked_rows": label_cov.get("tracked_rows"),
            "labeled_rows": label_cov.get("labeled_rows"),
            "labeled_ratio": label_cov.get("labeled_ratio"),
            "minimum_labeled_rows": label_cov.get("minimum_labeled_rows"),
            "minimum_labeled_ratio": label_cov.get("minimum_labeled_ratio"),
            "market_family_coverage": label_cov.get("market_family_coverage"),
            "blockers": label_cov.get("blockers"),
        },
        "backtest_summary": {
            "sample_count": backtest.get("sample_count"),
            "trade_count": backtest.get("trade_count"),
            "roi": backtest.get("roi"),
            "hit_rate": backtest.get("hit_rate"),
            "max_drawdown": backtest.get("max_drawdown"),
        },
        "runtime_health": {
            "source_policy_status": source_policy.get("overall_status"),
            "source_policy_counts": source_policy.get("counts"),
            "monitoring_status": monitoring.get("overall_status"),
            "monitoring_counts": monitoring.get("counts"),
            "gate_stack_can_execute": gate_stack.get("can_execute"),
            "gate_stack_primary_block": gate_stack.get("primary_block_reason"),
            "gate_stack_block_reasons": gate_stack.get("block_reasons"),
            "omb_bridge": {
                "synced_at": omb_receipt.get("synced_at") if isinstance(omb_receipt, dict) else None,
                "total_omb_tasks": omb_receipt.get("total_omb_tasks") if isinstance(omb_receipt, dict) else None,
                "execution_authorized": omb_receipt.get("execution_authorized") if isinstance(omb_receipt, dict) else None,
            },
        },
        "findings": findings,
        "finding_counts": {
            "high": sum(1 for f in findings if f["severity"] == "high"),
            "medium": sum(1 for f in findings if f["severity"] == "medium"),
            "low": sum(1 for f in findings if f["severity"] == "low"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect real actual observations vs model/market forecasts into a structured evaluation report."
    )
    parser.add_argument("--platform-root", type=Path, default=DEFAULT_PLATFORM_ROOT)
    parser.add_argument("--omb-receipt", type=Path, default=DEFAULT_OMB_RECEIPT)
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_PLATFORM_ROOT / "weather-comparison-engine/data/outputs/actual_vs_forecast_eval.json",
    )
    args = parser.parse_args()

    report = collect_evaluation(args.platform_root, args.omb_receipt)
    out_path = _write_json_atomic(args.output, report)
    print(
        f"[eval] written={out_path} cases={len(report['market_cases'])} "
        f"findings={report['finding_counts']} "
        f"can_execute={report['runtime_health']['gate_stack_can_execute']}"
    )


if __name__ == "__main__":
    main()
