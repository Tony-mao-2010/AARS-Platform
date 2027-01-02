from __future__ import annotations

import importlib.util
import json
import math
from datetime import datetime, timezone
from pathlib import Path

from weather_comparison_engine.probability.step2_shadow_nowcaster import (
    apply_residual_upper_tail_floor,
    evaluate_step2_shadow_candidate,
    load_step2_gate_manifest,
)
from weather_comparison_engine.validation.calibration_graduation_gate import (
    evaluate_family_graduation_and_breaker,
)

JOINER_PATH = Path(__file__).resolve().parents[1] / "scripts" / "join_forward_eval_samples.py"
P1_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_p1_pipeline_cycle.py"


def _load_joiner():
    spec = importlib.util.spec_from_file_location("join_forward_eval_samples", JOINER_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_p1_script():
    spec = importlib.util.spec_from_file_location("run_p1_pipeline_cycle", P1_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _sample_b1_buckets() -> list[dict]:
    return [
        {"label": "29C", "lower_c": 28.5, "upper_c": 29.5, "probability": 0.0},
        {"label": "30C", "lower_c": 29.5, "upper_c": 30.5, "probability": 0.40},
        {"label": "31C", "lower_c": 30.5, "upper_c": 31.5, "probability": 0.45},
        {"label": "32C", "lower_c": 31.5, "upper_c": 32.5, "probability": 0.15},
    ]


def test_step2_manifest_gates_wsss_12h_saez_09h_and_unbacktested_stations() -> None:
    manifest = load_step2_gate_manifest()
    b1 = _sample_b1_buckets()

    # WSSS 12:00 failed OOS gate -> MUST fall back to Baseline-1
    wsss_12 = evaluate_step2_shadow_candidate(
        station_code="WSSS",
        local_hour=12,
        baseline_1_buckets=b1,
        unit="celsius",
        locked_min_settled_value=30,
        nwp_daily_max_c=31.2,
        model_spread_c=0.4,
        manifest=manifest,
    )
    assert wsss_12["step2_gate_applied"] is False
    assert "oos_gate_failed" in str(wsss_12["step2_fallback_reason"])
    assert wsss_12["candidate_2_shadow_probs"] == b1

    # WSSS 15:00 passed OOS gate -> Shadow Candidate active
    wsss_15 = evaluate_step2_shadow_candidate(
        station_code="WSSS",
        local_hour=15,
        baseline_1_buckets=b1,
        unit="celsius",
        locked_min_settled_value=31,
        nwp_daily_max_c=31.2,
        model_spread_c=0.4,
        manifest=manifest,
    )
    assert wsss_15["step2_gate_applied"] is True
    assert wsss_15["step2_fallback_reason"] is None
    assert abs(sum(x["probability"] for x in wsss_15["candidate_2_shadow_probs"]) - 1.0) < 1e-4

    # SAEZ 09:00 failed OOS gate -> fallback
    saez_09 = evaluate_step2_shadow_candidate(
        station_code="SAEZ",
        local_hour=9,
        baseline_1_buckets=b1,
        unit="celsius",
        locked_min_settled_value=30,
        nwp_daily_max_c=31.2,
        model_spread_c=0.4,
        manifest=manifest,
    )
    assert saez_09["step2_gate_applied"] is False

    # Non-METAR excluded station HKO 15:00 -> deterministic fallback to Baseline-1
    hko_15 = evaluate_step2_shadow_candidate(
        station_code="HKO",
        local_hour=15,
        baseline_1_buckets=b1,
        unit="celsius",
        locked_min_settled_value=20,
        nwp_daily_max_c=21.0,
        model_spread_c=0.4,
        manifest=manifest,
    )
    assert hko_15["step2_gate_applied"] is False
    assert hko_15["step2_fallback_reason"] == "station_not_in_oos_manifest"

    # LFPB (Paris): 15:00 failed OOS gate -> fallback; 18:00 passed (-91.7%) -> active
    lfpb_15 = evaluate_step2_shadow_candidate(
        station_code="LFPB",
        local_hour=15,
        baseline_1_buckets=b1,
        unit="celsius",
        locked_min_settled_value=30,
        nwp_daily_max_c=31.2,
        model_spread_c=0.4,
        manifest=manifest,
    )
    assert lfpb_15["step2_gate_applied"] is False
    lfpb_18 = evaluate_step2_shadow_candidate(
        station_code="LFPB",
        local_hour=18,
        baseline_1_buckets=b1,
        unit="celsius",
        locked_min_settled_value=30,
        nwp_daily_max_c=31.2,
        model_spread_c=0.4,
        manifest=manifest,
    )
    assert lfpb_18["step2_gate_applied"] is True


def test_residual_upper_tail_floor_prevents_p1_collapse_before_23h() -> None:
    collapsed = [
        {"label": "44-45F", "lower_f": 43.5, "upper_f": 45.5, "probability": 0.0},
        {"label": "46-47F", "lower_f": 45.5, "upper_f": 47.5, "probability": 1.0},
        {"label": "48-49F", "lower_f": 47.5, "upper_f": 49.5, "probability": 0.0},
    ]
    res_18 = apply_residual_upper_tail_floor(collapsed, local_hour=18, epsilon_upper=0.002)
    assert res_18["upper_tail_floor_applied"] is True
    upper_p = res_18["buckets"][2]["probability"]
    assert upper_p >= 0.002
    assert abs(sum(b["probability"] for b in res_18["buckets"]) - 1.0) < 1e-6
    assert -math.log(upper_p) < 6.25  # bounded LogLoss on surprise Chinook warming

    # After 23:00 cutoff -> no floor applied
    res_23 = apply_residual_upper_tail_floor(collapsed, local_hour=23, epsilon_upper=0.002)
    assert res_23["upper_tail_floor_applied"] is False


def test_calendar_day_span_lock_blocks_20stations_x_6days_spatial_correlation() -> None:
    # 20 stations x 6 calendar days = 120 independent events, but ONLY 6 unique calendar days (< 14)
    events = []
    for day_idx in range(6):
        for stn_idx in range(20):
            i = day_idx * 20 + stn_idx
            is_high = i % 2 == 0
            group_idx = (i // 2) % 10
            p_model = 0.90 if is_high else 0.10
            p_market = 0.60 if is_high else 0.40
            outcome = ("YES" if group_idx < 9 else "NO") if is_high else ("YES" if group_idx == 0 else "NO")
            events.append(
                {
                    "market_family": "station_temperature",
                    "event_id": f"ev_{stn_idx}_{day_idx}",
                    "station_code": f"STN{stn_idx:02d}",
                    "target_date": f"2027-01-{day_idx + 1:02d}",
                    "timestamp": f"2027-01-{day_idx + 1:02d}T12:00:00Z",
                    "hours_to_expiry": 12.0,
                    "model_probability": p_model,
                    "market_probability": p_market,
                    "outcome": outcome,
                    "multiclass_brier_model": 0.12,
                    "multiclass_brier_market": 0.25,
                    "multiclass_log_loss_model": 0.35,
                    "multiclass_log_loss_market": 0.55,
                }
            )
    res = evaluate_family_graduation_and_breaker(events, market_family="station_temperature")
    assert res["independent_event_count"] == 120
    assert res["calendar_days_count"] == 6
    assert res["graduated"] is False
    assert res["deployment_mode"] == "SHADOW_ONLY"
    assert any("calendar_days_below_min:6<14" in b for b in res["graduation_blockers"])


def test_multiclass_primary_gate_blocks_graduation_when_multiclass_degrades() -> None:
    # 120 events across 20 calendar days, strong binary BSS, but multiclass LogLoss worse than market
    events = []
    for i in range(120):
        is_high = i % 2 == 0
        group_idx = (i // 2) % 10
        p_model = 0.90 if is_high else 0.10
        p_market = 0.60 if is_high else 0.40
        outcome = ("YES" if group_idx < 9 else "NO") if is_high else ("YES" if group_idx == 0 else "NO")
        events.append(
            {
                "market_family": "station_temperature",
                "event_id": f"ev_{i}",
                "station_code": f"STN{i % 6:02d}",
                "target_date": f"2027-01-{(i // 6) + 1:02d}",
                "timestamp": f"2027-01-{(i // 6) + 1:02d}T12:00:00Z",
                "hours_to_expiry": 12.0,
                "model_probability": p_model,
                "market_probability": p_market,
                "outcome": outcome,
                "multiclass_brier_model": 0.24,
                "multiclass_brier_market": 0.25,
                "multiclass_log_loss_model": 0.72,
                "multiclass_log_loss_market": 0.55,
            }
        )
    res = evaluate_family_graduation_and_breaker(events, market_family="station_temperature")
    assert res["calendar_days_count"] == 20
    assert res["graduated"] is False
    assert any("multiclass_logloss_worse_than_market" in b for b in res["graduation_blockers"])


def test_dual_timepoint_slices_and_oracle_audit_pending_exclusion(tmp_path: Path) -> None:
    comp_dir = tmp_path / "weather-comparison-engine" / "data" / "outputs"
    rules_dir = tmp_path / "weather-rules-research" / "data" / "outputs"
    comp_dir.mkdir(parents=True, exist_ok=True)
    rules_dir.mkdir(parents=True, exist_ok=True)

    # ZSPD has BOTH 12:00 CST (04:00 UTC) and 15:00 CST (07:00 UTC) snapshots; KATL is ORACLE_AUDIT_PENDING
    ledger_rows = [
        {
            "captured_at_utc": "2026-12-30T04:00:00+00:00",
            "station_code": "ZSPD",
            "target_date": "2026-12-30",
            "tz_name": "Asia/Shanghai",
            "bucket_unit": "celsius",
            "buckets": [{"label": "11C", "lower_c": 10.5, "upper_c": 11.5, "probability": 0.70}],
            "candidate_2_shadow_probs": [{"label": "11C", "lower_c": 10.5, "upper_c": 11.5, "probability": 0.74}],
            "step2_gate_applied": True,
            "market_prices": {"11°C": 0.60, "12°C": 0.40},
        },
        {
            "captured_at_utc": "2026-12-30T07:00:00+00:00",
            "station_code": "ZSPD",
            "target_date": "2026-12-30",
            "tz_name": "Asia/Shanghai",
            "bucket_unit": "celsius",
            "buckets": [{"label": "11C", "lower_c": 10.5, "upper_c": 11.5, "probability": 0.80}],
            "candidate_2_shadow_probs": [{"label": "11C", "lower_c": 10.5, "upper_c": 11.5, "probability": 0.92}],
            "step2_gate_applied": True,
            "market_prices": {"11°C": 0.85, "12°C": 0.15},
        },
        {
            "captured_at_utc": "2026-12-30T17:00:00+00:00",
            "station_code": "KATL",
            "target_date": "2026-12-30",
            "tz_name": "America/New_York",
            "bucket_unit": "fahrenheit",
            "buckets": [{"label": "50-51F", "lower_f": 49.5, "upper_f": 51.5, "probability": 0.70}],
            "market_prices": {"50°F to 51°F": 0.65},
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
                    "KATL": {
                        "unit": "fahrenheit",
                        "tz_name": "America/New_York",
                        "reconciled_days": [
                            {
                                "local_date": "2026-12-30",
                                "event_id": "1629740",
                                "gamma_winning_label": "50°F to 51°F",
                                "label_status": "VERIFIED_LABEL",
                                "eligible_for_training": True,
                            }
                        ],
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    spec_file = tmp_path / "station_oracle_spec.yaml"
    spec_file.write_text(
        "stations:\n"
        "  ZSPD:\n"
        "    tz_name: Asia/Shanghai\n"
        "    unit: celsius\n"
        "    oracle_audit_status: AUDIT_PASSED_100PCT\n"
        "  KATL:\n"
        "    tz_name: America/New_York\n"
        "    unit: fahrenheit\n"
        "    oracle_audit_status: ORACLE_AUDIT_PENDING\n",
        encoding="utf-8",
    )

    mod = _load_joiner()
    res = mod.join_forward_eval_samples(tmp_path, oracle_spec_path=spec_file)
    assert res["skipped_oracle_audit_pending"] == 1
    assert res["joined_new"] == 1
    assert res["total_independent_events"] == 1  # dual slices MUST NOT double-count N_event

    row = json.loads((comp_dir / "training_samples.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert row["dual_timepoint_slices"]["slice_12h"] is not None
    assert row["dual_timepoint_slices"]["slice_15h"] is not None
    assert row["dual_timepoint_slices"]["slice_15h"]["candidate_2_shadow"]["multiclass_brier_model"] < row["dual_timepoint_slices"]["slice_15h"]["baseline_1"]["multiclass_brier_model"]

    # Durable forward_eval_samples.jsonl survives training_samples.jsonl overwrite (e.g. build-feature-store)
    assert (comp_dir / "forward_eval_samples.jsonl").exists()
    (comp_dir / "training_samples.jsonl").write_text("", encoding="utf-8")
    res2 = mod.join_forward_eval_samples(tmp_path, oracle_spec_path=spec_file)
    assert res2["already_joined"] == 1
    assert res2["joined_new"] == 0
    assert res2["total_independent_events"] == 1


def test_ledger_o1_index_and_total_sigma_extraction(tmp_path: Path) -> None:
    p1 = _load_p1_script()
    ledger_path = tmp_path / "forward_forecast_ledger.jsonl"
    now = datetime(2027, 1, 2, 14, 15, tzinfo=timezone.utc)
    evals = [
        {
            "station_code": "ZSPD",
            "target_date": "2027-01-02",
            "bucket_unit": "celsius",
            "bucket_mapping": "half_int_round",
            "corrected_mean_c": 5.95,
            "sigma_components": {"sigma_total_c": 1.3549},
            "regime_flag": "ALIGNED",
            "buckets": [{"label": "6C", "lower_c": 5.5, "upper_c": 6.5, "probability": 1.0}],
        }
    ]
    specs = {"ZSPD": {"tz_name": "Asia/Shanghai", "city_slug": "shanghai"}}
    n1 = p1._append_forward_forecast_ledger(ledger_path, evals, specs, {}, now_utc=now)
    assert n1 == 1
    rec = json.loads(ledger_path.read_text(encoding="utf-8").splitlines()[0])
    assert rec["total_sigma_c"] == 1.3549
    idx_path = tmp_path / "forward_forecast_ledger_index.json"
    assert idx_path.exists()
    # Second call in same hour hits O(1) index and appends 0
    n2 = p1._append_forward_forecast_ledger(ledger_path, evals, specs, {}, now_utc=now)
    assert n2 == 0


def test_candidate3_mos_taf_shadow_gating_and_fusion() -> None:
    from weather_comparison_engine.probability.mos_taf_shadow_calibrator import (
        evaluate_mos_taf_shadow_candidate,
        load_station_mos_priors,
    )

    priors = load_station_mos_priors()
    assert priors["summary"]["enabled_stations"] == 16
    assert priors["stations"]["ZSPD"]["enabled"] is True
    assert priors["stations"]["RKSI"]["enabled"] is False
    assert priors["stations"]["HKO"]["enabled"] is False

    b1 = [
        {"label": "<=6C", "lower_c": None, "upper_c": 6.5, "probability": 0.20},
        {"label": "7C", "lower_c": 6.5, "upper_c": 7.5, "probability": 0.20},
        {"label": "8C", "lower_c": 7.5, "upper_c": 8.5, "probability": 0.25},
        {"label": "9C", "lower_c": 8.5, "upper_c": 9.5, "probability": 0.20},
        {"label": ">=10C", "lower_c": 9.5, "upper_c": None, "probability": 0.15},
    ]
    # ZSPD (enabled) + TAF=9.0 should shift mean upward from ~7.95 toward ~9.0
    res_zspd = evaluate_mos_taf_shadow_candidate(
        station_code="ZSPD",
        baseline_1_buckets=b1,
        unit="celsius",
        bucket_mapping="half_int_round",
        ecmwf_max_c=8.1,
        gfs_max_c=7.8,
        taf_max_c=9.0,
        manifest=priors,
    )
    assert res_zspd["mos_prior_applied"] is True
    assert res_zspd["taf_mean_fusion_applied"] is True
    assert res_zspd["mos_taf_corrected_mean_c"] > 8.5
    assert abs(sum(b["probability"] for b in res_zspd["candidate_3_mos_taf_shadow_probs"]) - 1.0) < 1e-4

    # RKSI (OOS-gate disabled) without TAF must fall back cleanly to Baseline-1
    res_rksi = evaluate_mos_taf_shadow_candidate(
        station_code="RKSI",
        baseline_1_buckets=b1,
        unit="celsius",
        bucket_mapping="half_int_round",
        ecmwf_max_c=8.1,
        gfs_max_c=7.8,
        taf_max_c=None,
        manifest=priors,
    )
    assert res_rksi["mos_prior_applied"] is False
    assert res_rksi["taf_mean_fusion_applied"] is False
    assert res_rksi["mos_fallback_reason"] == "mos_station_oos_gate_disabled"
    assert res_rksi["candidate_3_mos_taf_shadow_probs"] == b1


def test_joiner_p2_excludes_near_close_locked_fallback_snapshots() -> None:
    mod = _load_joiner()
    # Snapshot at 23:02 local (0.97h before midnight) with no 12:00/15:00 slices -> skipped as near-close locked
    cands = [
        {
            "captured_at_utc": "2026-12-31T15:02:00+00:00",  # 23:02 Asia/Shanghai
            "station_code": "ZSPD",
            "target_date": "2026-12-31",
            "buckets": [{"label": "10C", "lower_c": 9.5, "upper_c": 10.5, "probability": 1.0}],
            "market_prices": {"10°C": 0.9995},
        }
    ]
    snap, _, blocked, near_close = mod._select_best_pre_settlement_snapshot(
        cands,
        target_date="2026-12-31",
        tz_name="Asia/Shanghai",
    )
    assert snap is None
    assert blocked == 0
    assert near_close == 1


