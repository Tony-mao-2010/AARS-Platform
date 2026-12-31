from __future__ import annotations

import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

from weather_comparison_engine.probability.station_bucket_engine import (
    apply_observed_lower_bound_truncation,
    build_klga_2f_buckets,
    fahrenheit_to_celsius,
    integrate_discrete_buckets,
    parse_polymarket_bucket_spec,
)

SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_p1_pipeline_cycle.py"


def _load_pipeline_module():
    spec = importlib.util.spec_from_file_location("run_p1_pipeline_cycle", SCRIPT_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_zspd_2026_12_30_1500_replay_truncates_le_10c_and_renormalizes(tmp_path: Path) -> None:
    """Offline replay of 2026-12-30 15:00 UTC+8 ZSPD (10 consecutive 11°C METARs)."""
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
                        "gfs_seamless_max_c": 12.7,
                        "taf_max_c": 13.0,
                        "wind_direction_deg": 130.0,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    mod = _load_pipeline_module()
    now_utc = datetime(2026, 12, 30, 7, 0, 0, tzinfo=timezone.utc)  # 15:00 UTC+8

    prior_res = mod.run_p1_pipeline_cycle(tmp_path, now_utc=now_utc)
    trunc_res = mod.run_p1_pipeline_cycle(
        tmp_path,
        now_utc=now_utc,
        intraday_obs_by_station={
            "ZSPD": {
                "truncation_status": "OBSERVED_FLOOR_READY",
                "locked_min_settled_value": 11,
            }
        },
    )

    prior_ev = prior_res["station_evaluations"][0]
    trunc_ev = trunc_res["station_evaluations"][0]

    assert trunc_ev["truncation_applied"] is True
    assert trunc_ev["observed_max_so_far"] == 11
    assert trunc_ev["truncated_mass"] > 0.05

    prior_map = {b["label"]: b["probability"] for b in prior_ev["buckets"]}
    trunc_map = {b["label"]: b["probability"] for b in trunc_ev["buckets"]}

    assert trunc_map["<=9C"] == 0.0
    assert trunc_map["10C"] == 0.0
    assert abs(sum(trunc_map.values()) - 1.0) < 1e-6
    for lbl in ("11C", "12C", "13C", "14C", ">=15C"):
        assert trunc_map[lbl] > prior_map[lbl]


def test_klga_2f_buckets_truncate_below_40f_to_zero() -> None:
    buckets = build_klga_2f_buckets(41)
    prior = integrate_discrete_buckets(
        mean_c=fahrenheit_to_celsius(40.91),
        sigma_c=1.2,
        buckets=buckets,
    )
    res = apply_observed_lower_bound_truncation(
        prior,
        locked_min_settled_value=40,
        unit="fahrenheit",
    )
    assert res["truncation_applied"] is True
    assert res["tail_breach"] is False
    pmap = {b["label"]: b["probability"] for b in res["buckets"]}
    assert pmap["<=35°F"] == 0.0
    assert pmap["36°F to 37°F"] == 0.0
    assert pmap["38°F to 39°F"] == 0.0
    assert pmap["40°F to 41°F"] > 0.0
    assert abs(sum(pmap.values()) - 1.0) < 1e-6


def test_observed_tail_breach_guard_avoids_zero_division_and_sets_regime() -> None:
    # Degenerate prior with zero mass at/above 20C
    buckets = [
        {"label": "<=10C", "lower_c": None, "upper_c": 10.5, "probability": 0.9999999999},
        {"label": "11C", "lower_c": 10.5, "upper_c": 11.5, "probability": 0.0},
        {"label": ">=12C", "lower_c": 11.5, "upper_c": None, "probability": 0.0},
    ]
    res = apply_observed_lower_bound_truncation(
        buckets,
        locked_min_settled_value=11,
        unit="celsius",
    )
    assert res["truncation_applied"] is True
    assert res["tail_breach"] is True
    assert res["truncation_status"] == "OBSERVED_TAIL_BREACH"
    assert res["override_regime_flag"] == "OBSERVED_TAIL_BREACH"
    assert res["override_position_scale"] == 0.0
    probs = [b["probability"] for b in res["buckets"]]
    assert probs[0] == 0.0
    assert probs[1] > probs[2] > 0.0
    assert abs(sum(probs) - 1.0) < 1e-6


def test_hko_floor_0_1c_bucket_integration_boundaries() -> None:
    b_le = parse_polymarket_bucket_spec("<=12°C", bucket_mapping="floor_0.1c_bucket")
    b_15 = parse_polymarket_bucket_spec("15°C", bucket_mapping="floor_0.1c_bucket")
    b_ge = parse_polymarket_bucket_spec(">=22°C", bucket_mapping="floor_0.1c_bucket")
    assert b_le["lower_c"] is None and b_le["upper_c"] == 13.0
    assert b_15["lower_c"] == 15.0 and b_15["upper_c"] == 16.0
    assert b_ge["lower_c"] == 22.0 and b_ge["upper_c"] is None

    grid = [
        parse_polymarket_bucket_spec("<=14°C", bucket_mapping="floor_0.1c_bucket"),
        parse_polymarket_bucket_spec("15°C", bucket_mapping="floor_0.1c_bucket"),
        parse_polymarket_bucket_spec("16°C", bucket_mapping="floor_0.1c_bucket"),
        parse_polymarket_bucket_spec(">=17°C", bucket_mapping="floor_0.1c_bucket"),
    ]
    probs = integrate_discrete_buckets(mean_c=15.5, sigma_c=1.0, buckets=grid)
    assert abs(sum(b["probability"] for b in probs) - 1.0) < 1e-6
    assert max(probs, key=lambda b: b["probability"])["label"] == "15°C"
