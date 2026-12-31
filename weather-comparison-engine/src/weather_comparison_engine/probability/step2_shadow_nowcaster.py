"""Step-2 Climate-Gated Shadow Candidate Nowcaster (Homleid + Conditional EMOS + Upper-Tail Floor).

Strictly SHADOW_ONLY (TASK-20270101-001 §2.3):
- Driven 100% by `config/step2_gate_manifest.yaml` (zero hardcoded station names).
- Unbacktested stations and disabled (station, local_hour_bucket) cells deterministically
  fall back to Baseline-1.
- Enforces residual upper-tail probability floor (`epsilon_upper >= 0.002` before local 23:00)
  to prevent `p = 1.0` collapse and unbounded LogLoss on sudden nocturnal warming events
  (e.g., Denver Chinook foehn winds).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

from weather_comparison_engine.probability.station_bucket_engine import (
    QUANTIZATION_VARIANCE_WHOLE_C,
    apply_observed_lower_bound_truncation,
    fahrenheit_to_celsius,
    integrate_discrete_buckets,
)

DEFAULT_STEP2_MANIFEST_PATH = Path(__file__).resolve().parents[3] / "config" / "step2_gate_manifest.yaml"
DEFAULT_EPSILON_UPPER = 0.002
DEFAULT_CUTOFF_LOCAL_HOUR = 23


def load_step2_gate_manifest(manifest_path: Path = DEFAULT_STEP2_MANIFEST_PATH) -> dict[str, Any]:
    if not manifest_path.exists():
        return {"stations": {}, "hour_buckets": {}, "tail_guard": {}}
    return yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}


def map_local_hour_to_bucket(
    local_hour: int,
    hour_buckets: dict[str, list[int]] | None = None,
) -> str | None:
    buckets = hour_buckets or {
        "09:00": [8, 10],
        "12:00": [11, 13],
        "15:00": [14, 16],
        "18:00": [17, 22],
    }
    for label, bounds in buckets.items():
        if isinstance(bounds, (list, tuple)) and len(bounds) == 2:
            if int(bounds[0]) <= local_hour <= int(bounds[1]):
                return str(label)
    return None


def apply_residual_upper_tail_floor(
    buckets: list[dict[str, Any]],
    *,
    local_hour: int,
    epsilon_upper: float = DEFAULT_EPSILON_UPPER,
    cutoff_hour: int = DEFAULT_CUTOFF_LOCAL_HOUR,
) -> dict[str, Any]:
    """Ensure the adjacent upper feasible bucket retains >= epsilon_upper before local 23:00.

    Prevents p = 1.0 collapse (LogLoss -> inf on surprise nocturnal warming events).
    """
    out = [dict(b) for b in buckets]
    if not out or local_hour >= cutoff_hour or epsilon_upper <= 0.0:
        return {
            "buckets": out,
            "upper_tail_floor_applied": False,
            "epsilon_upper": float(epsilon_upper),
        }

    # Find highest-probability bucket index (mode)
    mode_idx = max(range(len(out)), key=lambda i: float(out[i].get("probability", 0.0)))
    upper_idx = mode_idx + 1
    if upper_idx >= len(out):
        return {
            "buckets": out,
            "upper_tail_floor_applied": False,
            "epsilon_upper": float(epsilon_upper),
        }

    current_upper_p = float(out[upper_idx].get("probability", 0.0))
    if current_upper_p >= epsilon_upper:
        return {
            "buckets": out,
            "upper_tail_floor_applied": False,
            "epsilon_upper": float(epsilon_upper),
        }

    deficit = epsilon_upper - current_upper_p
    donor_indices = [i for i in range(len(out)) if i != upper_idx and float(out[i].get("probability", 0.0)) > 0.0]
    donor_mass = sum(float(out[i]["probability"]) for i in donor_indices)
    if donor_mass <= deficit:
        return {
            "buckets": out,
            "upper_tail_floor_applied": False,
            "epsilon_upper": float(epsilon_upper),
        }

    scale = (donor_mass - deficit) / donor_mass
    for i in donor_indices:
        out[i]["probability"] = round(float(out[i]["probability"]) * scale, 6)
    out[upper_idx]["probability"] = round(epsilon_upper, 6)

    # Normalize residual rounding drift onto mode bucket so sum == 1.0
    total = sum(float(b["probability"]) for b in out)
    if total > 0:
        drift = round(1.0 - total, 6)
        out[mode_idx]["probability"] = round(max(0.0, float(out[mode_idx]["probability"]) + drift), 6)

    return {
        "buckets": out,
        "upper_tail_floor_applied": True,
        "epsilon_upper": float(epsilon_upper),
        "upper_bucket_label": out[upper_idx].get("label"),
    }


def evaluate_step2_shadow_candidate(
    *,
    station_code: str,
    local_hour: int,
    baseline_1_buckets: list[dict[str, Any]],
    unit: str,
    bucket_mapping: str = "half_int_round",
    locked_min_settled_value: int | None,
    nwp_daily_max_c: float,
    model_spread_c: float,
    manifest: dict[str, Any] | None = None,
    manifest_path: Path = DEFAULT_STEP2_MANIFEST_PATH,
) -> dict[str, Any]:
    """Evaluate Step-2 Shadow Candidate strictly gated by step2_gate_manifest.yaml."""
    cfg = manifest if manifest is not None else load_step2_gate_manifest(manifest_path)
    code_u = str(station_code).upper()
    b1_copy = [dict(b) for b in baseline_1_buckets]

    tail_cfg = cfg.get("tail_guard") or {}
    epsilon_upper = float(tail_cfg.get("epsilon_upper", DEFAULT_EPSILON_UPPER))
    cutoff_hour = int(tail_cfg.get("apply_before_local_hour", DEFAULT_CUTOFF_LOCAL_HOUR))
    min_sigma_rem = float(tail_cfg.get("min_sigma_rem_c", 0.25))

    hour_bucket = map_local_hour_to_bucket(local_hour, cfg.get("hour_buckets"))
    if hour_bucket is None:
        return {
            "candidate_2_shadow_probs": b1_copy,
            "step2_gate_applied": False,
            "step2_hour_bucket": None,
            "step2_fallback_reason": f"outside_step2_hour_window:local_hour={local_hour}",
            "upper_tail_floor_applied": False,
        }

    stations_cfg = cfg.get("stations") or {}
    stn_cfg = stations_cfg.get(code_u)
    if not isinstance(stn_cfg, dict):
        return {
            "candidate_2_shadow_probs": b1_copy,
            "step2_gate_applied": False,
            "step2_hour_bucket": hour_bucket,
            "step2_fallback_reason": "station_not_in_oos_manifest",
            "upper_tail_floor_applied": False,
        }

    hour_cfg = (stn_cfg.get("hours") or {}).get(hour_bucket)
    if not isinstance(hour_cfg, dict) or not bool(hour_cfg.get("enabled", False)):
        reason = (
            str(hour_cfg.get("reason"))
            if isinstance(hour_cfg, dict) and hour_cfg.get("reason")
            else f"manifest_hour_disabled:{hour_bucket}"
        )
        return {
            "candidate_2_shadow_probs": b1_copy,
            "step2_gate_applied": False,
            "step2_hour_bucket": hour_bucket,
            "step2_fallback_reason": reason,
            "upper_tail_floor_applied": False,
        }

    if locked_min_settled_value is None:
        return {
            "candidate_2_shadow_probs": b1_copy,
            "step2_gate_applied": False,
            "step2_hour_bucket": hour_bucket,
            "step2_fallback_reason": "missing_intraday_observed_max",
            "upper_tail_floor_applied": False,
        }

    params = hour_cfg.get("params") or {}
    alpha = float(params.get("alpha", 0.2))
    c0 = float(params.get("c0", 0.25))
    c1 = float(params.get("c1", 0.0))
    c2 = float(params.get("c2", 0.5))

    obs_max_c = (
        fahrenheit_to_celsius(float(locked_min_settled_value))
        if unit == "fahrenheit"
        else float(locked_min_settled_value)
    )
    # Remaining daylight decay factor (peaks ~14:00-15:00 local, decays toward evening)
    rem_hours = max(0.0, 17.0 - float(local_hour))
    decay = math.exp(-alpha * max(1.0, 18.0 - float(local_hour))) if local_hour >= 15 else 1.0
    rem_upside_c = max(0.0, (float(nwp_daily_max_c) - obs_max_c) * (rem_hours / 8.0) * decay)
    mu_rem_c = obs_max_c + rem_upside_c
    sigma_rem_c = max(
        min_sigma_rem,
        math.sqrt(
            max(0.04, c0 + c1 * (float(model_spread_c) ** 2) + c2 * (rem_upside_c ** 2))
            + QUANTIZATION_VARIANCE_WHOLE_C
        ),
    )

    grid = [
        {k: v for k, v in b.items() if k != "probability"}
        for b in b1_copy
    ]
    raw_c2 = integrate_discrete_buckets(mu_rem_c, sigma_rem_c, grid)
    trunc = apply_observed_lower_bound_truncation(
        raw_c2,
        locked_min_settled_value=locked_min_settled_value,
        unit=unit,
        bucket_mapping=bucket_mapping,
    )
    guarded = apply_residual_upper_tail_floor(
        trunc["buckets"],
        local_hour=local_hour,
        epsilon_upper=epsilon_upper,
        cutoff_hour=cutoff_hour,
    )

    return {
        "candidate_2_shadow_probs": guarded["buckets"],
        "step2_gate_applied": True,
        "step2_hour_bucket": hour_bucket,
        "step2_fallback_reason": None,
        "upper_tail_floor_applied": guarded["upper_tail_floor_applied"],
        "step2_params": {"alpha": alpha, "c0": c0, "c1": c1, "c2": c2, "sigma_rem_c": round(sigma_rem_c, 4)},
    }
