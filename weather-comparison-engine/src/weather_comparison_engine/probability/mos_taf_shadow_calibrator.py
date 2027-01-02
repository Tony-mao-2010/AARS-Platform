"""Candidate-3 Shadow Calibrator: OOS-Gated Historical MOS Prior + Adaptive NWP Weights + Shrunk TAF Mean-Fusion.

Strictly SHADOW_ONLY:
- Driven 100% by `config/station_mos_priors.yaml` (zero hardcoded station names).
- Stations that failed chronological 2026 OOS gating (`enabled: false`) or are absent from the
  manifest do NOT apply historical MOS bias/weight/sigma priors.
- Optional shrunk TAF mean-fusion blends official airport TAF `TX` into the mean with a capped
  shift (`|shift| <= taf_mean_fusion_max_shift_c`) rather than only widening variance.
- NEVER modifies Baseline-1 default buckets.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import yaml

from weather_comparison_engine.probability.station_bucket_engine import (
    QUANTIZATION_VARIANCE_WHOLE_C,
    apply_observed_lower_bound_truncation,
    integrate_discrete_buckets,
)

DEFAULT_MOS_PRIORS_PATH = Path(__file__).resolve().parents[3] / "config" / "station_mos_priors.yaml"
DEFAULT_TAF_FUSION_WEIGHT = 0.25
DEFAULT_TAF_MAX_SHIFT_C = 1.5
DEFAULT_SIGMA_BASE_C = 1.2


def load_station_mos_priors(manifest_path: Path = DEFAULT_MOS_PRIORS_PATH) -> dict[str, Any]:
    if not manifest_path.exists():
        return {"stations": {}}
    return yaml.safe_load(manifest_path.read_text(encoding="utf-8")) or {}


def evaluate_mos_taf_shadow_candidate(
    *,
    station_code: str,
    baseline_1_buckets: list[dict[str, Any]],
    unit: str,
    bucket_mapping: str,
    ecmwf_max_c: float | None,
    gfs_max_c: float | None,
    taf_max_c: float | None = None,
    locked_min_settled_value: float | None = None,
    has_t_group_precision: bool = False,
    manifest: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Candidate-3 (MOS prior + adaptive NWP weights + shrunk TAF mean-fusion) shadow distribution."""
    b1_copy = [dict(b) for b in baseline_1_buckets]
    code = str(station_code).upper()
    cfg = manifest if manifest is not None else load_station_mos_priors()
    stations_cfg = cfg.get("stations") or {}
    stn_cfg = stations_cfg.get(code)

    mos_enabled = bool(isinstance(stn_cfg, dict) and stn_cfg.get("enabled"))
    w_taf = float(cfg.get("taf_mean_fusion_weight", DEFAULT_TAF_FUSION_WEIGHT))
    max_taf_shift = float(cfg.get("taf_mean_fusion_max_shift_c", DEFAULT_TAF_MAX_SHIFT_C))

    if ecmwf_max_c is None and gfs_max_c is None:
        return {
            "candidate_3_mos_taf_shadow_probs": b1_copy,
            "mos_prior_applied": False,
            "taf_mean_fusion_applied": False,
            "mos_taf_corrected_mean_c": None,
            "mos_taf_sigma_c": None,
            "mos_fallback_reason": "missing_nwp_forecasts",
        }

    if not mos_enabled and taf_max_c is None:
        reason = "mos_station_not_in_manifest" if stn_cfg is None else "mos_station_oos_gate_disabled"
        return {
            "candidate_3_mos_taf_shadow_probs": b1_copy,
            "mos_prior_applied": False,
            "taf_mean_fusion_applied": False,
            "mos_taf_corrected_mean_c": None,
            "mos_taf_sigma_c": None,
            "mos_fallback_reason": reason,
        }

    # 1. Adaptive NWP weighting + shrunk historical MOS bias prior (if OOS-gate enabled)
    if mos_enabled:
        w_ec = float(stn_cfg.get("ecmwf_weight", 0.5))
        w_gf = float(stn_cfg.get("gfs_weight", 0.5))
        shrunk_bias = float(stn_cfg.get("shrunk_bias_c", 0.0))
        sigma_base = float(stn_cfg.get("hist_resid_std_c", DEFAULT_SIGMA_BASE_C))
    else:
        w_ec, w_gf = 0.5, 0.5
        shrunk_bias = 0.0
        sigma_base = DEFAULT_SIGMA_BASE_C

    if ecmwf_max_c is not None and gfs_max_c is not None:
        w_sum = w_ec + w_gf
        nwp_mean = (w_ec * float(ecmwf_max_c) + w_gf * float(gfs_max_c)) / (w_sum if w_sum > 0 else 1.0)
        spread_c = abs(float(ecmwf_max_c) - float(gfs_max_c)) / 2.0
    else:
        nwp_mean = float(ecmwf_max_c if ecmwf_max_c is not None else gfs_max_c)
        spread_c = 0.0

    mu_c = nwp_mean + shrunk_bias

    # 2. Shrunk TAF mean-fusion (capped to prevent single-issue TAF outliers)
    taf_applied = False
    taf_var = 0.0
    if taf_max_c is not None and w_taf > 0.0:
        raw_delta = float(taf_max_c) - mu_c
        taf_shift = max(-max_taf_shift, min(max_taf_shift, w_taf * raw_delta))
        mu_c += taf_shift
        taf_applied = True
        # Residual disagreement after fusion still contributes modestly to uncertainty
        resid_delta = float(taf_max_c) - mu_c
        taf_var = (0.35 * resid_delta) ** 2

    quant_var = 0.0 if has_t_group_precision else QUANTIZATION_VARIANCE_WHOLE_C
    sigma_total_c = math.sqrt(max(0.25, sigma_base**2 + spread_c**2 + quant_var + taf_var))

    # 3. Integrate onto the exact same discrete bucket definitions as Baseline-1
    bucket_defs = [
        {"label": b["label"], "lower_c": b.get("lower_c"), "upper_c": b.get("upper_c")}
        for b in b1_copy
    ]
    probs = integrate_discrete_buckets(
        mean_c=mu_c,
        sigma_c=sigma_total_c,
        buckets=bucket_defs,
        df=6,
    )

    if locked_min_settled_value is not None:
        trunc = apply_observed_lower_bound_truncation(
            probs,
            locked_min_settled_value=float(locked_min_settled_value),
            unit=unit,
            bucket_mapping=bucket_mapping,
        )
        probs = trunc["buckets"]

    return {
        "candidate_3_mos_taf_shadow_probs": probs,
        "mos_prior_applied": mos_enabled,
        "taf_mean_fusion_applied": taf_applied,
        "mos_taf_corrected_mean_c": round(mu_c, 3),
        "mos_taf_sigma_c": round(sigma_total_c, 4),
        "mos_fallback_reason": None if mos_enabled else "mos_disabled_taf_only",
    }
