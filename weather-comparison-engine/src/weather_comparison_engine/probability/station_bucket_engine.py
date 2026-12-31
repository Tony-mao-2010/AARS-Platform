"""P0.1 Station temperature multi-source MOS, Student-t (df=6) bucket probabilities, and regime divergence breaker.

Pure standard library (zero external scientific dependencies).
Enforces:
- Explicit named NWP provider_model_id (rejects black-box 'best_match') and init_run_utc provenance.
- Wind-sector stratified EWMA MOS (half-life 14d, empirical Bayes shrinkage n / (n + 15)).
- Total uncertainty composition including 1/12 quantization floor for whole-degree METAR.
- Hard regime divergence circuit breaker (|TAF - NWP| >= 1.5C caution / >= 2.0C NO_TRADE_REGIME_DIVERGENCE).
- Regularized minimum-variance covariance weighting interface: w* ~ (Sigma + lambda * I)^(-1) * 1.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any

QUANTIZATION_VARIANCE_WHOLE_C = 1.0 / 12.0  # ~0.083333 C^2
DEFAULT_DF = 6
DEFAULT_SHRINKAGE_K = 15.0
DEFAULT_HALF_LIFE_DAYS = 14.0
DEFAULT_MIN_SECTOR_SAMPLES = 15

_RANGE_BUCKET_RE = re.compile(
    r"(?P<lo>-?\d+(?:\.\d+)?)\s*(?:°\s*(?P<u1>[CF]))?\s*(?:-|to)\s*(?P<hi>-?\d+(?:\.\d+)?)\s*°?\s*(?P<u2>[CF])?",
    re.IGNORECASE,
)
_OPEN_LE_RE = re.compile(
    r"(?:<=|≤)\s*(?P<bound>-?\d+(?:\.\d+)?)\s*°?\s*(?P<unit>[CF])?|(?P<bound2>-?\d+(?:\.\d+)?)\s*°?\s*(?P<unit2>[CF])?\s*(?:or\s+(?:below|less))",
    re.IGNORECASE,
)
_OPEN_GE_RE = re.compile(
    r"(?:>=|≥)\s*(?P<bound>-?\d+(?:\.\d+)?)\s*°?\s*(?P<unit>[CF])?|(?P<bound2>-?\d+(?:\.\d+)?)\s*°?\s*(?P<unit2>[CF])?\s*(?:or\s+(?:higher|above|more))",
    re.IGNORECASE,
)
_SINGLE_BUCKET_RE = re.compile(
    r"(?P<val>-?\d+(?:\.\d+)?)\s*°?\s*(?P<unit>[CF])?",
    re.IGNORECASE,
)


def celsius_to_fahrenheit(temp_c: float) -> float:
    return (float(temp_c) * 9.0 / 5.0) + 32.0


def fahrenheit_to_celsius(temp_f: float) -> float:
    return (float(temp_f) - 32.0) * 5.0 / 9.0


def _resolve_unit(unit_char: str | None, default_unit: str) -> str:
    if unit_char:
        return "fahrenheit" if unit_char.upper() == "F" else "celsius"
    return "fahrenheit" if default_unit.lower().startswith("f") else "celsius"


def parse_polymarket_bucket_spec(
    label: str,
    *,
    default_unit: str = "celsius",
    bucket_mapping: str = "half_int_round",
) -> dict[str, Any]:
    """Parse Polymarket bucket labels into continuous integration bounds.

    bucket_mapping:
      - "half_int_round" (ZSPD/KLGA default): integer k covers [k-0.5, k+0.5], range [lo, hi] covers [lo-0.5, hi+0.5]
      - "floor_0.1c_bucket" (HKO 0.1°C exact): integer k covers [k.0, k.0 + 1.0], <=b covers (-inf, b+1.0], >=b covers [b.0, +inf)
    """
    text = str(label or "").strip()
    is_floor = bucket_mapping == "floor_0.1c_bucket"
    lo_offset = 0.0 if is_floor else -0.5
    hi_offset = 1.0 if is_floor else 0.5

    m_le = _OPEN_LE_RE.search(text)
    if m_le:
        bound = float(m_le.group("bound") or m_le.group("bound2"))
        unit = _resolve_unit(m_le.group("unit") or m_le.group("unit2"), default_unit)
        hi = bound + hi_offset
        if unit == "fahrenheit":
            return {
                "label": text,
                "unit": "fahrenheit",
                "lower_f": None,
                "upper_f": hi,
                "lower_c": None,
                "upper_c": fahrenheit_to_celsius(hi),
            }
        return {"label": text, "unit": "celsius", "lower_c": None, "upper_c": hi, "bucket_mapping": bucket_mapping}

    m_ge = _OPEN_GE_RE.search(text)
    if m_ge:
        bound = float(m_ge.group("bound") or m_ge.group("bound2"))
        unit = _resolve_unit(m_ge.group("unit") or m_ge.group("unit2"), default_unit)
        lo = bound + lo_offset
        if unit == "fahrenheit":
            return {
                "label": text,
                "unit": "fahrenheit",
                "lower_f": lo,
                "upper_f": None,
                "lower_c": fahrenheit_to_celsius(lo),
                "upper_c": None,
            }
        return {"label": text, "unit": "celsius", "lower_c": lo, "upper_c": None, "bucket_mapping": bucket_mapping}

    m_rng = _RANGE_BUCKET_RE.search(text)
    if m_rng:
        lo_val = float(m_rng.group("lo"))
        hi_val = float(m_rng.group("hi"))
        if lo_val > hi_val:
            lo_val, hi_val = hi_val, lo_val
        unit = _resolve_unit(m_rng.group("u2") or m_rng.group("u1"), default_unit)
        lo = lo_val + lo_offset
        hi = hi_val + hi_offset
        if unit == "fahrenheit":
            return {
                "label": text,
                "unit": "fahrenheit",
                "lower_f": lo,
                "upper_f": hi,
                "lower_c": fahrenheit_to_celsius(lo),
                "upper_c": fahrenheit_to_celsius(hi),
            }
        return {"label": text, "unit": "celsius", "lower_c": lo, "upper_c": hi, "bucket_mapping": bucket_mapping}

    m_single = _SINGLE_BUCKET_RE.search(text)
    if m_single:
        val = float(m_single.group("val"))
        unit = _resolve_unit(m_single.group("unit"), default_unit)
        lo = val + lo_offset
        hi = val + hi_offset
        if unit == "fahrenheit":
            return {
                "label": text,
                "unit": "fahrenheit",
                "lower_f": lo,
                "upper_f": hi,
                "lower_c": fahrenheit_to_celsius(lo),
                "upper_c": fahrenheit_to_celsius(hi),
            }
        return {"label": text, "unit": "celsius", "lower_c": lo, "upper_c": hi, "bucket_mapping": bucket_mapping}

    raise ValueError(f"Unparseable temperature bucket label: {label!r}")


def build_klga_2f_buckets(
    center_f: int,
    *,
    num_middle_buckets: int = 5,
) -> list[dict[str, Any]]:
    """Build contiguous Polymarket-style 2°F buckets for KLGA covering (-inf, +inf).

    Matches NYC Polymarket even-odd 2°F intervals (e.g. "<=45°F", "46°F to 47°F", ..., ">=56°F").
    """
    even_center = int(center_f) - (int(center_f) % 2)
    half_span = num_middle_buckets // 2
    first_lo = even_center - (2 * half_span)
    last_hi = first_lo + (2 * num_middle_buckets) - 1

    buckets: list[dict[str, Any]] = [
        parse_polymarket_bucket_spec(f"<={first_lo - 1}°F", default_unit="fahrenheit")
    ]
    for lo in range(first_lo, last_hi, 2):
        buckets.append(
            parse_polymarket_bucket_spec(f"{lo}°F to {lo + 1}°F", default_unit="fahrenheit")
        )
    buckets.append(
        parse_polymarket_bucket_spec(f">={last_hi + 1}°F", default_unit="fahrenheit")
    )
    return buckets


def student_t_cdf(t: float, df: int = DEFAULT_DF) -> float:
    """Exact closed-form CDF for Student-t with df=6 (and Simpson fallback for other df)."""
    if df == 6:
        # Exact analytical antiderivative of f_6(t) = (15 / (16 * sqrt(6))) * (1 + t^2 / 6)^(-7/2)
        # Let x = t / sqrt(6), u = 1 + x^2:
        # F_6(t) = 0.5 + (x / (2 * sqrt(u))) * (1 + 1/(2*u) + 3/(8*u^2))
        x = t / math.sqrt(6.0)
        u = 1.0 + x * x
        val = 0.5 + (x / (2.0 * math.sqrt(u))) * (1.0 + 0.5 / u + 0.375 / (u * u))
        return max(0.0, min(1.0, val))

    # Fallback numerical integration for arbitrary df >= 2
    if t == 0.0:
        return 0.5
    sign = 1.0 if t > 0 else -1.0
    a, b = 0.0, abs(t)
    steps = 400
    h = (b - a) / steps
    coeff = math.gamma((df + 1.0) / 2.0) / (math.sqrt(df * math.pi) * math.gamma(df / 2.0))

    def pdf(z: float) -> float:
        return coeff * ((1.0 + (z * z) / df) ** (-(df + 1.0) / 2.0))

    total = pdf(a) + pdf(b)
    for i in range(1, steps):
        total += (4.0 if i % 2 == 1 else 2.0) * pdf(a + i * h)
    area = total * h / 3.0
    return max(0.0, min(1.0, 0.5 + sign * area))


def integrate_discrete_buckets(
    mean_c: float,
    sigma_c: float,
    buckets: list[dict[str, Any]],
    *,
    df: int = DEFAULT_DF,
    default_unit: str = "celsius",
) -> list[dict[str, Any]]:
    """Integrate Student-t(mean_c, sigma_c, df) over arbitrary custom buckets (°C or °F).

    Each bucket dict supports:
      - label: str
      - lower_c / upper_c: float | None (None means -inf / +inf)
      - lower_f / upper_f: float | None (Fahrenheit bounds, converted via exact affine mapping)
      - OR label-only (parsed via parse_polymarket_bucket_spec, e.g. "46°F to 47°F", "<=45°F")
    """
    if sigma_c <= 0:
        raise ValueError("sigma_c must be positive")

    results: list[dict[str, Any]] = []
    raw_probs: list[float] = []
    is_full_partition = bool(buckets)
    for idx, b in enumerate(buckets):
        spec = dict(b)
        has_explicit_c = ("lower_c" in spec) or ("upper_c" in spec)
        has_explicit_f = ("lower_f" in spec) or ("upper_f" in spec)
        if not has_explicit_c and not has_explicit_f:
            spec = parse_polymarket_bucket_spec(str(spec.get("label") or ""), default_unit=default_unit)
            has_explicit_f = ("lower_f" in spec) or ("upper_f" in spec)

        if has_explicit_f and not has_explicit_c:
            lo_f = spec.get("lower_f")
            hi_f = spec.get("upper_f")
            lo = None if lo_f is None else fahrenheit_to_celsius(float(lo_f))
            hi = None if hi_f is None else fahrenheit_to_celsius(float(hi_f))
        else:
            lo = spec.get("lower_c")
            hi = spec.get("upper_c")

        if idx == 0 and lo is not None:
            is_full_partition = False
        if idx == len(buckets) - 1 and hi is not None:
            is_full_partition = False

        cdf_lo = 0.0 if lo is None else student_t_cdf((float(lo) - mean_c) / sigma_c, df=df)
        cdf_hi = 1.0 if hi is None else student_t_cdf((float(hi) - mean_c) / sigma_c, df=df)
        prob = max(0.0, cdf_hi - cdf_lo)
        raw_probs.append(prob)
        row: dict[str, Any] = {
            "label": str(spec.get("label")),
            "lower_c": round(float(lo), 4) if lo is not None else None,
            "upper_c": round(float(hi), 4) if hi is not None else None,
            "probability": round(prob, 8),
        }
        if has_explicit_f or spec.get("unit") == "fahrenheit":
            row["unit"] = "fahrenheit"
            row["lower_f"] = spec.get("lower_f")
            row["upper_f"] = spec.get("upper_f")
        results.append(row)

    # Reconcile rounding residual on full (-inf, +inf) partitions so sum == 1.0 within < 1e-6
    if is_full_partition and results and abs(sum(raw_probs) - 1.0) < 1e-6:
        rounded_sum = sum(r["probability"] for r in results)
        diff = round(1.0 - rounded_sum, 8)
        if abs(diff) > 0:
            peak_idx = max(range(len(results)), key=lambda i: results[i]["probability"])
            results[peak_idx]["probability"] = round(results[peak_idx]["probability"] + diff, 8)

    return results


def classify_wind_sector(
    wind_direction_deg: float | None,
    *,
    onshore_min_deg: float = 45.0,
    onshore_max_deg: float = 165.0,
) -> str:
    """Stratify coastal station (e.g. ZSPD) wind into onshore sea-breeze vs offshore land-breeze."""
    if wind_direction_deg is None or not math.isfinite(float(wind_direction_deg)):
        return "unknown_wind"
    deg = float(wind_direction_deg) % 360.0
    if onshore_min_deg <= deg <= onshore_max_deg:
        return "onshore_sea_breeze"
    return "offshore_land_breeze"


def compute_ewma_shrunk_mos(
    history_records: list[dict[str, Any]],
    *,
    target_sector: str,
    half_life_days: float = DEFAULT_HALF_LIFE_DAYS,
    shrinkage_k: float = DEFAULT_SHRINKAGE_K,
    min_sector_samples: int = DEFAULT_MIN_SECTOR_SAMPLES,
) -> dict[str, Any]:
    """Compute wind-sector stratified EWMA MOS bias with empirical Bayes shrinkage.

    Strictly forbids cross-sector bias transfer. When n_sector < min_sector_samples,
    applies strong shrinkage toward zero bias (and 0.0 when n_sector == 0).
    Each record should contain: error_c (forecast - actual), age_days (>=0), wind_sector (or wind_deg).
    """
    matched: list[tuple[float, float]] = []  # (weight, error_c)
    for rec in history_records:
        if not isinstance(rec, dict):
            continue
        err = rec.get("error_c")
        if err is None or isinstance(err, bool):
            continue
        sector = rec.get("wind_sector") or classify_wind_sector(rec.get("wind_deg"))
        if sector != target_sector:
            continue
        age_days = max(0.0, float(rec.get("age_days", 0.0)))
        weight = 2.0 ** (-age_days / half_life_days)
        matched.append((weight, float(err)))

    n_sector = len(matched)
    if n_sector == 0:
        return {
            "target_sector": target_sector,
            "n_sector": 0,
            "min_sector_samples": min_sector_samples,
            "raw_ewma_bias_c": 0.0,
            "shrunk_bias_c": 0.0,
            "hist_resid_std_c": 1.2,
            "sector_sample_sufficient": False,
        }

    w_sum = sum(w for w, _ in matched)
    raw_ewma = sum(w * e for w, e in matched) / w_sum
    shrink_factor = n_sector / (n_sector + shrinkage_k)

    # When below minimum sector threshold, apply extra damping toward 0 (never cross-apply)
    if n_sector < min_sector_samples:
        shrink_factor *= n_sector / float(min_sector_samples)

    shrunk_bias = raw_ewma * shrink_factor

    # Weighted residual std around shrunk bias
    var = sum(w * ((e - shrunk_bias) ** 2) for w, e in matched) / w_sum
    resid_std = max(0.5, math.sqrt(max(0.0, var)))

    return {
        "target_sector": target_sector,
        "n_sector": n_sector,
        "min_sector_samples": min_sector_samples,
        "raw_ewma_bias_c": round(raw_ewma, 4),
        "shrunk_bias_c": round(shrunk_bias, 4),
        "hist_resid_std_c": round(resid_std, 4),
        "sector_sample_sufficient": n_sector >= min_sector_samples,
    }


def compute_min_variance_weights(
    error_covariance: list[list[float]],
    *,
    l2_lambda: float = 0.1,
) -> list[float]:
    """Compute regularized minimum-variance weights w* ~ (Sigma_err + lambda * I)^(-1) * 1.

    Projects negative weights to 0 and normalizes to sum to 1.0.
    """
    m = len(error_covariance)
    if m == 0:
        return []
    if m == 1:
        return [1.0]

    # Build augmented matrix [A | b] where A = Sigma + lambda * I, b = [1, ..., 1]
    aug = [
        [
            float(error_covariance[i][j]) + (l2_lambda if i == j else 0.0)
            for j in range(m)
        ]
        + [1.0]
        for i in range(m)
    ]

    # Gaussian elimination with partial pivoting
    for col in range(m):
        pivot_row = max(range(col, m), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            return [round(1.0 / m, 6) for _ in range(m)]
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        for j in range(col, m + 1):
            aug[col][j] /= pivot
        for r in range(m):
            if r == col:
                continue
            factor = aug[r][col]
            for j in range(col, m + 1):
                aug[r][j] -= factor * aug[col][j]

    raw = [max(0.0, aug[i][m]) for i in range(m)]
    total = sum(raw)
    if total <= 0.0:
        return [round(1.0 / m, 6) for _ in range(m)]
    return [round(x / total, 6) for x in raw]


@dataclass(frozen=True)
class ModelForecastInput:
    provider_model_id: str
    init_run_utc: str
    forecast_max_c: float
    ensemble_spread_c: float = 0.0


def evaluate_station_bucket_distribution(
    *,
    station_code: str,
    target_date: str,
    model_forecasts: list[ModelForecastInput],
    taf_max_c: float | None,
    wind_direction_deg: float | None,
    history_records: list[dict[str, Any]],
    buckets: list[dict[str, Any]],
    has_t_group_precision: bool = False,
    metar_trend_confirmed: bool = False,
    error_covariance: list[list[float]] | None = None,
    l2_lambda: float = 0.1,
    df: int = DEFAULT_DF,
) -> dict[str, Any]:
    """Full P0.1 pipeline: explicit NWP fusion + wind-sector shrunk MOS + Student-t + divergence breaker."""
    if not model_forecasts:
        raise ValueError("At least one explicit named NWP model forecast is required")

    for mf in model_forecasts:
        if mf.provider_model_id.strip().lower() == "best_match":
            raise ValueError("Black-box 'best_match' provider_model_id is forbidden in P0.1")
        if not mf.init_run_utc.strip():
            raise ValueError("init_run_utc is required for forecast provenance")

    # Compute NWP ensemble weights (covariance-regularized if provided, else equal)
    if error_covariance and len(error_covariance) == len(model_forecasts):
        weights = compute_min_variance_weights(error_covariance, l2_lambda=l2_lambda)
    else:
        weights = [round(1.0 / len(model_forecasts), 6) for _ in model_forecasts]

    nwp_mean_c = sum(w * mf.forecast_max_c for w, mf in zip(weights, model_forecasts))

    # Inter-model spread + ensemble spread
    if len(model_forecasts) > 1:
        inter_model_var = sum(
            w * ((mf.forecast_max_c - nwp_mean_c) ** 2)
            for w, mf in zip(weights, model_forecasts)
        )
    else:
        inter_model_var = 0.0
    ens_spread_var = max(
        (mf.ensemble_spread_c ** 2 for mf in model_forecasts),
        default=0.0,
    )
    sigma_model_spread = math.sqrt(inter_model_var + ens_spread_var)

    # Wind-sector stratified shrunk MOS
    target_sector = classify_wind_sector(wind_direction_deg)
    mos = compute_ewma_shrunk_mos(history_records, target_sector=target_sector)
    shrunk_bias_c = mos["shrunk_bias_c"]
    sigma_hist_resid = mos["hist_resid_std_c"]

    # Quantization floor for whole-degree METAR (no T-group)
    sigma_quant_sq = 0.0 if has_t_group_precision else QUANTIZATION_VARIANCE_WHOLE_C

    # TAF vs NWP divergence check & hard circuit breaker
    delta_taf_nwp = (taf_max_c - nwp_mean_c) if taf_max_c is not None else 0.0
    abs_div = abs(delta_taf_nwp)

    if taf_max_c is not None and abs_div >= 2.0 and not metar_trend_confirmed:
        regime_flag = "NO_TRADE_REGIME_DIVERGENCE"
        position_scale = 0.0
        # Do not stack unconfirmed cold-bias correction on top of an active regime divergence
        applied_bias_c = 0.0
    elif taf_max_c is not None and abs_div >= 1.5:
        regime_flag = "DIVERGENCE_CAUTION"
        position_scale = 0.5
        applied_bias_c = shrunk_bias_c
    else:
        regime_flag = "ALIGNED"
        position_scale = 1.0
        applied_bias_c = shrunk_bias_c

    corrected_mean_c = round(nwp_mean_c - applied_bias_c, 3)

    sigma_total = math.sqrt(
        (sigma_hist_resid ** 2)
        + (sigma_model_spread ** 2)
        + sigma_quant_sq
        + ((0.5 * delta_taf_nwp) ** 2)
    )
    if regime_flag in {"DIVERGENCE_CAUTION", "NO_TRADE_REGIME_DIVERGENCE"}:
        # Inflate uncertainty under regime divergence
        sigma_total = max(sigma_total, 1.5)

    bucket_probs = integrate_discrete_buckets(
        corrected_mean_c,
        sigma_total,
        buckets,
        df=df,
    )

    return {
        "schema_version": "station_bucket_distribution.v1",
        "station_code": station_code,
        "target_date": target_date,
        "best_match_used": False,
        "provider_models": [
            {
                "provider_model_id": mf.provider_model_id,
                "init_run_utc": mf.init_run_utc,
                "forecast_max_c": mf.forecast_max_c,
                "ensemble_spread_c": mf.ensemble_spread_c,
                "weight": w,
            }
            for mf, w in zip(model_forecasts, weights)
        ],
        "nwp_raw_mean_c": round(nwp_mean_c, 3),
        "taf_max_c": taf_max_c,
        "delta_taf_nwp_c": round(delta_taf_nwp, 3) if taf_max_c is not None else None,
        "wind_sector": target_sector,
        "mos": mos,
        "applied_bias_c": round(applied_bias_c, 4),
        "corrected_mean_c": corrected_mean_c,
        "sigma_components": {
            "hist_resid_c": round(sigma_hist_resid, 4),
            "model_spread_c": round(sigma_model_spread, 4),
            "quantization_var_c2": round(sigma_quant_sq, 6),
            "taf_nwp_term_c": round(abs(0.5 * delta_taf_nwp), 4),
            "sigma_total_c": round(sigma_total, 4),
            "student_t_df": df,
        },
        "regime_flag": regime_flag,
        "position_scale": position_scale,
        "metar_trend_confirmed": metar_trend_confirmed,
        "buckets": bucket_probs,
    }


def apply_observed_lower_bound_truncation(
    buckets: list[dict[str, Any]],
    *,
    locked_min_settled_value: float | int | None,
    unit: str = "celsius",
    bucket_mapping: str = "half_int_round",
    min_feasible_mass: float = 1e-9,
    tail_decay_rate: float = 0.6,
) -> dict[str, Any]:
    """Apply Step-1 physical lower-bound hard truncation & conditional renormalization.

    - Zeroes all buckets whose upper bound is strictly below the locked physical lower bound:
        * half_int_round (ZSPD/KLGA): locked_bound = locked_min_settled_value - 0.5
        * floor_0.1c_bucket (HKO):    locked_bound = float(locked_min_settled_value)
    - Renormalizes remaining feasible buckets so abs(sum(p) - 1.0) < 1e-6.
    - Tail-breach guard: if feasible prior mass < min_feasible_mass (1e-9), never raises
      ZeroDivisionError; marks OBSERVED_TAIL_BREACH (position_scale=0.0) and falls back to
      a smooth one-sided exponentially decaying distribution over feasible buckets.
    """
    copied = [dict(b) for b in buckets]
    if locked_min_settled_value is None or not copied:
        return {
            "buckets": copied,
            "truncation_applied": False,
            "truncation_status": "NOT_APPLIED",
            "locked_min_settled_value": locked_min_settled_value,
            "truncated_mass": 0.0,
            "feasible_prior_mass": round(sum(float(b.get("probability", 0.0)) for b in copied), 8),
            "tail_breach": False,
            "override_regime_flag": None,
            "override_position_scale": None,
        }

    is_f = unit.lower().startswith("f")
    offset = 0.0 if bucket_mapping == "floor_0.1c_bucket" else 0.5
    locked_bound = float(locked_min_settled_value) - offset

    feasible_indices: list[int] = []
    truncated_mass = 0.0
    feasible_mass = 0.0

    for idx, b in enumerate(copied):
        p = max(0.0, float(b.get("probability", 0.0)))
        hi = b.get("upper_f") if (is_f and "upper_f" in b) else b.get("upper_c")
        if is_f and "upper_f" not in b and hi is not None:
            hi = celsius_to_fahrenheit(float(hi))
        if hi is not None and float(hi) <= locked_bound + 1e-9:
            b["probability"] = 0.0
            truncated_mass += p
        else:
            feasible_indices.append(idx)
            feasible_mass += p

    # If even the rightmost bucket was below locked_bound (degenerate custom grid), keep rightmost open/last bucket
    if not feasible_indices:
        feasible_indices = [len(copied) - 1]
        feasible_mass = 0.0

    if feasible_mass < min_feasible_mass:
        # Smooth one-sided decaying fallback starting from lowest feasible bucket (no ZeroDivisionError)
        weights = [math.exp(-tail_decay_rate * k) for k in range(len(feasible_indices))]
        w_sum = sum(weights)
        for k, idx in enumerate(feasible_indices):
            copied[idx]["probability"] = round(weights[k] / w_sum, 8)
        diff = round(1.0 - sum(float(b["probability"]) for b in copied), 8)
        if abs(diff) > 0:
            peak_idx = feasible_indices[0]
            copied[peak_idx]["probability"] = round(float(copied[peak_idx]["probability"]) + diff, 8)
        return {
            "buckets": copied,
            "truncation_applied": True,
            "truncation_status": "OBSERVED_TAIL_BREACH",
            "locked_min_settled_value": locked_min_settled_value,
            "truncated_mass": round(truncated_mass, 8),
            "feasible_prior_mass": round(feasible_mass, 12),
            "tail_breach": True,
            "override_regime_flag": "OBSERVED_TAIL_BREACH",
            "override_position_scale": 0.0,
        }

    for idx in feasible_indices:
        p = max(0.0, float(copied[idx].get("probability", 0.0)))
        copied[idx]["probability"] = round(p / feasible_mass, 8)

    diff = round(1.0 - sum(float(b["probability"]) for b in copied), 8)
    if abs(diff) > 0:
        peak_idx = max(feasible_indices, key=lambda i: float(copied[i]["probability"]))
        copied[peak_idx]["probability"] = round(float(copied[peak_idx]["probability"]) + diff, 8)

    return {
        "buckets": copied,
        "truncation_applied": True,
        "truncation_status": "TRUNCATED_AND_RENORMALIZED",
        "locked_min_settled_value": locked_min_settled_value,
        "truncated_mass": round(truncated_mass, 8),
        "feasible_prior_mass": round(feasible_mass, 8),
        "tail_breach": False,
        "override_regime_flag": None,
        "override_position_scale": None,
    }
