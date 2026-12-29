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
from dataclasses import dataclass
from typing import Any

QUANTIZATION_VARIANCE_WHOLE_C = 1.0 / 12.0  # ~0.083333 C^2
DEFAULT_DF = 6
DEFAULT_SHRINKAGE_K = 15.0
DEFAULT_HALF_LIFE_DAYS = 14.0
DEFAULT_MIN_SECTOR_SAMPLES = 15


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
) -> list[dict[str, Any]]:
    """Integrate Student-t(mean_c, sigma_c, df) over discrete 1C buckets [k-0.5, k+0.5].

    Each bucket dict supports:
      - label: str
      - lower_c: float | None (None means -inf)
      - upper_c: float | None (None means +inf)
    """
    if sigma_c <= 0:
        raise ValueError("sigma_c must be positive")

    results: list[dict[str, Any]] = []
    for b in buckets:
        lo = b.get("lower_c")
        hi = b.get("upper_c")
        cdf_lo = 0.0 if lo is None else student_t_cdf((float(lo) - mean_c) / sigma_c, df=df)
        cdf_hi = 1.0 if hi is None else student_t_cdf((float(hi) - mean_c) / sigma_c, df=df)
        prob = max(0.0, cdf_hi - cdf_lo)
        results.append(
            {
                "label": str(b.get("label")),
                "lower_c": lo,
                "upper_c": hi,
                "probability": round(prob, 6),
            }
        )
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
