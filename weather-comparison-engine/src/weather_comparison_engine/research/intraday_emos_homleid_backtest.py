"""Offline Research: Intraday Nowcasting Step 2 — Homleid (1995) + Gneiting (2005) Conditional EMOS Backtest.

Strictly offline research module (TASK-20261230-003):
- Does NOT modify production ops-sync or station_bucket_engine defaults.
- Fetches cross-season historical routine METARs (IEM ASOS, report_type=3 excluding SPECI)
  and explicit historical hourly NWP (Open-Meteo ecmwf_ifs025 + gfs_seamless, NO best_match).
- Evaluates Baseline-0 (static prior), Baseline-1 (Step-1 physical lower-bound hard truncation),
  and Candidate-2 (Step-1 + Homleid exponential bias decay + conditional EMOS on T_max)
  using strictly chronological Purged Walk-Forward validation (1-day purge gap, zero future leakage).
"""
from __future__ import annotations

import csv
import io
import json
import math
import time
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from weather_comparison_engine.probability.station_bucket_engine import (
    DEFAULT_DF,
    QUANTIZATION_VARIANCE_WHOLE_C,
    apply_observed_lower_bound_truncation,
    build_klga_2f_buckets,
    celsius_to_fahrenheit,
    fahrenheit_to_celsius,
    integrate_discrete_buckets,
    student_t_cdf,
)

IEM_ASOS_URL = "https://mesonet.agron.iastate.edu/cgi-bin/request/asos.py"
OPEN_METEO_HIST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

STATION_META: dict[str, dict[str, Any]] = {
    "ZSPD": {
        "lat": 31.1443,
        "lon": 121.8083,
        "tz_name": "Asia/Shanghai",
        "unit": "celsius",
        "bucket_mode": "celsius_1c",
    },
    "KLGA": {
        "lat": 40.7769,
        "lon": -73.8740,
        "tz_name": "America/New_York",
        "unit": "fahrenheit",
        "bucket_mode": "fahrenheit_2f",
    },
}

EVAL_LOCAL_HOURS = (9, 12, 15, 18)


def round_half_towards_pos_inf(val: float) -> int:
    dec = Decimal(str(round(val, 6)))
    if dec >= 0:
        return int(dec.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    return int((dec + Decimal("0.5")).to_integral_value(rounding=ROUND_FLOOR))


def settled_value_from_c(temp_c: float, unit: str) -> int:
    if unit == "fahrenheit":
        return round_half_towards_pos_inf(celsius_to_fahrenheit(temp_c))
    return round_half_towards_pos_inf(temp_c)


def _default_celsius_buckets(center_c: int) -> list[dict[str, Any]]:
    buckets = [{"label": f"<={center_c - 3}C", "lower_c": None, "upper_c": center_c - 2.5}]
    for k in range(center_c - 2, center_c + 3):
        buckets.append({"label": f"{k}C", "lower_c": k - 0.5, "upper_c": k + 0.5})
    buckets.append({"label": f">={center_c + 3}C", "lower_c": center_c + 2.5, "upper_c": None})
    return buckets


def build_station_buckets(center_c: float, unit: str) -> list[dict[str, Any]]:
    if unit == "fahrenheit":
        center_f = round(celsius_to_fahrenheit(center_c))
        return build_klga_2f_buckets(center_f)
    return _default_celsius_buckets(round(center_c))


def find_true_bucket_index(buckets: list[dict[str, Any]], settled_val: int, unit: str) -> int:
    is_f = unit == "fahrenheit"
    for idx, b in enumerate(buckets):
        lo = b.get("lower_f") if is_f else b.get("lower_c")
        hi = b.get("upper_f") if is_f else b.get("upper_c")
        lo_ok = True if lo is None else (settled_val > float(lo) - 1e-9)
        hi_ok = True if hi is None else (settled_val <= float(hi) + 1e-9)
        if lo_ok and hi_ok:
            return idx
    return len(buckets) - 1


def homleid_remaining_forecast_c(
    hourly_nwp_c: dict[int, float],
    *,
    eval_hour: int,
    obs_temp_c: float,
    alpha: float,
) -> tuple[float, float]:
    """Homleid (1995) exponential bias decay over remaining hours tau > eval_hour.

    T_hat(tau | t) = T_NWP(tau) + (T_obs(t) - T_NWP(t)) * exp(-alpha * (tau - t))
    Returns (remaining_peak_c, nowcast_bias_c).
    """
    nwp_at_t = hourly_nwp_c.get(eval_hour)
    if nwp_at_t is None:
        # Fallback to nearest available hour
        nearest_h = min(hourly_nwp_c.keys(), key=lambda h: abs(h - eval_hour))
        nwp_at_t = hourly_nwp_c[nearest_h]
    bias_t = obs_temp_c - nwp_at_t

    rem_hours = [h for h in sorted(hourly_nwp_c.keys()) if h > eval_hour]
    if not rem_hours:
        return obs_temp_c - 0.5, bias_t

    adjusted = [
        hourly_nwp_c[h] + bias_t * math.exp(-alpha * float(h - eval_hour))
        for h in rem_hours
    ]
    return max(adjusted), bias_t


def compute_max_distribution_buckets(
    buckets: list[dict[str, Any]],
    *,
    rem_mean_c: float,
    rem_sigma_c: float,
    locked_min_settled: int,
    unit: str,
    df: int = DEFAULT_DF,
) -> list[dict[str, Any]]:
    """Exact discrete bucket probabilities for T_max = max(T_obs_max(t), T_rem(t)).

    - Buckets strictly below locked_min_settled -> 0.0
    - Lowest feasible bucket (containing locked_min_settled) -> F_rem(upper_bound)
    - Higher buckets -> F_rem(upper_bound) - F_rem(lower_bound)
    """
    sigma = max(0.15, float(rem_sigma_c))
    is_f = unit == "fahrenheit"
    locked_bound = float(locked_min_settled) - 0.5

    out: list[dict[str, Any]] = []
    feasible_indices: list[int] = []
    for idx, b in enumerate(buckets):
        row = dict(b)
        hi_u = b.get("upper_f") if is_f else b.get("upper_c")
        if hi_u is not None and float(hi_u) <= locked_bound + 1e-9:
            row["probability"] = 0.0
        else:
            feasible_indices.append(idx)
            row["probability"] = 0.0
        out.append(row)

    if not feasible_indices:
        out[-1]["probability"] = 1.0
        return out

    for pos, idx in enumerate(feasible_indices):
        b = out[idx]
        lo_c = b.get("lower_c")
        hi_c = b.get("upper_c")
        if is_f and lo_c is None and b.get("lower_f") is not None:
            lo_c = fahrenheit_to_celsius(float(b["lower_f"]))
        if is_f and hi_c is None and b.get("upper_f") is not None:
            hi_c = fahrenheit_to_celsius(float(b["upper_f"]))

        if pos == 0:
            # All probability mass <= upper bound of lowest feasible bucket collapses into locked_min bucket
            cdf_lo = 0.0
        else:
            cdf_lo = 0.0 if lo_c is None else student_t_cdf((float(lo_c) - rem_mean_c) / sigma, df=df)
        cdf_hi = 1.0 if hi_c is None else student_t_cdf((float(hi_c) - rem_mean_c) / sigma, df=df)
        out[idx]["probability"] = round(max(0.0, cdf_hi - cdf_lo), 8)

    diff = round(1.0 - sum(float(r["probability"]) for r in out), 8)
    if abs(diff) > 0:
        peak_idx = max(feasible_indices, key=lambda i: float(out[i]["probability"]))
        out[peak_idx]["probability"] = round(float(out[peak_idx]["probability"]) + diff, 8)
    return out


def discrete_bucket_crps(buckets: list[dict[str, Any]], true_idx: int, unit: str) -> float:
    """Ranked Probability Score / discrete CRPS scaled by bucket width (1°C or 2°F)."""
    step = 2.0 if unit == "fahrenheit" else 1.0
    cum_p = 0.0
    total = 0.0
    for idx, b in enumerate(buckets):
        cum_p += float(b["probability"])
        target_cdf = 1.0 if idx >= true_idx else 0.0
        total += ((cum_p - target_cdf) ** 2) * step
    return total


def discrete_brier_score(buckets: list[dict[str, Any]], true_idx: int) -> float:
    return sum(
        (float(b["probability"]) - (1.0 if idx == true_idx else 0.0)) ** 2
        for idx, b in enumerate(buckets)
    )


def discrete_log_loss(buckets: list[dict[str, Any]], true_idx: int) -> float:
    p_true = max(1e-9, min(1.0, float(buckets[true_idx]["probability"])))
    return -math.log(p_true)


def compute_calibration_ece(pred_outcome_pairs: list[tuple[float, float]], n_bins: int = 10) -> float:
    if not pred_outcome_pairs:
        return 0.0
    bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    for p, y in pred_outcome_pairs:
        b_idx = min(n_bins - 1, max(0, int(p * n_bins)))
        bins[b_idx].append((p, y))
    total = len(pred_outcome_pairs)
    ece = 0.0
    for grp in bins:
        if not grp:
            continue
        avg_p = sum(x[0] for x in grp) / len(grp)
        avg_y = sum(x[1] for x in grp) / len(grp)
        ece += (len(grp) / total) * abs(avg_p - avg_y)
    return ece


def _eval_candidate2_on_day(
    day: dict[str, Any],
    *,
    eval_hour: int,
    unit: str,
    alpha: float,
    c0: float,
    c1: float,
    c2: float,
) -> tuple[list[dict[str, Any]], int]:
    obs_hourly: dict[int, float] = day["obs_hourly_c"]
    ec_hourly: dict[int, float] = day["ecmwf_hourly_c"]
    gf_hourly: dict[int, float] = day["gfs_hourly_c"]
    mean_hourly: dict[int, float] = day["nwp_mean_hourly_c"]

    obs_up_to_t = [v for h, v in obs_hourly.items() if h <= eval_hour]
    obs_max_t_c = max(obs_up_to_t)
    obs_at_t_c = obs_hourly.get(eval_hour, obs_up_to_t[-1])
    locked_min = settled_value_from_c(obs_max_t_c, unit)

    rem_mean_c, _ = homleid_remaining_forecast_c(
        mean_hourly,
        eval_hour=eval_hour,
        obs_temp_c=obs_at_t_c,
        alpha=alpha,
    )
    rem_hours = [h for h in range(eval_hour + 1, 24) if h in ec_hourly and h in gf_hourly]
    if rem_hours:
        ec_rem_max = max(ec_hourly[h] for h in rem_hours)
        gf_rem_max = max(gf_hourly[h] for h in rem_hours)
        spread_rem = abs(ec_rem_max - gf_rem_max) / 2.0
    else:
        spread_rem = 0.0

    h_rem_frac = max(0.0, (23 - eval_hour) / 24.0)
    rem_var = max(0.04, c0 + c1 * (spread_rem ** 2) + c2 * h_rem_frac)
    rem_sigma_c = math.sqrt(rem_var)

    buckets = build_station_buckets(day["nwp_daily_max_c"], unit)
    probs = compute_max_distribution_buckets(
        buckets,
        rem_mean_c=rem_mean_c,
        rem_sigma_c=rem_sigma_c,
        locked_min_settled=locked_min,
        unit=unit,
    )
    true_idx = find_true_bucket_index(probs, day["settled_max"], unit)
    return probs, true_idx


def fit_emos_homleid_params(
    train_days: list[dict[str, Any]],
    *,
    eval_hour: int,
    unit: str,
    fixed_alpha: float | None = None,
) -> dict[str, float]:
    """Fit low-dimensional (alpha, c0, c1, c2) on training days only by minimizing CRPS."""
    alphas = [fixed_alpha] if fixed_alpha is not None else [0.10, 0.20, 0.35, 0.50]
    c0_grid = [0.09, 0.25, 0.50, 0.85]
    c1_grid = [0.0, 0.5, 1.0]
    c2_grid = [0.0, 0.5, 1.5, 3.0]
    h_rem_frac = max(0.0, (23 - eval_hour) / 24.0)

    # Precompute invariant per-day terms (buckets, locked_min, spread_rem, true_idx)
    base_items: list[tuple[dict[str, Any], list[dict[str, Any]], int, float, float, int]] = []
    for day in train_days:
        obs_hourly = day["obs_hourly_c"]
        ec_hourly = day["ecmwf_hourly_c"]
        gf_hourly = day["gfs_hourly_c"]
        obs_up_to_t = [v for h, v in obs_hourly.items() if h <= eval_hour]
        obs_at_t_c = obs_hourly.get(eval_hour, obs_up_to_t[-1])
        locked_min = settled_value_from_c(max(obs_up_to_t), unit)
        rem_hours = [h for h in range(eval_hour + 1, 24) if h in ec_hourly and h in gf_hourly]
        if rem_hours:
            spread_rem = abs(
                max(ec_hourly[h] for h in rem_hours) - max(gf_hourly[h] for h in rem_hours)
            ) / 2.0
        else:
            spread_rem = 0.0
        buckets = build_station_buckets(day["nwp_daily_max_c"], unit)
        true_idx = find_true_bucket_index(buckets, day["settled_max"], unit)
        base_items.append((day, buckets, locked_min, obs_at_t_c, spread_rem * spread_rem, true_idx))

    best_loss = float("inf")
    best_params = {"alpha": alphas[0], "c0": 0.25, "c1": 0.5, "c2": 1.0}

    for alpha in alphas:
        alpha_items = [
            (
                buckets,
                homleid_remaining_forecast_c(
                    day["nwp_mean_hourly_c"],
                    eval_hour=eval_hour,
                    obs_temp_c=obs_at_t_c,
                    alpha=alpha,
                )[0],
                locked_min,
                spread_sq,
                true_idx,
            )
            for day, buckets, locked_min, obs_at_t_c, spread_sq, true_idx in base_items
        ]
        for c0 in c0_grid:
            for c1 in c1_grid:
                for c2 in c2_grid:
                    c2_term = c2 * h_rem_frac
                    loss = 0.0
                    for buckets, rem_mean_c, locked_min, spread_sq, true_idx in alpha_items:
                        rem_sigma_c = math.sqrt(max(0.04, c0 + c1 * spread_sq + c2_term))
                        probs = compute_max_distribution_buckets(
                            buckets,
                            rem_mean_c=rem_mean_c,
                            rem_sigma_c=rem_sigma_c,
                            locked_min_settled=locked_min,
                            unit=unit,
                        )
                        loss += discrete_bucket_crps(probs, true_idx, unit)
                        if loss >= best_loss:
                            break
                    if loss < best_loss:
                        best_loss = loss
                        best_params = {"alpha": alpha, "c0": c0, "c1": c1, "c2": c2}
    return best_params


def run_purged_walk_forward_backtest(
    days: list[dict[str, Any]],
    *,
    station_code: str,
    unit: str,
    min_train_days: int = 90,
    refit_step_days: int = 30,
    purge_gap_days: int = 1,
    fixed_alpha: float | None = None,
) -> dict[str, Any]:
    """Strictly chronological Purged Walk-Forward out-of-sample evaluation (zero future leakage)."""
    ordered = sorted(days, key=lambda d: d["local_date"])
    if len(ordered) <= min_train_days + purge_gap_days + 5:
        raise ValueError(f"Insufficient days ({len(ordered)}) for Purged Walk-Forward")

    metrics_by_hour: dict[str, dict[str, Any]] = {}

    for eval_hour in EVAL_LOCAL_HOURS:
        accum: dict[str, dict[str, Any]] = {
            name: {"crps": [], "brier": [], "logloss": [], "ece_pairs": []}
            for name in ("baseline_0", "baseline_1", "candidate_2")
        }
        fitted_params_history: list[dict[str, Any]] = []

        cursor = min_train_days + purge_gap_days
        while cursor < len(ordered):
            train_end = cursor - purge_gap_days
            train_slice = ordered[:train_end]
            test_slice = ordered[cursor : min(len(ordered), cursor + refit_step_days)]

            # Verify strict chronological separation with purge gap
            assert train_slice[-1]["local_date"] < test_slice[0]["local_date"]

            # Estimate Baseline-0/1 historical residual std strictly from train_slice
            train_resids = [d["nwp_daily_max_c"] - d["obs_daily_max_c"] for d in train_slice]
            mean_resid = sum(train_resids) / len(train_resids)
            hist_std = max(
                0.6,
                math.sqrt(sum((r - mean_resid) ** 2 for r in train_resids) / len(train_resids)),
            )

            params = fit_emos_homleid_params(
                train_slice,
                eval_hour=eval_hour,
                unit=unit,
                fixed_alpha=fixed_alpha,
            )
            fitted_params_history.append(
                {
                    "train_end_date": train_slice[-1]["local_date"],
                    "test_start_date": test_slice[0]["local_date"],
                    "test_count": len(test_slice),
                    **params,
                }
            )

            for day in test_slice:
                buckets_grid = build_station_buckets(day["nwp_daily_max_c"], unit)
                spread_day = abs(day["ecmwf_daily_max_c"] - day["gfs_daily_max_c"]) / 2.0
                sigma_day = math.sqrt((hist_std ** 2) + (spread_day ** 2) + QUANTIZATION_VARIANCE_WHOLE_C)

                # Baseline-0: static daily prior (no truncation)
                b0 = integrate_discrete_buckets(day["nwp_daily_max_c"], sigma_day, buckets_grid)
                t_idx0 = find_true_bucket_index(b0, day["settled_max"], unit)

                # Baseline-1: Step-1 physical lower-bound hard truncation
                obs_up_to_t = [v for h, v in day["obs_hourly_c"].items() if h <= eval_hour]
                locked_min = settled_value_from_c(max(obs_up_to_t), unit)
                b1 = apply_observed_lower_bound_truncation(
                    b0,
                    locked_min_settled_value=locked_min,
                    unit=unit,
                )["buckets"]
                t_idx1 = find_true_bucket_index(b1, day["settled_max"], unit)

                # Candidate-2: Step-1 + Homleid decay + conditional EMOS
                b2, t_idx2 = _eval_candidate2_on_day(
                    day,
                    eval_hour=eval_hour,
                    unit=unit,
                    alpha=params["alpha"],
                    c0=params["c0"],
                    c1=params["c1"],
                    c2=params["c2"],
                )

                for name, probs, tidx in (
                    ("baseline_0", b0, t_idx0),
                    ("baseline_1", b1, t_idx1),
                    ("candidate_2", b2, t_idx2),
                ):
                    accum[name]["crps"].append(discrete_bucket_crps(probs, tidx, unit))
                    accum[name]["brier"].append(discrete_brier_score(probs, tidx))
                    accum[name]["logloss"].append(discrete_log_loss(probs, tidx))
                    for k, bk in enumerate(probs):
                        accum[name]["ece_pairs"].append(
                            (float(bk["probability"]), 1.0 if k == tidx else 0.0)
                        )

            cursor += refit_step_days

        hour_key = f"{eval_hour:02d}:00"
        summary_hour: dict[str, Any] = {
            "oos_days": len(accum["baseline_0"]["crps"]),
            "folds": len(fitted_params_history),
            "last_fitted_params": fitted_params_history[-1] if fitted_params_history else {},
        }
        for name in ("baseline_0", "baseline_1", "candidate_2"):
            n = len(accum[name]["crps"])
            summary_hour[name] = {
                "crps": round(sum(accum[name]["crps"]) / n, 5),
                "brier": round(sum(accum[name]["brier"]) / n, 5),
                "logloss": round(sum(accum[name]["logloss"]) / n, 5),
                "ece": round(compute_calibration_ece(accum[name]["ece_pairs"]), 5),
            }
        # Relative improvements Candidate-2 vs Baseline-1 (negative % means lower error = better)
        b1_c = summary_hour["baseline_1"]["crps"]
        b1_b = summary_hour["baseline_1"]["brier"]
        c2_c = summary_hour["candidate_2"]["crps"]
        c2_b = summary_hour["candidate_2"]["brier"]
        summary_hour["c2_vs_b1_crps_delta_pct"] = round(((c2_c - b1_c) / b1_c) * 100.0, 2) if b1_c else 0.0
        summary_hour["c2_vs_b1_brier_delta_pct"] = round(((c2_b - b1_b) / b1_b) * 100.0, 2) if b1_b else 0.0
        metrics_by_hour[hour_key] = summary_hour

    return {
        "station_code": station_code,
        "unit": unit,
        "total_valid_days": len(ordered),
        "date_range": [ordered[0]["local_date"], ordered[-1]["local_date"]],
        "min_train_days": min_train_days,
        "purge_gap_days": purge_gap_days,
        "metrics_by_hour": metrics_by_hour,
    }


def evaluate_go_no_go_decision(station_reports: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Enforce DoD 3.3 GO/NO-GO gate:
    - Afternoon (12:00 / 15:00 / 18:00): Candidate-2 CRPS & Brier materially better than Baseline-1 (>= 5% improvement)
    - Morning (09:00): no significant degradation (CRPS & Brier degradation <= +3%)
    """
    checks: list[dict[str, Any]] = []
    all_pass = True
    for stn, rep in station_reports.items():
        by_h = rep["metrics_by_hour"]
        for h in ("12:00", "15:00", "18:00"):
            d_crps = by_h[h]["c2_vs_b1_crps_delta_pct"]
            d_brier = by_h[h]["c2_vs_b1_brier_delta_pct"]
            ok = (d_crps <= -5.0) and (d_brier <= -5.0)
            if not ok:
                all_pass = False
            checks.append(
                {
                    "station": stn,
                    "hour": h,
                    "rule": "afternoon_improvement_ge_5pct",
                    "crps_delta_pct": d_crps,
                    "brier_delta_pct": d_brier,
                    "passed": ok,
                }
            )
        d09_crps = by_h["09:00"]["c2_vs_b1_crps_delta_pct"]
        d09_brier = by_h["09:00"]["c2_vs_b1_brier_delta_pct"]
        ok09 = (d09_crps <= 3.0) and (d09_brier <= 3.0)
        if not ok09:
            all_pass = False
        checks.append(
            {
                "station": stn,
                "hour": "09:00",
                "rule": "morning_no_degradation_le_3pct",
                "crps_delta_pct": d09_crps,
                "brier_delta_pct": d09_brier,
                "passed": ok09,
            }
        )
    return {
        "decision": "GO" if all_pass else "NO-GO",
        "checks": checks,
    }


def fetch_and_cache_station_hourly_dataset(
    station_code: str,
    *,
    start_date: str,
    end_date: str,
    cache_dir: Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Fetch & cache cross-season routine METAR (IEM ASOS report_type=3) + explicit Open-Meteo hourly NWP."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{station_code}_{start_date}_{end_date}_hourly.json"
    if cache_file.exists():
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
        # Convert string hour keys back to int
        for d in cached["days"]:
            for k in ("obs_hourly_c", "ecmwf_hourly_c", "gfs_hourly_c", "nwp_mean_hourly_c"):
                d[k] = {int(h): float(v) for h, v in d[k].items()}
        return cached["days"], cached["stats"]

    meta = STATION_META[station_code]
    tz = ZoneInfo(meta["tz_name"])
    y1, m1, d1 = map(int, start_date.split("-"))
    y2, m2, d2 = map(int, end_date.split("-"))
    end_dt_plus1 = datetime(y2, m2, d2, tzinfo=timezone.utc) + timedelta(days=2)

    with httpx.Client(
        timeout=30.0,
        headers={"User-Agent": "AARS-Research-Backtest/1.0"},
    ) as client:
        # 1. Fetch routine METAR from IEM ASOS (report_type=3 excludes SPECI)
        iem_text = ""
        for attempt in range(4):
            try:
                resp = client.get(
                    IEM_ASOS_URL,
                    params={
                        "station": station_code,
                        "data": "tmpc",
                        "year1": y1,
                        "month1": m1,
                        "day1": d1,
                        "year2": end_dt_plus1.year,
                        "month2": end_dt_plus1.month,
                        "day2": end_dt_plus1.day,
                        "tz": "Etc/UTC",
                        "format": "onlycomma",
                        "latlon": "no",
                        "elev": "no",
                        "missing": "M",
                        "trace": "T",
                        "direct": "no",
                        "report_type": "3",
                    },
                )
                if resp.status_code == 200 and "station,valid" in resp.text[:80]:
                    iem_text = resp.text
                    break
            except Exception:
                pass
            time.sleep(3 * (attempt + 1))
        if not iem_text:
            raise RuntimeError(f"Failed to fetch IEM ASOS routine METAR for {station_code}")

        # 2. Fetch explicit hourly historical NWP (ecmwf_ifs025 + gfs_seamless, NO best_match)
        om_hourly: dict[str, Any] = {}
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                om_resp = client.get(
                    OPEN_METEO_HIST_URL,
                    params={
                        "latitude": meta["lat"],
                        "longitude": meta["lon"],
                        "start_date": start_date,
                        "end_date": end_date,
                        "hourly": "temperature_2m",
                        "models": "ecmwf_ifs025,gfs_seamless",
                        "timezone": meta["tz_name"],
                    },
                )
                om_resp.raise_for_status()
                om_hourly = om_resp.json().get("hourly") or {}
                break
            except Exception as exc:
                last_err = exc
                time.sleep(3 * (attempt + 1))
        if not om_hourly:
            raise RuntimeError(f"Failed to fetch Open-Meteo historical hourly NWP for {station_code}: {last_err}")

    # Aggregate IEM routine METAR to local date + local hour (keep max within each local hour)
    obs_by_day: dict[str, dict[int, float]] = {}
    reader = csv.DictReader(io.StringIO(iem_text))
    for row in reader:
        raw_t = (row.get("tmpc") or "").strip()
        raw_v = (row.get("valid") or "").strip()
        if not raw_t or raw_t in {"M", "null"} or not raw_v:
            continue
        try:
            temp_c = float(raw_t)
            dt_utc = datetime.strptime(raw_v, "%Y-%m-%d %H:%M").replace(tzinfo=timezone.utc)
        except ValueError:
            continue
        dt_loc = dt_utc.astimezone(tz)
        dstr = dt_loc.date().isoformat()
        if dstr < start_date or dstr > end_date:
            continue
        h = dt_loc.hour
        day_map = obs_by_day.setdefault(dstr, {})
        if h not in day_map or temp_c > day_map[h]:
            day_map[h] = temp_c

    # Group Open-Meteo explicit hourly forecasts by local date
    times = om_hourly.get("time") or []
    ec_vals = om_hourly.get("temperature_2m_ecmwf_ifs025") or []
    gf_vals = om_hourly.get("temperature_2m_gfs_seamless") or []
    ec_by_day: dict[str, dict[int, float]] = {}
    gf_by_day: dict[str, dict[int, float]] = {}
    for i, ts in enumerate(times):
        dstr, hm = ts.split("T")
        h = int(hm.split(":")[0])
        if i < len(ec_vals) and ec_vals[i] is not None:
            ec_by_day.setdefault(dstr, {})[h] = float(ec_vals[i])
        if i < len(gf_vals) and gf_vals[i] is not None:
            gf_by_day.setdefault(dstr, {})[h] = float(gf_vals[i])

    valid_days: list[dict[str, Any]] = []
    skipped_incomplete = 0
    for dstr in sorted(set(obs_by_day.keys()) & set(ec_by_day.keys()) & set(gf_by_day.keys())):
        o_map = obs_by_day[dstr]
        e_map = ec_by_day[dstr]
        g_map = gf_by_day[dstr]
        peak_obs = sum(1 for h in range(11, 18) if h in o_map)
        has_eval_hours = all(any(h <= eh for h in o_map) for eh in EVAL_LOCAL_HOURS)
        if len(o_map) < 18 or peak_obs < 5 or len(e_map) < 20 or len(g_map) < 20 or not has_eval_hours:
            skipped_incomplete += 1
            continue
        common_h = sorted(set(e_map.keys()) & set(g_map.keys()))
        mean_map = {h: (e_map[h] + g_map[h]) / 2.0 for h in common_h}
        obs_max_c = max(o_map.values())
        ec_max_c = max(e_map.values())
        gf_max_c = max(g_map.values())
        valid_days.append(
            {
                "local_date": dstr,
                "obs_hourly_c": o_map,
                "ecmwf_hourly_c": e_map,
                "gfs_hourly_c": g_map,
                "nwp_mean_hourly_c": mean_map,
                "obs_daily_max_c": obs_max_c,
                "settled_max": settled_value_from_c(obs_max_c, meta["unit"]),
                "ecmwf_daily_max_c": ec_max_c,
                "gfs_daily_max_c": gf_max_c,
                "nwp_daily_max_c": (ec_max_c + gf_max_c) / 2.0,
            }
        )

    stats = {
        "station_code": station_code,
        "requested_range": [start_date, end_date],
        "valid_days": len(valid_days),
        "skipped_incomplete_days": skipped_incomplete,
        "best_match_used": False,
        "explicit_models": ["ecmwf_ifs025", "gfs_seamless"],
        "obs_source": "IEM ASOS report_type=3 (routine METAR only, SPECI excluded)",
    }
    cache_file.write_text(json.dumps({"stats": stats, "days": valid_days}), encoding="utf-8")
    return valid_days, stats
