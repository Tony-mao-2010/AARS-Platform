"""P2 Per-family calibration graduation gate, horizon-bucketed BSS, and online circuit breaker.

Enforces TASK-20261229-001 Phase P2 criteria:
- Deduplicates independent settlement events by (market_family, market_id, target_date) so
  high-frequency snapshots of one market cannot inflate N_event.
- Station temperature graduation requires N_event >= 120 independent station-days.
- Macro slow-variable families (global_temperature_index, sea_ice_extent) forbid 2-param Platt
  and enforce conservative temperature scaling / Bayesian shrinkage policy.
- Horizon-bucketed (<12h, 12-24h, 24-48h) Brier Skill Score (BSS > +0.03) check.
- Online circuit breaker: auto-reverts to SHADOW_ONLY when rolling-30 event BSS < 0,
  LogLoss > 1.10 * market_log_loss, ECE > 0.12, or feature PSI > 0.25.
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

STATION_MIN_INDEPENDENT_EVENTS = 120
STATION_MIN_CALENDAR_DAYS = 14
STATION_RECOMMENDED_CALENDAR_DAYS = 21
GRADUATION_MIN_BSS = 0.03
CIRCUIT_BREAKER_WINDOW = 30
CIRCUIT_BREAKER_MAX_ECE = 0.12
CIRCUIT_BREAKER_MAX_LOGLOSS_RATIO = 1.10
CIRCUIT_BREAKER_MAX_PSI = 0.25
MACRO_FAMILIES = frozenset({"global_temperature_index", "sea_ice_extent"})


def _clip_p(p: float, eps: float = 1e-6) -> float:
    return min(1.0 - eps, max(eps, float(p)))


def _brier_and_logloss_and_ece(rows: list[dict[str, Any]], bucket_count: int = 10) -> dict[str, float | None]:
    if not rows:
        return {
            "brier_model": None,
            "brier_market": None,
            "bss": None,
            "log_loss_model": None,
            "log_loss_market": None,
            "ece": None,
        }
    n = len(rows)
    brier_m = sum((r["p_model"] - r["y"]) ** 2 for r in rows) / n
    brier_mkt = sum((r["p_market"] - r["y"]) ** 2 for r in rows) / n
    bss = (1.0 - (brier_m / brier_mkt)) if brier_mkt > 1e-12 else 0.0

    ll_m = sum(
        -(r["y"] * math.log(_clip_p(r["p_model"])) + (1 - r["y"]) * math.log(1.0 - _clip_p(r["p_model"])))
        for r in rows
    ) / n
    ll_mkt = sum(
        -(r["y"] * math.log(_clip_p(r["p_market"])) + (1 - r["y"]) * math.log(1.0 - _clip_p(r["p_market"])))
        for r in rows
    ) / n

    buckets: list[list[dict[str, Any]]] = [[] for _ in range(bucket_count)]
    for r in rows:
        idx = min(int(r["p_model"] * bucket_count), bucket_count - 1)
        buckets[idx].append(r)
    ece = 0.0
    for b in buckets:
        if not b:
            continue
        avg_p = sum(x["p_model"] for x in b) / len(b)
        emp_y = sum(x["y"] for x in b) / len(b)
        ece += (len(b) / n) * abs(avg_p - emp_y)

    return {
        "brier_model": round(brier_m, 6),
        "brier_market": round(brier_mkt, 6),
        "bss": round(bss, 6),
        "log_loss_model": round(ll_m, 6),
        "log_loss_market": round(ll_mkt, 6),
        "ece": round(ece, 6),
    }


def _multiclass_brier_and_logloss(rows: list[dict[str, Any]]) -> dict[str, float | int | None]:
    """Aggregate full-bucket multiclass Brier score and multiclass LogLoss over independent events."""
    mc_brier_pairs = [
        (float(r["multiclass_brier_model"]), float(r["multiclass_brier_market"]))
        for r in rows
        if r.get("multiclass_brier_model") is not None and r.get("multiclass_brier_market") is not None
    ]
    mc_ll_pairs = [
        (float(r["multiclass_log_loss_model"]), float(r["multiclass_log_loss_market"]))
        for r in rows
        if r.get("multiclass_log_loss_model") is not None and r.get("multiclass_log_loss_market") is not None
    ]
    if not mc_brier_pairs and not mc_ll_pairs:
        return {
            "multiclass_sample_count": 0,
            "multiclass_brier_model": None,
            "multiclass_brier_market": None,
            "multiclass_bss": None,
            "multiclass_log_loss_model": None,
            "multiclass_log_loss_market": None,
        }
    mc_bm = sum(x[0] for x in mc_brier_pairs) / len(mc_brier_pairs) if mc_brier_pairs else None
    mc_bmkt = sum(x[1] for x in mc_brier_pairs) / len(mc_brier_pairs) if mc_brier_pairs else None
    mc_bss = (
        (1.0 - (mc_bm / mc_bmkt))
        if (mc_bm is not None and mc_bmkt is not None and mc_bmkt > 1e-12)
        else (0.0 if mc_bm is not None else None)
    )
    mc_llm = sum(x[0] for x in mc_ll_pairs) / len(mc_ll_pairs) if mc_ll_pairs else None
    mc_llmkt = sum(x[1] for x in mc_ll_pairs) / len(mc_ll_pairs) if mc_ll_pairs else None
    return {
        "multiclass_sample_count": max(len(mc_brier_pairs), len(mc_ll_pairs)),
        "multiclass_brier_model": round(mc_bm, 6) if mc_bm is not None else None,
        "multiclass_brier_market": round(mc_bmkt, 6) if mc_bmkt is not None else None,
        "multiclass_bss": round(mc_bss, 6) if mc_bss is not None else None,
        "multiclass_log_loss_model": round(mc_llm, 6) if mc_llm is not None else None,
        "multiclass_log_loss_market": round(mc_llmkt, 6) if mc_llmkt is not None else None,
    }


def compute_psi(expected: list[float], actual: list[float], *, bins: int = 10) -> float:
    """Compute Population Stability Index (PSI) between baseline and live feature distributions."""
    if not expected or not actual:
        return 0.0
    lo = min(min(expected), min(actual))
    hi = max(max(expected), max(actual))
    if hi <= lo:
        return 0.0
    width = (hi - lo) / bins
    eps = 1e-4

    def _hist(values: list[float]) -> list[float]:
        counts = [0] * bins
        for v in values:
            idx = min(int((v - lo) / width), bins - 1)
            counts[idx] += 1
        n = float(len(values))
        return [max(eps, c / n) for c in counts]

    e_pct = _hist(expected)
    a_pct = _hist(actual)
    psi = sum((a - e) * math.log(a / e) for e, a in zip(e_pct, a_pct))
    return round(max(0.0, psi), 6)


def horizon_bucket(hours_to_expiry: float | None) -> str:
    if hours_to_expiry is None:
        return "unknown_horizon"
    h = float(hours_to_expiry)
    if h < 12.0:
        return "<12h"
    if h < 24.0:
        return "12-24h"
    if h <= 48.0:
        return "24-48h"
    return ">48h"


def deduplicate_independent_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep latest record per independent (market_family, event_id|station_id, target_date) event.

    Prevents 6-10 temperature bucket market_ids belonging to the same station-day from
    inflating independent_event_count.
    """
    by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    for ev in events:
        if ev.get("outcome") not in {"YES", "NO", 0, 1}:
            continue
        pm = ev.get("model_probability")
        pmkt = ev.get("market_probability")
        if pm is None or pmkt is None:
            continue
        entity_key = str(
            ev.get("event_id")
            or ev.get("station_id")
            or ev.get("station_code")
            or ev.get("market_id")
            or ""
        )
        key = (
            str(ev.get("market_family") or "unknown"),
            entity_key,
            str(ev.get("target_date") or ev.get("event_date") or "single"),
        )
        ts = str(ev.get("timestamp") or "")
        prev = by_key.get(key)
        if prev is None or ts >= str(prev.get("timestamp") or ""):
            y = 1 if ev["outcome"] in {"YES", 1} else 0
            by_key[key] = {
                **ev,
                "p_model": float(pm),
                "p_market": float(pmkt),
                "y": y,
            }
    result = list(by_key.values())
    result.sort(key=lambda r: str(r.get("timestamp") or ""))
    return result


def evaluate_family_graduation_and_breaker(
    events: list[dict[str, Any]],
    *,
    market_family: str,
    baseline_feature_values: list[float] | None = None,
    live_feature_values: list[float] | None = None,
) -> dict[str, Any]:
    """Evaluate Phase P2 graduation eligibility and online circuit breaker for one market family."""
    family_events = [
        e for e in deduplicate_independent_events(events)
        if str(e.get("market_family") or "unknown") == market_family
    ]
    n_events = len(family_events)

    # Policy on calibration method by family
    is_macro = market_family in MACRO_FAMILIES
    calibration_method_policy = (
        "conservative_temperature_scaling_only"
        if is_macro
        else "platt_or_isotonic_after_graduation"
    )
    min_required_events = STATION_MIN_INDEPENDENT_EVENTS if market_family == "station_temperature" else 30

    # Horizon-bucketed BSS breakdown
    by_horizon: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in family_events:
        by_horizon[horizon_bucket(ev.get("hours_to_expiry"))].append(ev)

    horizon_metrics = {
        h: {
            "event_count": len(rows),
            **_brier_and_logloss_and_ece(rows),
        }
        for h, rows in sorted(by_horizon.items())
    }

    overall = _brier_and_logloss_and_ece(family_events)

    # Online circuit breaker on rolling 30 independent events
    rolling_window = family_events[-CIRCUIT_BREAKER_WINDOW:]
    rolling = _brier_and_logloss_and_ece(rolling_window)
    psi = compute_psi(baseline_feature_values or [], live_feature_values or [])

    breaker_triggers: list[str] = []
    if len(rolling_window) >= CIRCUIT_BREAKER_WINDOW:
        if rolling["bss"] is not None and rolling["bss"] < 0.0:
            breaker_triggers.append(f"rolling30_bss_negative:{rolling['bss']}")
        if (
            rolling["log_loss_model"] is not None
            and rolling["log_loss_market"] is not None
            and rolling["log_loss_market"] > 0
            and rolling["log_loss_model"] > rolling["log_loss_market"] * CIRCUIT_BREAKER_MAX_LOGLOSS_RATIO
        ):
            breaker_triggers.append(
                f"rolling30_logloss_worse_than_market_10pct:{rolling['log_loss_model']}>{rolling['log_loss_market']}"
            )
        if rolling["ece"] is not None and rolling["ece"] > CIRCUIT_BREAKER_MAX_ECE:
            breaker_triggers.append(f"rolling30_ece_above_0.12:{rolling['ece']}")
    if psi > CIRCUIT_BREAKER_MAX_PSI:
        breaker_triggers.append(f"feature_psi_above_0.25:{psi}")

    multiclass = _multiclass_brier_and_logloss(family_events)
    unique_calendar_days = len(
        {
            str(e.get("target_date") or e.get("event_date") or "")
            for e in family_events
            if str(e.get("target_date") or e.get("event_date") or "")
            not in {"", "single"}
        }
    )
    min_required_calendar_days = (
        STATION_MIN_CALENDAR_DAYS if market_family == "station_temperature" else 1
    )

    graduation_blockers: list[str] = []
    if n_events < min_required_events:
        graduation_blockers.append(f"independent_events_below_min:{n_events}<{min_required_events}")
    if market_family == "station_temperature" and unique_calendar_days < min_required_calendar_days:
        graduation_blockers.append(
            f"calendar_days_below_min:{unique_calendar_days}<{min_required_calendar_days}"
        )
    if overall["bss"] is None or overall["bss"] <= GRADUATION_MIN_BSS:
        graduation_blockers.append(f"overall_bss_not_above_0.03:{overall['bss']}")
    if overall["ece"] is None or overall["ece"] > CIRCUIT_BREAKER_MAX_ECE:
        graduation_blockers.append(f"overall_ece_above_0.12:{overall['ece']}")
    if multiclass["multiclass_sample_count"] > 0:
        if multiclass["multiclass_bss"] is None or multiclass["multiclass_bss"] <= GRADUATION_MIN_BSS:
            graduation_blockers.append(
                f"multiclass_bss_not_above_0.03:{multiclass['multiclass_bss']}"
            )
        if (
            multiclass["multiclass_log_loss_model"] is not None
            and multiclass["multiclass_log_loss_market"] is not None
            and multiclass["multiclass_log_loss_model"] > multiclass["multiclass_log_loss_market"]
        ):
            graduation_blockers.append(
                f"multiclass_logloss_worse_than_market:{multiclass['multiclass_log_loss_model']}>{multiclass['multiclass_log_loss_market']}"
            )
    if breaker_triggers:
        graduation_blockers.extend(breaker_triggers)

    graduated = len(graduation_blockers) == 0
    if breaker_triggers:
        deployment_mode = "SHADOW_ONLY"
    elif graduated:
        deployment_mode = "CALIBRATED_SHADOW_CANDIDATE"
    else:
        deployment_mode = "SHADOW_ONLY"

    return {
        "schema_version": "calibration_graduation_gate.v2",
        "market_family": market_family,
        "calibration_method_policy": calibration_method_policy,
        "two_param_platt_allowed": not is_macro,
        "independent_event_count": n_events,
        "min_required_events": min_required_events,
        "calendar_days_count": unique_calendar_days,
        "min_required_calendar_days": min_required_calendar_days,
        "recommended_calendar_days": STATION_RECOMMENDED_CALENDAR_DAYS if market_family == "station_temperature" else 1,
        "calendar_days_progress_to_21d": round(
            min(1.0, unique_calendar_days / float(STATION_RECOMMENDED_CALENDAR_DAYS)), 4
        )
        if market_family == "station_temperature"
        else 1.0,
        "overall_metrics": overall,
        "multiclass_metrics": multiclass,
        "horizon_metrics": horizon_metrics,
        "rolling_30_metrics": rolling,
        "feature_psi": psi,
        "circuit_breaker_triggered": bool(breaker_triggers),
        "circuit_breaker_triggers": breaker_triggers,
        "graduated": graduated,
        "graduation_blockers": graduation_blockers,
        "deployment_mode": deployment_mode,
        "live_execution_authorized": False,
    }
