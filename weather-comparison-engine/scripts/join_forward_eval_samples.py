"""Zero-Leakage Forward Evaluation Joiner (20-Station Live Loop -> training_samples.jsonl).

Joins strictly pre-settlement forecast + Polymarket Gamma bucket price snapshots from
`forward_forecast_ledger.jsonl` with settled `VERIFIED_LABEL` outcomes from
`multisite_reconciliation_report.json`, and idempotently appends 1 unbiased independent
event per (station_code, target_date) into `training_samples.jsonl`.

Safety & statistical guarantees (TASK-20270101-001 hardened):
1. Zero look-ahead leakage: rejects any ledger snapshot captured at or after
   `target_date + 1 day 00:00` in the station's local timezone.
2. Verified-oracle & audit-passed only: skips any day whose `label_status != "VERIFIED_LABEL"`,
   `eligible_for_training is not True`, or station tagged `oracle_audit_status == "ORACLE_AUDIT_PENDING"`.
3. Dual primary metrics: computes both ex-ante market-favorite binary contract (`argmax market_prices`)
   AND full-bucket multiclass Brier Score + multiclass LogLoss for `calibration_graduation_gate.py`.
4. Dual-timepoint forward slicing: matches and records both `12:00` (`08:00-13:30` local) and
   `15:00` (`13:30-17:00` local) pre-settlement snapshots (including Baseline-1 vs Candidate-2 Shadow
   comparison) while emitting strictly 1 primary row per `(station_code, target_date)` to `N_event`.
5. 100% idempotent: re-running never appends duplicate `(station_code, target_date)` rows.
"""
from __future__ import annotations

import argparse
import json
import math
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

from weather_comparison_engine.probability.station_bucket_engine import (
    parse_polymarket_bucket_spec,
)
from weather_comparison_engine.validation.calibration_graduation_gate import (
    evaluate_family_graduation_and_breaker,
)

DEFAULT_PLATFORM_ROOT = Path("/home/antigravity/bujjikojinki-Tony/AARS-Platform")
DEFAULT_ORACLE_SPEC_PATH = Path(__file__).resolve().parents[2] / "weather-rules-research" / "config" / "station_oracle_spec.yaml"


def _clip_p(p: float, eps: float = 1e-6) -> float:
    return min(1.0 - eps, max(eps, float(p)))


def _normalize_bucket_label(label: str) -> str:
    """Normalize Polymarket & model bucket labels for canonical matching."""
    s = str(label or "").strip().lower()
    s = s.replace("°", "").replace(" ", "")
    s = re.sub(r"^(-?\d+[cf])orbelow$", r"<=\1", s)
    s = re.sub(r"^(-?\d+[cf])orlower$", r"<=\1", s)
    s = re.sub(r"^(-?\d+[cf])orhigher$", r">=\1", s)
    s = re.sub(r"^(-?\d+[cf])orabove$", r">=\1", s)
    s = re.sub(r"^(-?\d+)[cf]to(-?\d+)([cf])$", r"\1-\2\3", s)
    return s


def _parse_utc_iso(ts: str) -> datetime | None:
    if not ts:
        return None
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def _settlement_cutoff_utc(target_date: str, tz_name: str) -> datetime:
    y, m, d = map(int, target_date.split("-"))
    tz = ZoneInfo(tz_name)
    next_day_midnight = datetime(y, m, d, 0, 0, tzinfo=tz) + timedelta(days=1)
    return next_day_midnight.astimezone(timezone.utc)


def _load_specs_by_code(spec_path: Path = DEFAULT_ORACLE_SPEC_PATH) -> dict[str, dict[str, Any]]:
    if not spec_path.exists():
        return {}
    raw = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    out: dict[str, dict[str, Any]] = {}
    for code, cfg in (raw.get("stations") or {}).items():
        if isinstance(cfg, dict):
            out[str(code).upper()] = dict(cfg)
    return out


def _model_prob_for_gamma_label(
    buckets: list[dict[str, Any]],
    gamma_label: str,
    *,
    unit: str,
    bucket_mapping: str,
) -> float | None:
    """Map a Polymarket Gamma bucket label to its corresponding model probability."""
    target_norm = _normalize_bucket_label(gamma_label)
    for b in buckets:
        if _normalize_bucket_label(str(b.get("label") or "")) == target_norm:
            return round(float(b.get("probability", 0.0)), 6)

    try:
        spec = parse_polymarket_bucket_spec(gamma_label, bucket_mapping=bucket_mapping)
    except Exception:
        return None

    is_f = unit == "fahrenheit" or ("lower_f" in spec or "upper_f" in spec)
    lo_key = "lower_f" if is_f else "lower_c"
    hi_key = "upper_f" if is_f else "upper_c"
    t_lo = spec.get(lo_key)
    t_hi = spec.get(hi_key)

    matched_prob = 0.0
    found_any = False
    for b in buckets:
        b_lo = b.get(lo_key)
        b_hi = b.get(hi_key)
        if b_lo == t_lo and b_hi == t_hi:
            return round(float(b.get("probability", 0.0)), 6)
        if t_lo is None and t_hi is not None and b_hi is not None and float(b_hi) <= float(t_hi) + 1e-6:
            matched_prob += float(b.get("probability", 0.0))
            found_any = True
        elif t_hi is None and t_lo is not None and b_lo is not None and float(b_lo) >= float(t_lo) - 1e-6:
            matched_prob += float(b.get("probability", 0.0))
            found_any = True
    if found_any:
        return round(min(1.0, max(0.0, matched_prob)), 6)
    return 0.0


def _score_snapshot_multiclass(
    buckets: list[dict[str, Any]],
    market_prices: dict[str, float],
    winning_label: str,
    *,
    unit: str,
    bucket_mapping: str,
) -> dict[str, float]:
    """Compute full-bucket multiclass Brier score and multiclass LogLoss (winning bucket -log p_win)."""
    win_norm = _normalize_bucket_label(winning_label)
    mc_brier_mkt = 0.0
    mc_brier_mod = 0.0
    p_win_mkt = 0.0
    p_win_mod = 0.0
    for lbl, mp in market_prices.items():
        is_win = _normalize_bucket_label(lbl) == win_norm
        yk = 1.0 if is_win else 0.0
        mod_p = _model_prob_for_gamma_label(
            buckets,
            lbl,
            unit=unit,
            bucket_mapping=bucket_mapping,
        )
        mod_val = mod_p if mod_p is not None else 0.0
        mc_brier_mkt += (mp - yk) ** 2
        mc_brier_mod += (mod_val - yk) ** 2
        if is_win:
            p_win_mkt = mp
            p_win_mod = mod_val

    # If winning_label wasn't in market_prices keys, still evaluate model prob for winning_label
    if p_win_mod == 0.0:
        fallback_mod = _model_prob_for_gamma_label(
            buckets,
            winning_label,
            unit=unit,
            bucket_mapping=bucket_mapping,
        )
        if fallback_mod is not None:
            p_win_mod = fallback_mod

    return {
        "multiclass_brier_model": round(mc_brier_mod, 6),
        "multiclass_brier_market": round(mc_brier_mkt, 6),
        "multiclass_log_loss_model": round(-math.log(_clip_p(p_win_mod)), 6),
        "multiclass_log_loss_market": round(-math.log(_clip_p(p_win_mkt)), 6),
    }


def _filter_pre_settlement_valid(
    candidates: list[dict[str, Any]],
    *,
    target_date: str,
    tz_name: str,
) -> tuple[list[tuple[datetime, dict[str, Any]]], int]:
    """Filter strictly pre-settlement snapshots and count blocked post-settlement leaks."""
    cutoff_utc = _settlement_cutoff_utc(target_date, tz_name)
    valid: list[tuple[datetime, dict[str, Any]]] = []
    leakage_blocked = 0
    for rec in candidates:
        cap_dt = _parse_utc_iso(str(rec.get("captured_at_utc") or ""))
        if cap_dt is None:
            continue
        if cap_dt >= cutoff_utc:
            leakage_blocked += 1
            continue
        if not isinstance(rec.get("market_prices"), dict) or not rec["market_prices"]:
            continue
        if not isinstance(rec.get("buckets"), list) or not rec["buckets"]:
            continue
        valid.append((cap_dt, rec))
    return valid, leakage_blocked


def _select_dual_timepoint_slices(
    valid: list[tuple[datetime, dict[str, Any]]],
    *,
    target_date: str,
    tz_name: str,
) -> dict[str, dict[str, Any] | None]:
    """Select closest pre-settlement snapshots for 12:00 (08:00-13:30) and 15:00 (13:30-17:00) local."""
    tz = ZoneInfo(tz_name)
    y, m, d = map(int, target_date.split("-"))
    target_12 = datetime(y, m, d, 12, 0, tzinfo=tz).astimezone(timezone.utc)
    target_15 = datetime(y, m, d, 15, 0, tzinfo=tz).astimezone(timezone.utc)

    cands_12: list[tuple[float, dict[str, Any]]] = []
    cands_15: list[tuple[float, dict[str, Any]]] = []
    for cap_dt, rec in valid:
        loc = cap_dt.astimezone(tz)
        if loc.date().isoformat() != target_date:
            continue
        minutes_of_day = loc.hour * 60 + loc.minute
        if 8 * 60 <= minutes_of_day < 13 * 60 + 30:
            cands_12.append((abs((cap_dt - target_12).total_seconds()), rec))
        elif 13 * 60 + 30 <= minutes_of_day <= 17 * 60:
            cands_15.append((abs((cap_dt - target_15).total_seconds()), rec))

    cands_12.sort(key=lambda x: x[0])
    cands_15.sort(key=lambda x: x[0])
    return {
        "slice_12h": cands_12[0][1] if cands_12 else None,
        "slice_15h": cands_15[0][1] if cands_15 else None,
    }


MIN_HOURS_BEFORE_SETTLEMENT_FOR_FALLBACK = 2.0


def _select_best_pre_settlement_snapshot(
    candidates: list[dict[str, Any]],
    *,
    target_date: str,
    tz_name: str,
    min_fallback_hours_before_settlement: float = MIN_HOURS_BEFORE_SETTLEMENT_FOR_FALLBACK,
) -> tuple[dict[str, Any] | None, dict[str, dict[str, Any] | None], int, int]:
    """Return (primary_snapshot, dual_slices, leakage_blocked_count, near_close_skipped_count)."""
    valid, leakage_blocked = _filter_pre_settlement_valid(
        candidates,
        target_date=target_date,
        tz_name=tz_name,
    )
    if not valid:
        return None, {"slice_12h": None, "slice_15h": None}, leakage_blocked, 0

    dual_slices = _select_dual_timepoint_slices(valid, target_date=target_date, tz_name=tz_name)
    # Primary event snapshot: prefer 12:00 slice, then 15:00 slice, else latest tradable pre-settlement (>=2h before close)
    if dual_slices["slice_12h"] is not None:
        return dual_slices["slice_12h"], dual_slices, leakage_blocked, 0
    if dual_slices["slice_15h"] is not None:
        return dual_slices["slice_15h"], dual_slices, leakage_blocked, 0

    cutoff_utc = _settlement_cutoff_utc(target_date, tz_name)
    min_gap_sec = max(0.0, float(min_fallback_hours_before_settlement)) * 3600.0
    tradable = [(dt, rec) for dt, rec in valid if (cutoff_utc - dt).total_seconds() >= min_gap_sec]
    if not tradable:
        return None, dual_slices, leakage_blocked, 1

    tradable.sort(key=lambda x: x[0], reverse=True)
    return tradable[0][1], dual_slices, leakage_blocked, 0


def _summarize_slice(
    snap: dict[str, Any] | None,
    winning_label: str,
    *,
    unit: str,
    bucket_mapping: str,
) -> dict[str, Any] | None:
    if snap is None:
        return None
    market_prices = {
        str(k): float(v)
        for k, v in (snap.get("market_prices") or {}).items()
        if v is not None and 0.0 <= float(v) <= 1.0
    }
    if not market_prices:
        return None
    b1_scores = _score_snapshot_multiclass(
        snap.get("buckets") or [],
        market_prices,
        winning_label,
        unit=unit,
        bucket_mapping=bucket_mapping,
    )
    out: dict[str, Any] = {
        "captured_at_utc": str(snap.get("captured_at_utc")),
        "truncation_applied": bool(snap.get("truncation_applied", False)),
        "step2_gate_applied": bool(snap.get("step2_gate_applied", False)),
        "step2_fallback_reason": snap.get("step2_fallback_reason"),
        "mos_prior_applied": bool(snap.get("mos_prior_applied", False)),
        "taf_mean_fusion_applied": bool(snap.get("taf_mean_fusion_applied", False)),
        "baseline_1": b1_scores,
    }
    c2_buckets = snap.get("candidate_2_shadow_probs")
    if isinstance(c2_buckets, list) and c2_buckets:
        out["candidate_2_shadow"] = _score_snapshot_multiclass(
            c2_buckets,
            market_prices,
            winning_label,
            unit=unit,
            bucket_mapping=bucket_mapping,
        )
    c3_buckets = snap.get("candidate_3_mos_taf_shadow_probs")
    if isinstance(c3_buckets, list) and c3_buckets:
        out["candidate_3_mos_taf_shadow"] = _score_snapshot_multiclass(
            c3_buckets,
            market_prices,
            winning_label,
            unit=unit,
            bucket_mapping=bucket_mapping,
        )
    return out


def join_forward_eval_samples(
    platform_root: Path,
    *,
    oracle_spec_path: Path = DEFAULT_ORACLE_SPEC_PATH,
    now_utc: datetime | None = None,
) -> dict[str, Any]:
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    comp_dir = platform_root / "weather-comparison-engine" / "data" / "outputs"
    rules_dir = platform_root / "weather-rules-research" / "data" / "outputs"
    ledger_path = comp_dir / "forward_forecast_ledger.jsonl"
    reconcile_path = rules_dir / "multisite_reconciliation_report.json"
    forward_eval_path = comp_dir / "forward_eval_samples.jsonl"
    training_path = comp_dir / "training_samples.jsonl"
    status_path = comp_dir / "forward_eval_join_status.json"

    specs_by_code = _load_specs_by_code(oracle_spec_path)

    ledger_by_key: dict[tuple[str, str], list[dict[str, Any]]] = {}
    if ledger_path.exists():
        for line in ledger_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            code = str(rec.get("station_code") or "").upper()
            td = str(rec.get("target_date") or "")
            if code and td:
                ledger_by_key.setdefault((code, td), []).append(rec)

    existing_rows: list[dict[str, Any]] = []
    existing_station_dates: set[tuple[str, str]] = set()
    for src_path in (forward_eval_path, training_path):
        if not src_path.exists():
            continue
        for line in src_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            sc = str(row.get("station_code") or row.get("station_id") or "").upper()
            td = str(row.get("target_date") or row.get("event_date") or "")
            if sc and td:
                if (sc, td) in existing_station_dates:
                    continue
                existing_station_dates.add((sc, td))
            existing_rows.append(row)

    reconcile_data = json.loads(reconcile_path.read_text(encoding="utf-8")) if reconcile_path.exists() else {}
    stations_map = reconcile_data.get("stations") or {}

    verified_labels_seen = 0
    skipped_unverified = 0
    skipped_oracle_audit_pending = 0
    already_joined = 0
    skipped_no_ledger = 0
    skipped_near_close_locked = 0
    leakage_blocked_total = 0
    new_samples: list[dict[str, Any]] = []

    for code, stn_block in stations_map.items():
        code_u = str(code).upper()
        spec = specs_by_code.get(code_u) or {}
        if str(spec.get("oracle_audit_status") or "").upper() == "ORACLE_AUDIT_PENDING":
            skipped_oracle_audit_pending += len(stn_block.get("reconciled_days") or [])
            continue

        tz_name = str(stn_block.get("tz_name") or spec.get("tz_name") or "UTC")
        unit = str(stn_block.get("unit") or spec.get("unit") or "celsius")
        bucket_mapping = str(spec.get("bucket_mapping") or "half_int_round")

        for day in stn_block.get("reconciled_days") or []:
            if not isinstance(day, dict):
                continue
            if day.get("label_status") != "VERIFIED_LABEL" or not day.get("eligible_for_training"):
                skipped_unverified += 1
                continue
            verified_labels_seen += 1
            td = str(day.get("local_date") or "")
            if not td:
                continue
            if (code_u, td) in existing_station_dates:
                already_joined += 1
                continue

            candidates = ledger_by_key.get((code_u, td)) or []
            snap, dual_slices, blocked, near_close_skip = _select_best_pre_settlement_snapshot(
                candidates,
                target_date=td,
                tz_name=tz_name,
            )
            leakage_blocked_total += blocked
            skipped_near_close_locked += near_close_skip
            if snap is None:
                if near_close_skip == 0:
                    skipped_no_ledger += 1
                continue

            market_prices: dict[str, float] = {
                str(k): float(v)
                for k, v in (snap.get("market_prices") or {}).items()
                if v is not None and 0.0 <= float(v) <= 1.0
            }
            if not market_prices:
                skipped_no_ledger += 1
                continue

            fav_label = sorted(market_prices.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            p_market = round(float(market_prices[fav_label]), 6)
            p_model = _model_prob_for_gamma_label(
                snap.get("buckets") or [],
                fav_label,
                unit=unit,
                bucket_mapping=bucket_mapping,
            )
            if p_model is None:
                skipped_no_ledger += 1
                continue

            winning_label = str(day.get("gamma_winning_label") or "")
            outcome = (
                "YES"
                if _normalize_bucket_label(fav_label) == _normalize_bucket_label(winning_label)
                else "NO"
            )

            cap_dt = _parse_utc_iso(str(snap.get("captured_at_utc") or ""))
            cutoff_utc = _settlement_cutoff_utc(td, tz_name)
            hours_to_expiry = round((cutoff_utc - cap_dt).total_seconds() / 3600.0, 2) if cap_dt else None

            mc_scores = _score_snapshot_multiclass(
                snap.get("buckets") or [],
                market_prices,
                winning_label,
                unit=unit,
                bucket_mapping=bucket_mapping,
            )

            dual_summary = {
                "slice_12h": _summarize_slice(
                    dual_slices.get("slice_12h"),
                    winning_label,
                    unit=unit,
                    bucket_mapping=bucket_mapping,
                ),
                "slice_15h": _summarize_slice(
                    dual_slices.get("slice_15h"),
                    winning_label,
                    unit=unit,
                    bucket_mapping=bucket_mapping,
                ),
            }

            event_id = str(day.get("event_id") or snap.get("event_id") or f"{code_u}:{td}")
            sample = {
                "schema_version": "forward_eval_training_sample.v2",
                "market_family": "station_temperature",
                "event_id": event_id,
                "station_code": code_u,
                "station_id": code_u,
                "target_date": td,
                "timestamp": str(snap.get("captured_at_utc")),
                "hours_to_expiry": hours_to_expiry,
                "model_probability": p_model,
                "market_probability": p_market,
                "outcome": outcome,
                "selection_rule": "ex_ante_market_favorite",
                "selected_contract_label": fav_label,
                "winning_bucket_label": winning_label,
                "truncation_applied": bool(snap.get("truncation_applied", False)),
                "observed_max_so_far": snap.get("observed_max_so_far"),
                "multiclass_brier_model": mc_scores["multiclass_brier_model"],
                "multiclass_brier_market": mc_scores["multiclass_brier_market"],
                "multiclass_log_loss_model": mc_scores["multiclass_log_loss_model"],
                "multiclass_log_loss_market": mc_scores["multiclass_log_loss_market"],
                "dual_timepoint_slices": dual_summary,
                "joined_at_utc": now.isoformat(),
            }
            new_samples.append(sample)
            existing_station_dates.add((code_u, td))

    if new_samples:
        comp_dir.mkdir(parents=True, exist_ok=True)
        for out_path in (forward_eval_path, training_path):
            with out_path.open("a", encoding="utf-8") as fh:
                for row in new_samples:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    all_rows = existing_rows + new_samples
    gate = evaluate_family_graduation_and_breaker(all_rows, market_family="station_temperature")

    summary = {
        "schema_version": "forward_eval_join_status.v2",
        "generated_at": now.isoformat(),
        "verified_labels_seen": verified_labels_seen,
        "skipped_unverified": skipped_unverified,
        "skipped_oracle_audit_pending": skipped_oracle_audit_pending,
        "already_joined": already_joined,
        "joined_new": len(new_samples),
        "skipped_no_pre_settlement_ledger": skipped_no_ledger,
        "skipped_near_close_locked": skipped_near_close_locked,
        "post_settlement_leakage_blocked": leakage_blocked_total,
        "total_independent_events": gate["independent_event_count"],
        "min_required_events": gate["min_required_events"],
        "calendar_days_count": gate["calendar_days_count"],
        "min_required_calendar_days": gate["min_required_calendar_days"],
        "recommended_calendar_days": gate["recommended_calendar_days"],
        "calendar_days_progress_to_21d": gate["calendar_days_progress_to_21d"],
        "deployment_mode": gate["deployment_mode"],
        "overall_metrics": gate["overall_metrics"],
        "multiclass_metrics": gate["multiclass_metrics"],
    }
    comp_dir.mkdir(parents=True, exist_ok=True)
    tmp = status_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(status_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Join strictly pre-settlement forecast ledger with VERIFIED_LABEL settlements.")
    parser.add_argument("--platform-root", type=Path, default=DEFAULT_PLATFORM_ROOT)
    args = parser.parse_args()
    res = join_forward_eval_samples(args.platform_root)
    print(
        f"[forward-join] verified_seen={res['verified_labels_seen']} joined_new={res['joined_new']} "
        f"already={res['already_joined']} audit_pending_skip={res['skipped_oracle_audit_pending']} "
        f"no_ledger={res['skipped_no_pre_settlement_ledger']} near_close_skip={res['skipped_near_close_locked']} "
        f"leakage_blocked={res['post_settlement_leakage_blocked']} "
        f"N_event={res['total_independent_events']}/{res['min_required_events']} "
        f"cal_days={res['calendar_days_count']}/{res['min_required_calendar_days']}(rec:{res['recommended_calendar_days']}) "
        f"mode={res['deployment_mode']}"
    )


if __name__ == "__main__":
    main()
