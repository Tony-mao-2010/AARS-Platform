"""Zero-Leakage Forward Evaluation Joiner (20-Station Live Loop -> training_samples.jsonl).

Joins strictly pre-settlement forecast + Polymarket Gamma bucket price snapshots from
`forward_forecast_ledger.jsonl` with settled `VERIFIED_LABEL` outcomes from
`multisite_reconciliation_report.json`, and idempotently appends 1 unbiased independent
event per (station_code, target_date) into `training_samples.jsonl`.

Safety & statistical guarantees:
1. Zero look-ahead leakage: rejects any ledger snapshot captured at or after
   `target_date + 1 day 00:00` in the station's local timezone.
2. Verified-oracle only: skips any day whose `label_status != "VERIFIED_LABEL"` or
   `eligible_for_training is not True`.
3. Unbiased ex-ante binary contract: selects the pre-settlement market-favorite bucket
   (`argmax market_prices`) so `y in {0, 1}` is never cherry-picked post-hoc, keeping
   Brier / BSS / LogLoss / ECE proper scoring rules for `calibration_graduation_gate.py`.
4. 100% idempotent: re-running never appends duplicate `(station_code, target_date)` rows.
"""
from __future__ import annotations

import argparse
import json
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

    # Interval-based fallback (handles center-shifted tails or format differences)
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
        # If target is an open-ended tail (e.g. <=8C), sum all model buckets fully inside it
        if t_lo is None and t_hi is not None and b_hi is not None and float(b_hi) <= float(t_hi) + 1e-6:
            matched_prob += float(b.get("probability", 0.0))
            found_any = True
        elif t_hi is None and t_lo is not None and b_lo is not None and float(b_lo) >= float(t_lo) - 1e-6:
            matched_prob += float(b.get("probability", 0.0))
            found_any = True
    if found_any:
        return round(min(1.0, max(0.0, matched_prob)), 6)
    # If bucket is completely outside model's narrow grid, tail probability is ~0.0
    return 0.0


def _select_best_pre_settlement_snapshot(
    candidates: list[dict[str, Any]],
    *,
    target_date: str,
    tz_name: str,
) -> tuple[dict[str, Any] | None, int]:
    """Return (best_pre_settlement_snapshot, leakage_blocked_count)."""
    cutoff_utc = _settlement_cutoff_utc(target_date, tz_name)
    tz = ZoneInfo(tz_name)
    y, m, d = map(int, target_date.split("-"))
    ideal_noon_utc = datetime(y, m, d, 12, 0, tzinfo=tz).astimezone(timezone.utc)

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

    if not valid:
        return None, leakage_blocked

    # Prefer intraday [08:00, 16:00] local on target_date closest to 12:00 local
    prime: list[tuple[float, dict[str, Any]]] = []
    for cap_dt, rec in valid:
        loc = cap_dt.astimezone(tz)
        if loc.date().isoformat() == target_date and 8 <= loc.hour <= 16:
            prime.append((abs((cap_dt - ideal_noon_utc).total_seconds()), rec))
    if prime:
        prime.sort(key=lambda x: x[0])
        return prime[0][1], leakage_blocked

    # Otherwise pick the latest strictly pre-settlement snapshot
    valid.sort(key=lambda x: x[0], reverse=True)
    return valid[0][1], leakage_blocked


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
    training_path = comp_dir / "training_samples.jsonl"
    status_path = comp_dir / "forward_eval_join_status.json"

    specs_by_code = _load_specs_by_code(oracle_spec_path)

    # 1. Load pre-settlement forecast ledger grouped by (station_code, target_date)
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

    # 2. Load existing training_samples.jsonl for strict idempotency
    existing_rows: list[dict[str, Any]] = []
    existing_station_dates: set[tuple[str, str]] = set()
    if training_path.exists():
        for line in training_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            existing_rows.append(row)
            sc = str(row.get("station_code") or row.get("station_id") or "").upper()
            td = str(row.get("target_date") or row.get("event_date") or "")
            if sc and td:
                existing_station_dates.add((sc, td))

    # 3. Load multisite_reconciliation_report.json
    reconcile_data = json.loads(reconcile_path.read_text(encoding="utf-8")) if reconcile_path.exists() else {}
    stations_map = reconcile_data.get("stations") or {}

    verified_labels_seen = 0
    skipped_unverified = 0
    already_joined = 0
    skipped_no_ledger = 0
    leakage_blocked_total = 0
    new_samples: list[dict[str, Any]] = []

    for code, stn_block in stations_map.items():
        code_u = str(code).upper()
        spec = specs_by_code.get(code_u) or {}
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
            snap, blocked = _select_best_pre_settlement_snapshot(
                candidates,
                target_date=td,
                tz_name=tz_name,
            )
            leakage_blocked_total += blocked
            if snap is None:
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

            # Ex-ante market-favorite binary contract (zero post-hoc selection bias)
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

            # Diagnostic multiclass Brier over all Polymarket buckets
            mc_brier_mkt = 0.0
            mc_brier_mod = 0.0
            win_norm = _normalize_bucket_label(winning_label)
            for lbl, mp in market_prices.items():
                yk = 1.0 if _normalize_bucket_label(lbl) == win_norm else 0.0
                mod_p = _model_prob_for_gamma_label(
                    snap.get("buckets") or [],
                    lbl,
                    unit=unit,
                    bucket_mapping=bucket_mapping,
                )
                mc_brier_mkt += (mp - yk) ** 2
                mc_brier_mod += ((mod_p if mod_p is not None else 0.0) - yk) ** 2

            event_id = str(day.get("event_id") or snap.get("event_id") or f"{code_u}:{td}")
            sample = {
                "schema_version": "forward_eval_training_sample.v1",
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
                "multiclass_brier_model": round(mc_brier_mod, 6),
                "multiclass_brier_market": round(mc_brier_mkt, 6),
                "joined_at_utc": now.isoformat(),
            }
            new_samples.append(sample)
            existing_station_dates.add((code_u, td))

    if new_samples:
        comp_dir.mkdir(parents=True, exist_ok=True)
        with training_path.open("a", encoding="utf-8") as fh:
            for row in new_samples:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    all_rows = existing_rows + new_samples
    gate = evaluate_family_graduation_and_breaker(all_rows, market_family="station_temperature")

    summary = {
        "schema_version": "forward_eval_join_status.v1",
        "generated_at": now.isoformat(),
        "verified_labels_seen": verified_labels_seen,
        "skipped_unverified": skipped_unverified,
        "already_joined": already_joined,
        "joined_new": len(new_samples),
        "skipped_no_pre_settlement_ledger": skipped_no_ledger,
        "post_settlement_leakage_blocked": leakage_blocked_total,
        "total_independent_events": gate["independent_event_count"],
        "min_required_events": gate["min_required_events"],
        "deployment_mode": gate["deployment_mode"],
        "overall_metrics": gate["overall_metrics"],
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
        f"already={res['already_joined']} no_ledger={res['skipped_no_pre_settlement_ledger']} "
        f"leakage_blocked={res['post_settlement_leakage_blocked']} "
        f"N_event={res['total_independent_events']}/{res['min_required_events']} mode={res['deployment_mode']}"
    )


if __name__ == "__main__":
    main()
