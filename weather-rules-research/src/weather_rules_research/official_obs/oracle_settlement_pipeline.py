"""P0.2 OracleSpec loader, exact AWC METAR parser, append-only archiver, and dual-track reconciler.

Strictly implements Polymarket weather settlement rules:
- Excludes SPECI special observations.
- Prefers 8-digit T-group (0.1 C precision, e.g. T01390133 -> 13.9, T10171022 -> -1.7) over body integer.
- Uses Decimal exact arithmetic (never Python banker's round()); half values round up toward +inf
  (12.5 -> 13, 13.5 -> 14, -1.7 -> -2, -8.5 -> -8).
- Append-only daily raw METAR archive with SHA-256 hash and 11:00-17:00 peak-window completeness check.
- Dual-track reconciliation (Physical Truth vs Gamma Settlement): VERIFIED_LABEL / QUARANTINED_ORACLE_MISMATCH / UNVERIFIED_ORACLE.
"""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from decimal import Decimal, ROUND_FLOOR, ROUND_HALF_UP
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import yaml

DEFAULT_ORACLE_SPEC_PATH = Path(__file__).resolve().parents[3] / "config" / "station_oracle_spec.yaml"

_T_GROUP_RE = re.compile(r"\bT(?P<sign>[01])(?P<tenths>\d{3})\d{4}\b")
_BODY_TEMP_RE = re.compile(r"(?:^|\s)(?P<neg>M?)(?P<temp>\d{2})/(?:M?\d{2}|//)(?:\s|$)")
_OBS_TIME_RE = re.compile(r"\b(?P<day>\d{2})(?P<hour>\d{2})(?P<minute>\d{2})Z\b")


def load_oracle_spec(
    station_code: str,
    spec_path: Path | None = None,
) -> dict[str, Any]:
    """Load station OracleSpec from YAML; unknown stations default to UNVERIFIED_ORACLE."""
    path = spec_path or DEFAULT_ORACLE_SPEC_PATH
    code = station_code.strip().upper()
    if not path.exists():
        return {
            "station_code": code,
            "verification_status": "UNVERIFIED_ORACLE",
            "eligible_for_training": False,
        }

    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    stations = data.get("stations") or {}
    spec = stations.get(code)
    if not isinstance(spec, dict):
        return {
            "station_code": code,
            "verification_status": "UNVERIFIED_ORACLE",
            "eligible_for_training": False,
        }

    status = str(spec.get("verification_status") or "UNVERIFIED_ORACLE")
    return {
        **spec,
        "station_code": code,
        "verification_status": status,
        "eligible_for_training": status == "VERIFIED_ORACLE",
    }


SUPPORTED_ROUNDING_MODES = frozenset({"half_towards_pos_inf", "half_away_from_zero", "none_0.1c_exact"})


def round_by_oracle_mode(
    value: Decimal | str | float | int,
    rounding_mode: str = "half_towards_pos_inf",
) -> int:
    """Round using an explicit OracleSpec rounding_mode (never Python's banker's round()).

    - half_towards_pos_inf: exact Polymarket rule (-8.5 -> -8, -1.7 -> -2, 12.5 -> 13, 13.5 -> 14)
    - half_away_from_zero : standard Decimal ROUND_HALF_UP (-8.5 -> -9, 12.5 -> 13)
    """
    dec = value if isinstance(value, Decimal) else Decimal(str(value))
    if rounding_mode == "half_away_from_zero":
        return int(dec.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
    if rounding_mode == "half_towards_pos_inf":
        if dec >= 0:
            return int(dec.quantize(Decimal("1"), rounding=ROUND_HALF_UP))
        return int((dec + Decimal("0.5")).to_integral_value(rounding=ROUND_FLOOR))
    raise ValueError(f"Unsupported integer rounding_mode: {rounding_mode!r}")


def round_polymarket_celsius(value: Decimal | str | float | int) -> int:
    """Round to nearest whole degree using Polymarket's half_towards_pos_inf rule."""
    return round_by_oracle_mode(value, rounding_mode="half_towards_pos_inf")


def convert_and_round_oracle_temp(
    temp_c: Decimal | str | float | int,
    *,
    unit: str = "celsius",
    rounding_mode: str = "half_towards_pos_inf",
) -> int:
    """Convert METAR Celsius to target OracleSpec unit (e.g. KLGA F = C * 9/5 + 32) and round."""
    dec_c = temp_c if isinstance(temp_c, Decimal) else Decimal(str(temp_c))
    if unit.lower() == "fahrenheit":
        val = (dec_c * Decimal("9") / Decimal("5")) + Decimal("32")
    else:
        val = dec_c
    return round_by_oracle_mode(val, rounding_mode=rounding_mode)


def parse_raw_metar_line(
    raw_line: str,
    *,
    exclude_speci: bool = True,
) -> dict[str, Any] | None:
    """Parse a single raw METAR observation line with precision provenance.

    Returns None for SPECI lines (when exclude_speci=True) or lines without temperature.
    """
    line = (raw_line or "").strip()
    if not line:
        return None
    if exclude_speci and line.upper().startswith("SPECI"):
        return None

    obs_time_match = _OBS_TIME_RE.search(line)
    obs_ddhhmm = obs_time_match.group(0) if obs_time_match else None
    obs_hour_utc = int(obs_time_match.group("hour")) if obs_time_match else None

    t_match = _T_GROUP_RE.search(line)
    if t_match:
        sign = -1 if t_match.group("sign") == "1" else 1
        tenths = Decimal(t_match.group("tenths")) / Decimal("10")
        temp_c = tenths * sign
        return {
            "raw_line": line,
            "obs_ddhhmmz": obs_ddhhmm,
            "obs_hour_utc": obs_hour_utc,
            "temp_c": temp_c,
            "rounded_c": round_polymarket_celsius(temp_c),
            "precision_source": "t_group_0.1c",
            "is_cor": " COR " in f" {line.upper()} ",
        }

    body_match = _BODY_TEMP_RE.search(line)
    if body_match:
        sign = -1 if body_match.group("neg") == "M" else 1
        temp_c = Decimal(int(body_match.group("temp")) * sign)
        return {
            "raw_line": line,
            "obs_ddhhmmz": obs_ddhhmm,
            "obs_hour_utc": obs_hour_utc,
            "temp_c": temp_c,
            "rounded_c": round_polymarket_celsius(temp_c),
            "precision_source": "body_integer_1c",
            "is_cor": " COR " in f" {line.upper()} ",
        }

    return None


def archive_daily_raw_metar(
    *,
    station_code: str,
    local_date: str,
    raw_lines: list[str],
    archive_dir: Path,
    tz_name: str = "Asia/Shanghai",
    peak_start_hour: int = 11,
    peak_end_hour: int = 17,
    max_missing_peak_hours: int = 2,
    min_unique_local_hours: int = 0,
) -> dict[str, Any]:
    """Append-only archive of daily raw METAR text + SHA-256 + peak-window & full-day completeness check."""
    code = station_code.strip().upper()
    station_dir = archive_dir / code
    station_dir.mkdir(parents=True, exist_ok=True)
    raw_path = station_dir / f"{local_date}.metar.txt"
    meta_path = station_dir / f"{local_date}.meta.json"

    if raw_path.exists() and meta_path.exists():
        # Append-only immutability: return existing sealed record instead of silently overwriting
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        existing["archive_action"] = "already_sealed"
        return existing

    cleaned_lines = [ln.strip() for ln in raw_lines if ln and ln.strip()]
    canonical_text = "\n".join(cleaned_lines) + ("\n" if cleaned_lines else "")
    sha256 = hashlib.sha256(canonical_text.encode("utf-8")).hexdigest()

    tz = ZoneInfo(tz_name)
    parsed_routine: list[dict[str, Any]] = []
    peak_hours_covered: set[int] = set()
    unique_local_hours_covered: set[int] = set()
    ref_year, ref_month, ref_day = (int(x) for x in local_date.split("-"))

    for ln in cleaned_lines:
        parsed = parse_raw_metar_line(ln, exclude_speci=True)
        if parsed is None:
            continue
        parsed_routine.append(parsed)
        if parsed["obs_hour_utc"] is not None:
            # Map UTC hour onto local hour for peak-window & full-day coverage check
            utc_dt = datetime(ref_year, ref_month, ref_day, parsed["obs_hour_utc"], 0, tzinfo=timezone.utc)
            local_hour = utc_dt.astimezone(tz).hour
            unique_local_hours_covered.add(local_hour)
            if peak_start_hour <= local_hour <= peak_end_hour:
                peak_hours_covered.add(local_hour)

    expected_peak_hours = (peak_end_hour - peak_start_hour) + 1
    missing_peak_hours = max(0, expected_peak_hours - len(peak_hours_covered))
    insufficient_full_day = (
        min_unique_local_hours > 0 and len(unique_local_hours_covered) < min_unique_local_hours
    )
    obs_quality_status = (
        "INCOMPLETE_OBS"
        if missing_peak_hours > max_missing_peak_hours or insufficient_full_day or not parsed_routine
        else "COMPLETE_OBS"
    )

    max_temp_c = max((p["temp_c"] for p in parsed_routine), default=None)
    rounded_max_c = round_polymarket_celsius(max_temp_c) if max_temp_c is not None else None

    raw_path.write_text(canonical_text, encoding="utf-8")
    meta = {
        "schema_version": "raw_metar_daily_archive.v1",
        "station_code": code,
        "local_date": local_date,
        "tz_name": tz_name,
        "archived_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_file": str(raw_path),
        "sha256": sha256,
        "total_raw_lines": len(cleaned_lines),
        "routine_valid_count": len(parsed_routine),
        "unique_local_hours_count": len(unique_local_hours_covered),
        "peak_window_hours": [peak_start_hour, peak_end_hour],
        "peak_hours_covered": sorted(peak_hours_covered),
        "missing_peak_hours": missing_peak_hours,
        "obs_quality_status": obs_quality_status,
        "physical_max_c": str(max_temp_c) if max_temp_c is not None else None,
        "physical_rounded_c": rounded_max_c,
        "archive_action": "archived",
    }
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
    return meta


def reconcile_dual_track_settlement(
    *,
    oracle_spec: dict[str, Any],
    physical_max_c: Decimal | str | float | None,
    gamma_winning_bucket_c: int | None,
    obs_quality_status: str = "COMPLETE_OBS",
) -> dict[str, Any]:
    """Cross-check Physical Truth (METAR + OracleSpec) vs Gamma final winning bucket."""
    if oracle_spec.get("verification_status") != "VERIFIED_ORACLE":
        return {
            "label_status": "UNVERIFIED_ORACLE",
            "eligible_for_training": False,
            "reason": "station_oracle_not_verified",
            "physical_bucket_c": None,
            "gamma_bucket_c": gamma_winning_bucket_c,
        }

    if obs_quality_status != "COMPLETE_OBS" or physical_max_c is None:
        return {
            "label_status": "INCOMPLETE_OBS",
            "eligible_for_training": False,
            "reason": "incomplete_physical_observation",
            "physical_bucket_c": None,
            "gamma_bucket_c": gamma_winning_bucket_c,
        }

    physical_bucket = convert_and_round_oracle_temp(
        physical_max_c,
        unit=str(oracle_spec.get("unit") or "celsius"),
        rounding_mode=str(oracle_spec.get("rounding_mode") or "half_towards_pos_inf"),
    )
    if gamma_winning_bucket_c is None:
        return {
            "label_status": "PENDING_GAMMA_SETTLEMENT",
            "eligible_for_training": False,
            "reason": "gamma_settlement_not_yet_final",
            "physical_bucket_c": physical_bucket,
            "gamma_bucket_c": None,
        }

    if physical_bucket == int(gamma_winning_bucket_c):
        return {
            "label_status": "VERIFIED_LABEL",
            "eligible_for_training": True,
            "reason": "physical_and_gamma_matched",
            "physical_bucket_c": physical_bucket,
            "gamma_bucket_c": int(gamma_winning_bucket_c),
        }

    return {
        "label_status": "QUARANTINED_ORACLE_MISMATCH",
        "eligible_for_training": False,
        "reason": f"physical={physical_bucket}_vs_gamma={gamma_winning_bucket_c}",
        "physical_bucket_c": physical_bucket,
        "gamma_bucket_c": int(gamma_winning_bucket_c),
    }
