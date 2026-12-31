"""OracleSpec-aligned intraday observed maximum temperature extractor (TASK-20261230-002 Step 1).

Strictly enforces:
- Reads station_oracle_spec.yaml and only processes VERIFIED_ORACLE stations with official live routine METAR (ZSPD, KLGA).
- Filters routine METARs strictly by station local date (tz_name), preventing cross-day UTC contamination.
- Strictly excludes SPECI special reports so transient spikes never falsely truncate settled buckets.
- Converts & rounds via OracleSpec unit + rounding_mode (half_towards_pos_inf) to produce locked_min_settled_value.
- Explicitly forbids METAR fallback for HKO (forbid_metar_fallback: true -> SKIPPED_NO_OFFICIAL_INTRADAY_SOURCE).
"""
from __future__ import annotations

from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from weather_rules_research.official_obs.oracle_settlement_pipeline import (
    DEFAULT_ORACLE_SPEC_PATH,
    convert_and_round_oracle_temp,
    load_oracle_spec,
    parse_raw_metar_line,
)

AWC_RAW_METAR_URL = "https://aviationweather.gov/api/data/metar"


def _resolve_metar_utc(ddhhmmz: str, now_utc: datetime) -> datetime | None:
    if not ddhhmmz or len(ddhhmmz) < 6 or not ddhhmmz[:6].isdigit():
        return None
    day = int(ddhhmmz[0:2])
    hour = int(ddhhmmz[2:4])
    minute = int(ddhhmmz[4:6])
    year, month = now_utc.year, now_utc.month
    if day > now_utc.day + 2:
        month -= 1
        if month < 1:
            month = 12
            year -= 1
    elif day < now_utc.day - 20:
        month += 1
        if month > 12:
            month = 1
            year += 1
    try:
        return datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
    except ValueError:
        return None


def extract_intraday_observed_max_from_raw_metar(
    station_code: str,
    raw_lines: list[str],
    *,
    target_local_date: str,
    now_utc: datetime | None = None,
    spec_path: Path = DEFAULT_ORACLE_SPEC_PATH,
) -> dict[str, Any]:
    """Compute OracleSpec-aligned locked_min_settled_value from today's routine METAR lines."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    spec = load_oracle_spec(station_code, spec_path)
    code = spec["station_code"]

    if spec.get("verification_status") != "VERIFIED_ORACLE":
        return {
            "station_code": code,
            "target_local_date": target_local_date,
            "truncation_status": "SKIPPED_UNVERIFIED_ORACLE",
            "locked_min_settled_value": None,
            "observed_max_c": None,
            "unit": spec.get("unit", "celsius"),
            "routine_obs_count": 0,
            "speci_excluded_count": 0,
        }

    if spec.get("forbid_metar_fallback") or spec.get("fetcher_type") == "hko_daily_extract":
        return {
            "station_code": code,
            "target_local_date": target_local_date,
            "truncation_status": "SKIPPED_NO_OFFICIAL_INTRADAY_SOURCE",
            "locked_min_settled_value": None,
            "observed_max_c": None,
            "unit": spec.get("unit", "celsius"),
            "routine_obs_count": 0,
            "speci_excluded_count": 0,
            "reason": "forbid_metar_fallback_no_official_intraday_stream",
        }

    tz_name = str(spec.get("tz_name") or "UTC")
    tz = ZoneInfo(tz_name)
    exclude_speci = bool(spec.get("exclude_speci", True))
    unit = str(spec.get("unit") or "celsius")
    rounding_mode = str(spec.get("rounding_mode") or "half_towards_pos_inf")

    routine_temps_c: list[Decimal] = []
    latest_obs_utc: datetime | None = None
    speci_excluded_count = 0

    for line in raw_lines:
        stripped = line.strip()
        if not stripped:
            continue
        if exclude_speci and "SPECI" in stripped.split()[:2]:
            speci_excluded_count += 1
            continue
        parsed = parse_raw_metar_line(stripped, exclude_speci=exclude_speci)
        if not parsed:
            continue
        obs_utc = _resolve_metar_utc(str(parsed.get("obs_ddhhmmz") or ""), now)
        if obs_utc is None:
            continue
        local_date = obs_utc.astimezone(tz).date().isoformat()
        if local_date != target_local_date:
            continue
        temp_c = Decimal(str(parsed["temp_c"]))
        routine_temps_c.append(temp_c)
        if latest_obs_utc is None or obs_utc > latest_obs_utc:
            latest_obs_utc = obs_utc

    if not routine_temps_c:
        return {
            "station_code": code,
            "target_local_date": target_local_date,
            "tz_name": tz_name,
            "unit": unit,
            "truncation_status": "NO_TODAY_ROUTINE_OBS",
            "locked_min_settled_value": None,
            "observed_max_c": None,
            "routine_obs_count": 0,
            "speci_excluded_count": speci_excluded_count,
            "latest_obs_utc": None,
        }

    obs_max_c = max(routine_temps_c)
    locked_min = convert_and_round_oracle_temp(
        obs_max_c,
        unit=unit,
        rounding_mode=rounding_mode,
    )
    return {
        "station_code": code,
        "target_local_date": target_local_date,
        "tz_name": tz_name,
        "unit": unit,
        "rounding_mode": rounding_mode,
        "truncation_status": "OBSERVED_FLOOR_READY",
        "locked_min_settled_value": locked_min,
        "observed_max_c": float(obs_max_c),
        "routine_obs_count": len(routine_temps_c),
        "speci_excluded_count": speci_excluded_count,
        "latest_obs_utc": latest_obs_utc.isoformat() if latest_obs_utc else None,
    }


def fetch_live_intraday_observed_max(
    station_code: str,
    *,
    target_local_date: str,
    now_utc: datetime | None = None,
    spec_path: Path = DEFAULT_ORACLE_SPEC_PATH,
    timeout_seconds: float = 8.0,
) -> dict[str, Any]:
    """Fetch last 26h live routine AWC METAR and compute OracleSpec-aligned locked_min_settled_value."""
    spec = load_oracle_spec(station_code, spec_path)
    if spec.get("verification_status") != "VERIFIED_ORACLE" or spec.get("forbid_metar_fallback") or spec.get("fetcher_type") == "hko_daily_extract":
        return extract_intraday_observed_max_from_raw_metar(
            station_code,
            [],
            target_local_date=target_local_date,
            now_utc=now_utc,
            spec_path=spec_path,
        )

    try:
        with httpx.Client(timeout=timeout_seconds, headers={"User-Agent": "AARS-Research/1.0"}) as client:
            resp = client.get(
                AWC_RAW_METAR_URL,
                params={"ids": spec["station_code"], "format": "raw", "hours": 26},
            )
            resp.raise_for_status()
            lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
    except Exception as exc:
        return {
            "station_code": spec["station_code"],
            "target_local_date": target_local_date,
            "truncation_status": "FETCH_ERROR",
            "locked_min_settled_value": None,
            "observed_max_c": None,
            "unit": spec.get("unit", "celsius"),
            "error": str(exc),
        }

    return extract_intraday_observed_max_from_raw_metar(
        spec["station_code"],
        lines,
        target_local_date=target_local_date,
        now_utc=now_utc,
        spec_path=spec_path,
    )
