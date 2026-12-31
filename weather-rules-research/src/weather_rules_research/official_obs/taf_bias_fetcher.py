"""Official aviation TAF parser and rolling 7-day METAR vs Open-Meteo bias tracker for ZSPD.

Strictly read-only on public official feeds (NOAA Aviation Weather METAR/TAF + Open-Meteo).
Never fabricates missing days or overrides safety gates.
"""
from __future__ import annotations

import calendar
import re
from collections import defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from weather_rules_research.official_obs.metar_station_fetcher import (
    AVIATION_WEATHER_METAR_URL,
    OPEN_METEO_FORECAST_URL,
    SHANGHAI_TZ,
    _parse_obs_datetime,
    _to_finite_float,
)

AVIATION_WEATHER_TAF_URL = "https://aviationweather.gov/api/data/taf"
OPEN_METEO_HISTORICAL_FORECAST_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"

_TAF_TX_PATTERN = re.compile(r"\bTX(?P<neg>M?)(?P<temp>\d{2})/(?P<day>\d{2})(?P<hour>\d{2})Z\b")


def _resolve_taf_utc_date(day_of_month: int, hour: int, reference_utc: datetime) -> datetime | None:
    """Resolve a TAF DDHHZ timestamp against a reference UTC datetime (handles month rollover)."""
    candidates: list[datetime] = []
    for month_offset in (-1, 0, 1):
        year = reference_utc.year
        month = reference_utc.month + month_offset
        if month < 1:
            year -= 1
            month = 12
        elif month > 12:
            year += 1
            month = 1
        max_day = calendar.monthrange(year, month)[1]
        if 1 <= day_of_month <= max_day:
            try:
                dt = datetime(year, month, day_of_month, hour % 24, 0, tzinfo=timezone.utc)
                if hour == 24:
                    dt += timedelta(days=1)
                candidates.append(dt)
            except ValueError:
                continue
    if not candidates:
        return None
    return min(candidates, key=lambda d: abs((d - reference_utc).total_seconds()))


def parse_taf_max_temps(
    raw_taf: str | None,
    *,
    reference_utc: datetime | None = None,
    local_tz: timezone = SHANGHAI_TZ,
) -> list[dict[str, Any]]:
    """Extract TX (forecast maximum temperature) entries from a raw ICAO TAF string."""
    if not raw_taf or not isinstance(raw_taf, str):
        return []
    ref = (reference_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    entries: list[dict[str, Any]] = []
    for match in _TAF_TX_PATTERN.finditer(raw_taf):
        temp_val = int(match.group("temp"))
        if match.group("neg") == "M":
            temp_val = -temp_val
        day = int(match.group("day"))
        hour = int(match.group("hour"))
        utc_dt = _resolve_taf_utc_date(day, hour, ref)
        if utc_dt is None:
            continue
        local_dt = utc_dt.astimezone(local_tz)
        entries.append(
            {
                "token": match.group(0),
                "taf_max_c": float(temp_val),
                "valid_utc": utc_dt.isoformat(),
                "local_date": local_dt.date().isoformat(),
                "local_time": local_dt.isoformat(),
            }
        )
    entries.sort(key=lambda item: item["valid_utc"])
    return entries


def compute_rolling_station_bias(
    metar_rows: list[dict[str, Any]],
    historical_forecast_payload: dict[str, Any] | None,
    *,
    local_tz: timezone = SHANGHAI_TZ,
    min_obs_per_day: int = 24,
) -> dict[str, Any]:
    """Compute rolling daily max temperature bias (forecast - actual) and MAE vs METAR."""
    daily_obs: dict[str, list[float]] = defaultdict(list)
    for row in metar_rows:
        if not isinstance(row, dict):
            continue
        obs_dt = _parse_obs_datetime(row)
        temp = _to_finite_float(row.get("temp"))
        if obs_dt is None or temp is None:
            continue
        local_date = obs_dt.astimezone(local_tz).date().isoformat()
        daily_obs[local_date].append(temp)

    obs_max_by_day: dict[str, tuple[float, int]] = {
        day: (round(max(vals), 1), len(vals))
        for day, vals in sorted(daily_obs.items())
        if len(vals) >= min_obs_per_day
    }

    forecast_by_day: dict[str, float] = {}
    daily_fc = (
        historical_forecast_payload.get("daily")
        if isinstance(historical_forecast_payload, dict)
        else None
    )
    if isinstance(daily_fc, dict):
        times = daily_fc.get("time") or []
        maxes = daily_fc.get("temperature_2m_max") or []
        for dt_str, val in zip(times, maxes):
            parsed = _to_finite_float(val)
            if parsed is not None:
                forecast_by_day[str(dt_str)] = round(parsed, 1)

    records: list[dict[str, Any]] = []
    errors: list[float] = []
    exact_hits = 0
    within_1c_hits = 0

    for day, (actual_max, obs_count) in obs_max_by_day.items():
        if day not in forecast_by_day:
            continue
        fc_max = forecast_by_day[day]
        err = round(fc_max - actual_max, 2)
        errors.append(err)
        if round(fc_max) == round(actual_max):
            exact_hits += 1
        if abs(round(fc_max) - round(actual_max)) <= 1:
            within_1c_hits += 1
        records.append(
            {
                "local_date": day,
                "obs_count": obs_count,
                "actual_max_c": actual_max,
                "forecast_max_c": fc_max,
                "error_c": err,
            }
        )

    n = len(errors)
    if n == 0:
        return {
            "days_evaluated": 0,
            "mean_bias_c": None,
            "mae_c": None,
            "exact_hit_rate": None,
            "within_1c_hit_rate": None,
            "daily_records": [],
        }

    mean_bias = round(sum(errors) / n, 3)
    mae = round(sum(abs(e) for e in errors) / n, 3)
    return {
        "days_evaluated": n,
        "mean_bias_c": mean_bias,
        "mae_c": mae,
        "exact_hit_rate": round(exact_hits / n, 4),
        "within_1c_hit_rate": round(within_1c_hits / n, 4),
        "daily_records": records,
    }


def build_taf_bias_snapshot(
    *,
    metar_rows: list[dict[str, Any]],
    taf_rows: list[dict[str, Any]],
    historical_forecast_payload: dict[str, Any] | None,
    forward_forecast_payload: dict[str, Any] | None,
    station_code: str = "ZSPD",
    station_name: str = "Shanghai Pudong Intl Airport Station",
    divergence_threshold_c: float = 1.5,
    fetched_at: datetime | None = None,
) -> dict[str, Any]:
    """Build combined official TAF + rolling 7-day MOS bias correction snapshot."""
    now_utc = (fetched_at or datetime.now(timezone.utc)).astimezone(timezone.utc)
    rolling_bias = compute_rolling_station_bias(metar_rows, historical_forecast_payload)

    raw_taf: str | None = None
    taf_issue_time: str | None = None
    if isinstance(taf_rows, list) and taf_rows and isinstance(taf_rows[0], dict):
        raw_taf = taf_rows[0].get("rawTAF")
        taf_issue_time = taf_rows[0].get("issueTime")

    taf_entries = parse_taf_max_temps(raw_taf, reference_utc=now_utc)
    taf_by_date = {e["local_date"]: e["taf_max_c"] for e in taf_entries}

    mean_bias = rolling_bias.get("mean_bias_c")
    n_days = int(rolling_bias.get("days_evaluated") or 0)
    shrunk_bias = (
        round(mean_bias * (n_days / (n_days + 15.0)), 3)
        if mean_bias is not None and n_days > 0
        else 0.0
    )
    forward_outlook: list[dict[str, Any]] = []
    any_divergence = False

    fwd_daily = (
        forward_forecast_payload.get("daily")
        if isinstance(forward_forecast_payload, dict)
        else None
    )
    if isinstance(fwd_daily, dict):
        times = fwd_daily.get("time") or []
        maxes = (
            fwd_daily.get("temperature_2m_max_ecmwf_ifs025")
            or fwd_daily.get("temperature_2m_max")
            or []
        )
        gfs_maxes = fwd_daily.get("temperature_2m_max_gfs_seamless") or []
        mins = (
            fwd_daily.get("temperature_2m_min_ecmwf_ifs025")
            or fwd_daily.get("temperature_2m_min")
            or []
        )
        wind_dirs = (
            fwd_daily.get("wind_direction_10m_dominant_ecmwf_ifs025")
            or fwd_daily.get("wind_direction_10m_dominant")
            or []
        )
        for idx, dt_str in enumerate(times):
            day = str(dt_str)
            ecmwf_max = _to_finite_float(maxes[idx]) if idx < len(maxes) else None
            gfs_max = _to_finite_float(gfs_maxes[idx]) if idx < len(gfs_maxes) else None
            valid_models = [v for v in (ecmwf_max, gfs_max) if v is not None]
            raw_max = round(sum(valid_models) / len(valid_models), 2) if valid_models else None
            raw_min = _to_finite_float(mins[idx]) if idx < len(mins) else None
            wind_deg = _to_finite_float(wind_dirs[idx]) if idx < len(wind_dirs) else None
            taf_max = taf_by_date.get(day)
            taf_vs_grid_gap = (
                round(taf_max - raw_max, 2)
                if taf_max is not None and raw_max is not None
                else None
            )
            abs_gap = abs(taf_vs_grid_gap) if taf_vs_grid_gap is not None else 0.0
            if taf_vs_grid_gap is not None and abs_gap >= 2.0:
                regime_flag = "NO_TRADE_REGIME_DIVERGENCE"
                applied_bias = 0.0
            elif taf_vs_grid_gap is not None and abs_gap >= divergence_threshold_c:
                regime_flag = "DIVERGENCE_CAUTION"
                applied_bias = shrunk_bias
            else:
                regime_flag = "ALIGNED"
                applied_bias = shrunk_bias

            corrected_max = (
                round(raw_max - applied_bias, 2) if raw_max is not None else None
            )
            taf_vs_corrected_gap = (
                round(taf_max - corrected_max, 2)
                if taf_max is not None and corrected_max is not None
                else None
            )
            divergent = regime_flag != "ALIGNED"
            if divergent:
                any_divergence = True
            forward_outlook.append(
                {
                    "local_date": day,
                    "provider_models": ["ecmwf_ifs025", "gfs_seamless"] if gfs_max is not None else ["ecmwf_ifs025"],
                    "ecmwf_ifs025_max_c": round(ecmwf_max, 1) if ecmwf_max is not None else None,
                    "gfs_seamless_max_c": round(gfs_max, 1) if gfs_max is not None else None,
                    "grid_forecast_max_c": round(raw_max, 1) if raw_max is not None else None,
                    "grid_forecast_min_c": round(raw_min, 1) if raw_min is not None else None,
                    "wind_direction_deg": round(wind_deg, 1) if wind_deg is not None else None,
                    "shrunk_bias_c": shrunk_bias,
                    "applied_bias_c": applied_bias,
                    "bias_corrected_max_c": corrected_max,
                    "taf_max_c": taf_max,
                    "taf_vs_grid_gap_c": taf_vs_grid_gap,
                    "taf_vs_corrected_gap_c": taf_vs_corrected_gap,
                    "regime_flag": regime_flag,
                    "source_divergence_flag": divergent,
                }
            )

    return {
        "schema_version": "station_taf_bias_snapshot.v2",
        "station_code": station_code,
        "station_name": station_name,
        "updated_at": now_utc.isoformat(),
        "init_run_utc": now_utc.replace(minute=0, second=0, microsecond=0).isoformat(),
        "best_match_used": False,
        "explicit_nwp_models": ["ecmwf_ifs025", "gfs_seamless"],
        "sources": {
            "metar": f"{AVIATION_WEATHER_METAR_URL}?ids={station_code}&hours=168&format=json",
            "taf": f"{AVIATION_WEATHER_TAF_URL}?ids={station_code}&format=json",
            "historical_forecast": f"{OPEN_METEO_HISTORICAL_FORECAST_URL}?models=ecmwf_ifs025",
            "forward_forecast": f"{OPEN_METEO_FORECAST_URL}?models=ecmwf_ifs025,gfs_seamless",
        },
        "taf": {
            "issue_time": taf_issue_time,
            "raw_taf": raw_taf,
            "max_temp_entries": taf_entries,
        },
        "rolling_7d_bias": {
            **rolling_bias,
            "shrunk_bias_c": shrunk_bias,
            "shrinkage_k": 15.0,
        },
        "forward_outlook": forward_outlook,
        "source_divergence_detected": any_divergence,
        "divergence_threshold_c": divergence_threshold_c,
        "advisory_note": (
            "TAF and explicit NWP models diverge (>= 1.5C / >= 2.0C hard breaker); do not stack cold bias."
            if any_divergence
            else "TAF and explicit NWP models aligned within threshold."
        ),
    }


class ZspdTafBiasFetcher:
    def __init__(
        self,
        *,
        station_code: str = "ZSPD",
        station_name: str = "Shanghai Pudong Intl Airport Station",
        latitude: float = 31.1434,
        longitude: float = 121.8052,
        hours: int = 168,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.station_code = station_code
        self.station_name = station_name
        self.latitude = latitude
        self.longitude = longitude
        self.hours = hours
        self.timeout_seconds = timeout_seconds

    async def fetch_snapshot(self) -> dict[str, Any]:
        now_utc = datetime.now(timezone.utc)
        end_date = now_utc.astimezone(SHANGHAI_TZ).date()
        start_date = end_date - timedelta(days=7)

        async with httpx.AsyncClient(
            timeout=self.timeout_seconds,
            headers={"User-Agent": "AARS-Weather-Research/1.0"},
        ) as client:
            metar_resp = await client.get(
                AVIATION_WEATHER_METAR_URL,
                params={"ids": self.station_code, "hours": self.hours, "format": "json"},
            )
            metar_resp.raise_for_status()
            metar_rows = metar_resp.json()

            taf_rows: list[dict[str, Any]] = []
            try:
                taf_resp = await client.get(
                    AVIATION_WEATHER_TAF_URL,
                    params={"ids": self.station_code, "format": "json"},
                )
                taf_resp.raise_for_status()
                payload = taf_resp.json()
                if isinstance(payload, list):
                    taf_rows = payload
            except Exception:
                taf_rows = []

            hist_payload: dict[str, Any] | None = None
            try:
                hist_resp = await client.get(
                    OPEN_METEO_HISTORICAL_FORECAST_URL,
                    params={
                        "latitude": self.latitude,
                        "longitude": self.longitude,
                        "start_date": start_date.isoformat(),
                        "end_date": end_date.isoformat(),
                        "daily": "temperature_2m_max",
                        "models": "ecmwf_ifs025",
                        "timezone": "Asia/Shanghai",
                    },
                )
                hist_resp.raise_for_status()
                hist_payload = hist_resp.json()
            except Exception:
                hist_payload = None

            fwd_payload: dict[str, Any] | None = None
            try:
                fwd_resp = await client.get(
                    OPEN_METEO_FORECAST_URL,
                    params={
                        "latitude": self.latitude,
                        "longitude": self.longitude,
                        "daily": "temperature_2m_max,temperature_2m_min,wind_direction_10m_dominant",
                        "models": "ecmwf_ifs025,gfs_seamless",
                        "timezone": "Asia/Shanghai",
                        "forecast_days": 3,
                    },
                )
                fwd_resp.raise_for_status()
                fwd_payload = fwd_resp.json()
            except Exception:
                fwd_payload = None

        return build_taf_bias_snapshot(
            metar_rows=metar_rows if isinstance(metar_rows, list) else [],
            taf_rows=taf_rows,
            historical_forecast_payload=hist_payload,
            forward_forecast_payload=fwd_payload,
            station_code=self.station_code,
            station_name=self.station_name,
            fetched_at=now_utc,
        )
