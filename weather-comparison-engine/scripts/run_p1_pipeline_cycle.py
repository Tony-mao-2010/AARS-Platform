"""P1/P2 Main Pipeline Wiring: explicit NWP + Student-t bucket engine (ZSPD 1°C + KLGA 2°F) + graduation gate -> SQLite WAL + read-only JSON.

Eliminates isolated modules by wiring station_bucket_engine, calibration_graduation_gate,
and WalStateStore into a single auditable cycle invoked by ops-sync.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx

from weather_comparison_engine.probability.station_bucket_engine import (
    ModelForecastInput,
    apply_observed_lower_bound_truncation,
    build_klga_2f_buckets,
    celsius_to_fahrenheit,
    evaluate_station_bucket_distribution,
)
from weather_comparison_engine.storage.wal_state_store import WalStateStore
from weather_comparison_engine.validation.calibration_graduation_gate import (
    evaluate_family_graduation_and_breaker,
)

DEFAULT_PLATFORM_ROOT = Path("/home/antigravity/bujjikojinki-Tony/AARS-Platform")
KLGA_LAT = 40.7769
KLGA_LON = -73.8740
KLGA_TZ = "America/New_York"
KLGA_CACHE_TTL_SECONDS = 1800
_TAF_TX_RE = re.compile(r"TX(?P<neg>M?)(?P<val>\d{2})/(?P<day>\d{2})(?P<hour>\d{2})Z")


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _default_celsius_buckets(center: int) -> list[dict[str, Any]]:
    buckets = [{"label": f"<={center - 3}C", "lower_c": None, "upper_c": center - 2.5}]
    for k in range(center - 2, center + 3):
        buckets.append({"label": f"{k}C", "lower_c": k - 0.5, "upper_c": k + 0.5})
    buckets.append({"label": f">={center + 3}C", "lower_c": center + 2.5, "upper_c": None})
    return buckets


def _parse_taf_max_by_local_date(raw_taf: str, tz_name: str, now_utc: datetime) -> dict[str, float]:
    tz = ZoneInfo(tz_name)
    out: dict[str, float] = {}
    for m in _TAF_TX_RE.finditer(raw_taf or ""):
        val = int(m.group("val"))
        if m.group("neg") == "M":
            val = -val
        day = int(m.group("day"))
        hour = int(m.group("hour"))
        year, month = now_utc.year, now_utc.month
        if day < now_utc.day - 15:
            month += 1
            if month > 12:
                month = 1
                year += 1
        try:
            dt_utc = datetime(year, month, day, hour, 0, tzinfo=timezone.utc)
        except ValueError:
            continue
        local_date = dt_utc.astimezone(tz).date().isoformat()
        if local_date not in out or float(val) > out[local_date]:
            out[local_date] = float(val)
    return out


def fetch_klga_explicit_snapshot(
    cache_path: Path,
    *,
    now_utc: datetime,
    ttl_seconds: int = KLGA_CACHE_TTL_SECONDS,
) -> dict[str, Any] | None:
    """Fetch explicit NWP (ecmwf_ifs025 + gfs_seamless, NO best_match) + KLGA TAF with local TTL cache."""
    cached = _read_json(cache_path)
    if isinstance(cached, dict) and cached.get("updated_at"):
        try:
            ts = datetime.fromisoformat(str(cached["updated_at"]).replace("Z", "+00:00"))
            if (now_utc - ts.astimezone(timezone.utc)).total_seconds() < ttl_seconds:
                return cached
        except ValueError:
            pass

    try:
        with httpx.Client(timeout=8.0) as client:
            om_resp = client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": KLGA_LAT,
                    "longitude": KLGA_LON,
                    "daily": "temperature_2m_max,wind_direction_10m_dominant",
                    "models": "ecmwf_ifs025,gfs_seamless",
                    "timezone": KLGA_TZ,
                    "forecast_days": 3,
                },
            )
            om_resp.raise_for_status()
            om = om_resp.json()

            taf_raw = ""
            try:
                taf_resp = client.get(
                    "https://aviationweather.gov/api/data/taf",
                    params={"ids": "KLGA", "format": "raw"},
                )
                if taf_resp.status_code == 200:
                    taf_raw = taf_resp.text.strip()
            except Exception:
                taf_raw = ""
    except Exception:
        return cached if isinstance(cached, dict) else None

    daily = om.get("daily") or {}
    dates = daily.get("time") or []
    ecmwf_vals = daily.get("temperature_2m_max_ecmwf_ifs025") or []
    gfs_vals = daily.get("temperature_2m_max_gfs_seamless") or []
    wind_vals = (
        daily.get("wind_direction_10m_dominant_ecmwf_ifs025")
        or daily.get("wind_direction_10m_dominant_gfs_seamless")
        or daily.get("wind_direction_10m_dominant")
        or []
    )
    taf_by_date = _parse_taf_max_by_local_date(taf_raw, KLGA_TZ, now_utc)

    outlook: list[dict[str, Any]] = []
    for i, d_str in enumerate(dates[:2]):
        ec = ecmwf_vals[i] if i < len(ecmwf_vals) else None
        gf = gfs_vals[i] if i < len(gfs_vals) else None
        wd = wind_vals[i] if i < len(wind_vals) else None
        if ec is None and gf is None:
            continue
        outlook.append(
            {
                "local_date": str(d_str),
                "ecmwf_ifs025_max_c": float(ec) if ec is not None else None,
                "gfs_seamless_max_c": float(gf) if gf is not None else None,
                "taf_max_c": taf_by_date.get(str(d_str)),
                "wind_direction_deg": float(wd) if wd is not None else None,
            }
        )

    snapshot = {
        "schema_version": "station_taf_bias_snapshot.v2",
        "station_code": "KLGA",
        "station_name": "LaGuardia Airport Station",
        "unit": "fahrenheit",
        "bucket_width_f": 2,
        "updated_at": now_utc.isoformat(),
        "init_run_utc": now_utc.replace(minute=0, second=0, microsecond=0).isoformat(),
        "best_match_used": False,
        "explicit_nwp_models": ["ecmwf_ifs025", "gfs_seamless"],
        "taf_raw": taf_raw,
        "rolling_7d_bias": {"days_evaluated": 0, "daily_records": []},
        "forward_outlook": outlook,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(snapshot, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(cache_path)
    return snapshot


def _evaluate_station_snapshot(
    snapshot: dict[str, Any],
    *,
    default_station_code: str,
    bucket_mode: str,
    now: datetime,
    intraday_obs_by_station: dict[str, dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    evaluations: list[dict[str, Any]] = []
    init_run = str(snapshot.get("init_run_utc") or now.replace(minute=0, second=0, microsecond=0).isoformat())
    daily_records = (snapshot.get("rolling_7d_bias") or {}).get("daily_records") or []
    history_records = [
        {
            "error_c": rec.get("error_c"),
            "age_days": float(idx),
            "wind_deg": rec.get("wind_deg"),
        }
        for idx, rec in enumerate(reversed(daily_records))
        if isinstance(rec, dict) and rec.get("error_c") is not None
    ]

    for row in (snapshot.get("forward_outlook") or [])[:2]:
        if not isinstance(row, dict):
            continue
        models: list[ModelForecastInput] = []
        if row.get("ecmwf_ifs025_max_c") is not None:
            models.append(ModelForecastInput("ecmwf_ifs025", init_run, float(row["ecmwf_ifs025_max_c"]), 0.4))
        if row.get("gfs_seamless_max_c") is not None:
            models.append(ModelForecastInput("gfs_seamless", init_run, float(row["gfs_seamless_max_c"]), 0.5))
        if not models:
            continue

        mean_c = sum(m.forecast_max_c for m in models) / len(models)
        if bucket_mode == "fahrenheit_2f":
            center_f = round(celsius_to_fahrenheit(mean_c))
            buckets = build_klga_2f_buckets(center_f)
            has_t_group = True
        else:
            center_c = round(mean_c)
            buckets = _default_celsius_buckets(center_c)
            has_t_group = False

        ev = evaluate_station_bucket_distribution(
            station_code=str(snapshot.get("station_code") or default_station_code),
            target_date=str(row.get("local_date") or ""),
            model_forecasts=models,
            taf_max_c=row.get("taf_max_c"),
            wind_direction_deg=row.get("wind_direction_deg"),
            history_records=history_records,
            buckets=buckets,
            has_t_group_precision=has_t_group,
            metar_trend_confirmed=False,
        )
        if bucket_mode == "fahrenheit_2f":
            ev["bucket_unit"] = "fahrenheit"
            ev["bucket_width_f"] = 2
            ev["corrected_mean_f"] = round(celsius_to_fahrenheit(ev["corrected_mean_c"]), 2)
        else:
            ev["bucket_unit"] = "celsius"
            ev["bucket_width_c"] = 1

        station_tz = "America/New_York" if ev["station_code"] == "KLGA" else "Asia/Shanghai"
        today_local = now.astimezone(ZoneInfo(station_tz)).date().isoformat()
        obs_info = (intraday_obs_by_station or {}).get(ev["station_code"])
        if ev["target_date"] == today_local and isinstance(obs_info, dict):
            locked_val = obs_info.get("locked_min_settled_value")
            if locked_val is not None:
                trunc = apply_observed_lower_bound_truncation(
                    ev["buckets"],
                    locked_min_settled_value=locked_val,
                    unit=ev["bucket_unit"],
                )
                ev["buckets"] = trunc["buckets"]
                ev["observed_max_so_far"] = locked_val
                ev["truncated_mass"] = trunc["truncated_mass"]
                ev["truncation_applied"] = trunc["truncation_applied"]
                ev["truncation_status"] = trunc["truncation_status"]
                if trunc["tail_breach"]:
                    ev["regime_flag"] = trunc["override_regime_flag"]
                    ev["position_scale"] = trunc["override_position_scale"]
            else:
                ev["observed_max_so_far"] = None
                ev["truncated_mass"] = 0.0
                ev["truncation_applied"] = False
                ev["truncation_status"] = str(obs_info.get("truncation_status") or "NOT_APPLIED")
        else:
            ev["observed_max_so_far"] = None
            ev["truncated_mass"] = 0.0
            ev["truncation_applied"] = False
            ev["truncation_status"] = "FUTURE_DATE_NOT_TRUNCATED" if ev["target_date"] != today_local else "NOT_APPLIED"

        evaluations.append(ev)
    return evaluations


def _fetch_live_intraday_obs_map(
    station_codes: list[str],
    *,
    now: datetime,
) -> dict[str, dict[str, Any]]:
    rules_src = Path(__file__).resolve().parents[2] / "weather-rules-research" / "src"
    if rules_src.exists() and str(rules_src) not in sys.path:
        sys.path.insert(0, str(rules_src))
    try:
        from weather_rules_research.official_obs.intraday_obs_extractor import (
            fetch_live_intraday_observed_max,
        )
    except Exception:
        return {}

    tz_map = {"ZSPD": "Asia/Shanghai", "KLGA": "America/New_York", "HKO": "Asia/Hong_Kong"}
    out: dict[str, dict[str, Any]] = {}
    for code in station_codes:
        tz_name = tz_map.get(code, "UTC")
        today_local = now.astimezone(ZoneInfo(tz_name)).date().isoformat()
        out[code] = fetch_live_intraday_observed_max(
            code,
            target_local_date=today_local,
            now_utc=now,
        )
    return out


def run_p1_pipeline_cycle(
    platform_root: Path,
    *,
    now_utc: datetime | None = None,
    allow_live_klga_fetch: bool = False,
    allow_live_intraday_obs: bool = False,
    intraday_obs_by_station: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    rules_dir = platform_root / "weather-rules-research" / "data" / "outputs"
    comp_dir = platform_root / "weather-comparison-engine" / "data" / "outputs"
    comp_dir.mkdir(parents=True, exist_ok=True)

    zspd_snapshot = _read_json(rules_dir / "zspd_taf_bias_snapshot.json") or {}
    klga_cache = rules_dir / "klga_taf_bias_snapshot.json"
    if allow_live_klga_fetch:
        klga_snapshot = fetch_klga_explicit_snapshot(klga_cache, now_utc=now) or {}
    else:
        klga_snapshot = _read_json(klga_cache) or {}

    obs_map = dict(intraday_obs_by_station or {})
    if allow_live_intraday_obs and not obs_map:
        live_codes = ["ZSPD"] + (["KLGA"] if klga_snapshot else [])
        obs_map = _fetch_live_intraday_obs_map(live_codes, now=now)

    training_path = comp_dir / "training_samples.jsonl"
    training_events: list[dict[str, Any]] = []
    if training_path.exists():
        for line in training_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                training_events.append(json.loads(line))

    # 1. Run P0.1 station_bucket_engine on ZSPD (1C) + KLGA (2F) + Step-1 intraday hard lower-bound truncation
    station_evaluations: list[dict[str, Any]] = []
    station_evaluations.extend(
        _evaluate_station_snapshot(
            zspd_snapshot,
            default_station_code="ZSPD",
            bucket_mode="celsius_1c",
            now=now,
            intraday_obs_by_station=obs_map,
        )
    )
    if klga_snapshot:
        station_evaluations.extend(
            _evaluate_station_snapshot(
                klga_snapshot,
                default_station_code="KLGA",
                bucket_mode="fahrenheit_2f",
                now=now,
                intraday_obs_by_station=obs_map,
            )
        )

    stations_evaluated = list(dict.fromkeys(ev["station_code"] for ev in station_evaluations))
    primary_regime = station_evaluations[0]["regime_flag"] if station_evaluations else "NO_EXPLICIT_FORECAST"

    # 2. Run P2 calibration graduation gate + circuit breaker per family
    family_gates = {
        fam: evaluate_family_graduation_and_breaker(training_events, market_family=fam)
        for fam in ("station_temperature", "global_temperature_index", "sea_ice_extent")
    }
    station_cal_mode = family_gates["station_temperature"]["deployment_mode"]

    status_payload = {
        "schema_version": "p1_pipeline_status.v3",
        "generated_at": now.isoformat(),
        "best_match_used": False,
        "stations_evaluated": stations_evaluated,
        "regime_flag": primary_regime,
        "calibration_mode": station_cal_mode,
        "live_execution_authorized": False,
        "intraday_truncation_enabled": True,
        "station_evaluations": station_evaluations,
        "family_graduation_gates": family_gates,
    }

    # 3. Persist transactionally into SQLite WAL and export atomic read-only JSON snapshot
    wal = WalStateStore(comp_dir / "aars_core_state.sqlite")
    wal.put_state("p1_pipeline_status", status_payload, record_history=True, updated_at_utc=now.isoformat())
    for key in ("source_policy_status", "monitoring_status", "gate_stack_api", "actual_vs_forecast_eval"):
        p = comp_dir / f"{key}.json"
        if p.exists():
            wal.put_state(key, json.loads(p.read_text(encoding="utf-8")), record_history=False, updated_at_utc=now.isoformat())
    exported_json = wal.export_readonly_json_snapshot("p1_pipeline_status", comp_dir / "p1_pipeline_status.json")

    status_payload["wal_journal_mode"] = wal.journal_mode()
    status_payload["exported_snapshot"] = str(exported_json)
    return status_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Run integrated P0/P1/P2 main pipeline cycle (ZSPD + KLGA + Step-1 truncation).")
    parser.add_argument("--platform-root", type=Path, default=DEFAULT_PLATFORM_ROOT)
    parser.add_argument("--no-live-klga", action="store_true", help="Disable live KLGA NWP/TAF fetch")
    parser.add_argument("--no-live-intraday-obs", action="store_true", help="Disable live intraday METAR truncation fetch")
    args = parser.parse_args()
    res = run_p1_pipeline_cycle(
        args.platform_root,
        allow_live_klga_fetch=not args.no_live_klga,
        allow_live_intraday_obs=not args.no_live_intraday_obs,
    )
    trunc_summary = [
        f"{e['station_code']}({e['target_date']}):obs={e.get('observed_max_so_far')},trunc={e.get('truncation_applied')}"
        for e in res["station_evaluations"]
    ]
    print(
        f"[p1-pipeline] stations={res['stations_evaluated']} best_match_used={res['best_match_used']} "
        f"regime_flag={res['regime_flag']} calibration_mode={res['calibration_mode']} "
        f"wal={res['wal_journal_mode']} evals={len(res['station_evaluations'])} "
        f"live_exec={res['live_execution_authorized']} trunc={trunc_summary}"
    )


if __name__ == "__main__":
    main()
