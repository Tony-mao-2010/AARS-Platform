"""P1/P2 Main Pipeline Wiring: explicit NWP + Student-t bucket engine (all VERIFIED_ORACLE stations) + Step-1 intraday truncation + graduation gate -> SQLite WAL + read-only JSON.

Supports ZSPD (1°C), KLGA/KORD/KMIA (2°F), ZBAA/RJTT/RKSI/WSSS/EGLC (1°C), and HKO (floor_0.1c_bucket, no METAR fallback).
Uses 30-minute TTL cache for Open-Meteo explicit NWP (ecmwf_ifs025 + gfs_seamless, best_match_used=False)
and single-request batched AWC METAR fetch for fast 60s ops-sync execution.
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
import yaml

from weather_comparison_engine.probability.station_bucket_engine import (
    ModelForecastInput,
    apply_observed_lower_bound_truncation,
    build_klga_2f_buckets,
    celsius_to_fahrenheit,
    evaluate_station_bucket_distribution,
    parse_polymarket_bucket_spec,
)
from weather_comparison_engine.probability.mos_taf_shadow_calibrator import (
    evaluate_mos_taf_shadow_candidate,
    load_station_mos_priors,
)
from weather_comparison_engine.probability.step2_shadow_nowcaster import (
    evaluate_step2_shadow_candidate,
    load_step2_gate_manifest,
)
from weather_comparison_engine.storage.wal_state_store import WalStateStore
from weather_comparison_engine.validation.calibration_graduation_gate import (
    evaluate_family_graduation_and_breaker,
)

DEFAULT_PLATFORM_ROOT = Path("/home/antigravity/bujjikojinki-Tony/AARS-Platform")
DEFAULT_ORACLE_SPEC_PATH = Path(__file__).resolve().parents[2] / "weather-rules-research" / "config" / "station_oracle_spec.yaml"
KLGA_LAT = 40.7769
KLGA_LON = -73.8740
KLGA_TZ = "America/New_York"
STATION_CACHE_TTL_SECONDS = 1800
_TAF_TX_RE = re.compile(r"TX(?P<neg>M?)(?P<val>\d{2})/(?P<day>\d{2})(?P<hour>\d{2})Z")


def _read_json(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _default_celsius_buckets(center: int, *, bucket_mapping: str = "half_int_round") -> list[dict[str, Any]]:
    if bucket_mapping == "floor_0.1c_bucket":
        buckets = [parse_polymarket_bucket_spec(f"<={center - 3}°C", bucket_mapping="floor_0.1c_bucket")]
        for k in range(center - 2, center + 3):
            buckets.append(parse_polymarket_bucket_spec(f"{k}°C", bucket_mapping="floor_0.1c_bucket"))
        buckets.append(parse_polymarket_bucket_spec(f">={center + 3}°C", bucket_mapping="floor_0.1c_bucket"))
        return buckets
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


def _load_verified_station_specs(spec_path: Path = DEFAULT_ORACLE_SPEC_PATH) -> list[dict[str, Any]]:
    if not spec_path.exists():
        return [
            {"station_code": "ZSPD", "tz_name": "Asia/Shanghai", "unit": "celsius", "bucket_mode": "celsius_1c"},
            {"station_code": "KLGA", "tz_name": "America/New_York", "unit": "fahrenheit", "bucket_mode": "fahrenheit_2f", "lat": KLGA_LAT, "lon": KLGA_LON},
        ]
    raw = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    out: list[dict[str, Any]] = []
    for code, cfg in (raw.get("stations") or {}).items():
        if isinstance(cfg, dict) and cfg.get("verification_status") == "VERIFIED_ORACLE":
            entry = dict(cfg)
            entry["station_code"] = str(code).upper()
            out.append(entry)
    return out


def fetch_station_explicit_snapshot(
    spec: dict[str, Any],
    cache_path: Path,
    *,
    now_utc: datetime,
    ttl_seconds: int = STATION_CACHE_TTL_SECONDS,
) -> dict[str, Any] | None:
    """Fetch explicit NWP (ecmwf_ifs025 + gfs_seamless, NO best_match) + optional TAF with local TTL cache."""
    cached = _read_json(cache_path)
    if isinstance(cached, dict) and cached.get("updated_at") and cached.get("forward_outlook"):
        try:
            ts = datetime.fromisoformat(str(cached["updated_at"]).replace("Z", "+00:00"))
            if (now_utc - ts.astimezone(timezone.utc)).total_seconds() < ttl_seconds:
                return cached
        except ValueError:
            pass

    code = str(spec["station_code"]).upper()
    lat = spec.get("lat")
    lon = spec.get("lon")
    tz_name = str(spec.get("tz_name") or "UTC")
    if lat is None or lon is None:
        return cached if isinstance(cached, dict) else None

    forbid_metar = bool(spec.get("forbid_metar_fallback") or spec.get("fetcher_type") == "hko_daily_extract")
    try:
        with httpx.Client(timeout=10.0) as client:
            om_resp = client.get(
                "https://api.open-meteo.com/v1/forecast",
                params={
                    "latitude": float(lat),
                    "longitude": float(lon),
                    "daily": "temperature_2m_max,wind_direction_10m_dominant",
                    "models": "ecmwf_ifs025,gfs_seamless",
                    "timezone": tz_name,
                    "forecast_days": 3,
                },
            )
            om_resp.raise_for_status()
            om = om_resp.json()

            taf_raw = ""
            if not forbid_metar:
                try:
                    taf_resp = client.get(
                        "https://aviationweather.gov/api/data/taf",
                        params={"ids": code, "format": "raw"},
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
    taf_by_date = _parse_taf_max_by_local_date(taf_raw, tz_name, now_utc) if taf_raw else {}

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
        "station_code": code,
        "station_name": spec.get("station_name", code),
        "unit": spec.get("unit", "celsius"),
        "tz_name": tz_name,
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


def fetch_klga_explicit_snapshot(
    cache_path: Path,
    *,
    now_utc: datetime,
    ttl_seconds: int = STATION_CACHE_TTL_SECONDS,
) -> dict[str, Any] | None:
    """Backward-compatible wrapper for KLGA explicit NWP + TAF snapshot fetch."""
    return fetch_station_explicit_snapshot(
        {
            "station_code": "KLGA",
            "station_name": "LaGuardia Airport Station",
            "lat": KLGA_LAT,
            "lon": KLGA_LON,
            "tz_name": KLGA_TZ,
            "unit": "fahrenheit",
        },
        cache_path,
        now_utc=now_utc,
        ttl_seconds=ttl_seconds,
    )


def _evaluate_station_snapshot(
    snapshot: dict[str, Any],
    *,
    default_station_code: str,
    bucket_mode: str,
    tz_name: str,
    now: datetime,
    bucket_mapping: str = "half_int_round",
    intraday_obs_by_station: dict[str, dict[str, Any]] | None = None,
    step2_manifest: dict[str, Any] | None = None,
    mos_priors: dict[str, Any] | None = None,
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
            buckets = _default_celsius_buckets(center_c, bucket_mapping=bucket_mapping)
            has_t_group = bucket_mapping == "floor_0.1c_bucket"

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
        ev["bucket_mapping"] = bucket_mapping

        local_now = now.astimezone(ZoneInfo(tz_name))
        today_local = local_now.date().isoformat()
        obs_info = (intraday_obs_by_station or {}).get(ev["station_code"])
        locked_val = None
        if ev["target_date"] == today_local and isinstance(obs_info, dict):
            locked_val = obs_info.get("locked_min_settled_value")
            if locked_val is not None:
                trunc = apply_observed_lower_bound_truncation(
                    ev["buckets"],
                    locked_min_settled_value=locked_val,
                    unit=ev["bucket_unit"],
                    bucket_mapping=bucket_mapping,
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

        # Strict Shadow-Only Parallel Logging: NEVER alters ev["buckets"] (Baseline-1 default output)
        ev["baseline_1_probs"] = [dict(b) for b in ev["buckets"]]
        if ev["target_date"] == today_local:
            spread_c = (
                abs(models[0].forecast_max_c - models[1].forecast_max_c) / 2.0
                if len(models) >= 2
                else 0.0
            )
            step2_res = evaluate_step2_shadow_candidate(
                station_code=ev["station_code"],
                local_hour=local_now.hour,
                baseline_1_buckets=ev["baseline_1_probs"],
                unit=ev["bucket_unit"],
                bucket_mapping=bucket_mapping,
                locked_min_settled_value=locked_val,
                nwp_daily_max_c=mean_c,
                model_spread_c=spread_c,
                manifest=step2_manifest,
            )
            ev["candidate_2_shadow_probs"] = step2_res["candidate_2_shadow_probs"]
            ev["step2_gate_applied"] = step2_res["step2_gate_applied"]
            ev["step2_hour_bucket"] = step2_res["step2_hour_bucket"]
            ev["step2_fallback_reason"] = step2_res["step2_fallback_reason"]
            ev["upper_tail_floor_applied"] = step2_res["upper_tail_floor_applied"]
        else:
            ev["candidate_2_shadow_probs"] = [dict(b) for b in ev["baseline_1_probs"]]
            ev["step2_gate_applied"] = False
            ev["step2_hour_bucket"] = None
            ev["step2_fallback_reason"] = "future_date_shadow_inactive"
            ev["upper_tail_floor_applied"] = False

        # Candidate-3 Shadow (OOS-gated historical MOS prior + adaptive NWP weights + shrunk TAF mean-fusion)
        c3_res = evaluate_mos_taf_shadow_candidate(
            station_code=ev["station_code"],
            baseline_1_buckets=ev["baseline_1_probs"],
            unit=ev["bucket_unit"],
            bucket_mapping=bucket_mapping,
            ecmwf_max_c=row.get("ecmwf_ifs025_max_c"),
            gfs_max_c=row.get("gfs_seamless_max_c"),
            taf_max_c=row.get("taf_max_c"),
            locked_min_settled_value=locked_val if ev["target_date"] == today_local else None,
            has_t_group_precision=has_t_group,
            manifest=mos_priors,
        )
        ev["candidate_3_mos_taf_shadow_probs"] = c3_res["candidate_3_mos_taf_shadow_probs"]
        ev["mos_prior_applied"] = c3_res["mos_prior_applied"]
        ev["taf_mean_fusion_applied"] = c3_res["taf_mean_fusion_applied"]
        ev["mos_taf_corrected_mean_c"] = c3_res["mos_taf_corrected_mean_c"]
        ev["mos_taf_sigma_c"] = c3_res["mos_taf_sigma_c"]
        ev["mos_fallback_reason"] = c3_res["mos_fallback_reason"]

        evaluations.append(ev)
    return evaluations


def _fetch_live_intraday_obs_map(
    station_specs: list[dict[str, Any]],
    *,
    now: datetime,
) -> dict[str, dict[str, Any]]:
    rules_src = Path(__file__).resolve().parents[2] / "weather-rules-research" / "src"
    if rules_src.exists() and str(rules_src) not in sys.path:
        sys.path.insert(0, str(rules_src))
    try:
        from weather_rules_research.official_obs.intraday_obs_extractor import (
            AWC_RAW_METAR_URL,
            extract_intraday_observed_max_from_raw_metar,
        )
    except Exception:
        return {}

    metar_specs = [
        s for s in station_specs
        if not (s.get("forbid_metar_fallback") or s.get("fetcher_type") == "hko_daily_extract")
    ]
    non_metar_specs = [
        s for s in station_specs
        if s.get("forbid_metar_fallback") or s.get("fetcher_type") == "hko_daily_extract"
    ]

    # Single batched AWC METAR request across all METAR stations for low latency
    lines_by_code: dict[str, list[str]] = {s["station_code"]: [] for s in metar_specs}
    if metar_specs:
        ids_csv = ",".join(s["station_code"] for s in metar_specs)
        try:
            with httpx.Client(timeout=10.0, headers={"User-Agent": "AARS-Research/1.0"}) as client:
                resp = client.get(
                    AWC_RAW_METAR_URL,
                    params={"ids": ids_csv, "format": "raw", "hours": 26},
                )
                resp.raise_for_status()
                for ln in resp.text.splitlines():
                    s_ln = ln.strip()
                    if not s_ln:
                        continue
                    parts = s_ln.split()
                    code = parts[1] if len(parts) >= 2 and parts[0] in {"METAR", "SPECI"} else (parts[0] if parts else "")
                    if code in lines_by_code:
                        lines_by_code[code].append(s_ln)
        except Exception:
            pass

    out: dict[str, dict[str, Any]] = {}
    for s in metar_specs:
        code = s["station_code"]
        tz_name = str(s.get("tz_name") or "UTC")
        today_local = now.astimezone(ZoneInfo(tz_name)).date().isoformat()
        out[code] = extract_intraday_observed_max_from_raw_metar(
            code,
            lines_by_code.get(code, []),
            target_local_date=today_local,
            now_utc=now,
        )
    for s in non_metar_specs:
        code = s["station_code"]
        tz_name = str(s.get("tz_name") or "UTC")
        today_local = now.astimezone(ZoneInfo(tz_name)).date().isoformat()
        out[code] = extract_intraday_observed_max_from_raw_metar(
            code,
            [],
            target_local_date=today_local,
            now_utc=now,
        )
    return out


GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"
_MONTH_NAMES = (
    "",
    "january",
    "february",
    "march",
    "april",
    "may",
    "june",
    "july",
    "august",
    "september",
    "october",
    "november",
    "december",
)


def _format_gamma_temp_slug(city_slug: str, target_date: str) -> str:
    try:
        y_s, m_s, d_s = target_date.split("-")
        month_name = _MONTH_NAMES[int(m_s)]
        return f"highest-temperature-in-{city_slug}-on-{month_name}-{int(d_s)}-{int(y_s)}"
    except Exception:
        return ""


def _parse_yes_price(raw_prices: Any) -> float | None:
    if raw_prices is None:
        return None
    try:
        arr = json.loads(raw_prices) if isinstance(raw_prices, str) else raw_prices
        if isinstance(arr, list) and arr:
            val = float(arr[0])
            if 0.0 <= val <= 1.0:
                return round(val, 6)
    except Exception:
        return None
    return None


def _fetch_live_gamma_market_prices(
    cache_path: Path,
    *,
    now_utc: datetime,
    ttl_seconds: int = STATION_CACHE_TTL_SECONDS,
) -> dict[str, dict[str, Any]]:
    """Fetch active open Polymarket weather bucket YES prices (cached 30 min)."""
    cached = _read_json(cache_path)
    if isinstance(cached, dict) and cached.get("updated_at") and isinstance(cached.get("events_by_slug"), dict):
        try:
            ts = datetime.fromisoformat(str(cached["updated_at"]).replace("Z", "+00:00"))
            if (now_utc - ts.astimezone(timezone.utc)).total_seconds() < ttl_seconds:
                return cached["events_by_slug"]
        except ValueError:
            pass

    events_by_slug: dict[str, dict[str, Any]] = {}
    try:
        with httpx.Client(timeout=10.0, headers={"User-Agent": "AARS-Research/1.0"}) as client:
            for offset in (0, 100, 200):
                resp = client.get(
                    GAMMA_EVENTS_URL,
                    params={
                        "active": "true",
                        "closed": "false",
                        "tag_slug": "weather",
                        "limit": 100,
                        "offset": offset,
                        "order": "id",
                        "ascending": "false",
                    },
                )
                resp.raise_for_status()
                batch = resp.json()
                if not isinstance(batch, list):
                    break
                for ev in batch:
                    slug = str(ev.get("slug") or "")
                    if not slug.startswith("highest-temperature-in-"):
                        continue
                    if ev.get("closed") is True or ev.get("archived") is True:
                        continue
                    prices: dict[str, float] = {}
                    for m in ev.get("markets") or []:
                        if m.get("closed") is True or m.get("archived") is True:
                            continue
                        label = str(m.get("groupItemTitle") or m.get("question") or "").strip()
                        yp = _parse_yes_price(m.get("outcomePrices"))
                        if label and yp is not None:
                            prices[label] = yp
                    if prices:
                        events_by_slug[slug] = {
                            "event_id": str(ev.get("id") or ""),
                            "slug": slug,
                            "market_prices": prices,
                        }
                if len(batch) < 100:
                    break
    except Exception:
        if isinstance(cached, dict) and isinstance(cached.get("events_by_slug"), dict):
            return cached["events_by_slug"]
        return {}

    if events_by_slug:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "gamma_weather_market_prices_cache.v1",
            "updated_at": now_utc.isoformat(),
            "events_count": len(events_by_slug),
            "events_by_slug": events_by_slug,
        }
        tmp = cache_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        tmp.replace(cache_path)
    return events_by_slug


def _load_hour_ledger_keys(ledger_path: Path, capture_hour_utc: str) -> set[tuple[str, str, str]]:
    """Load dedup keys for `capture_hour_utc` in O(1) via sidecar index, with tail-scan fallback."""
    index_path = ledger_path.with_name(f"{ledger_path.stem}_index.json")
    if index_path.exists():
        try:
            idx = json.loads(index_path.read_text(encoding="utf-8"))
            if idx.get("capture_hour_utc") == capture_hour_utc and isinstance(idx.get("keys"), list):
                return {
                    (str(item[0]), str(item[1]), capture_hour_utc)
                    for item in idx["keys"]
                    if isinstance(item, list) and len(item) >= 2
                }
        except Exception:
            pass

    existing_keys: set[tuple[str, str, str]] = set()
    if ledger_path.exists():
        size = ledger_path.stat().st_size
        # Tail-scan last 256 KiB (covers >100 rows even with full shadow arrays) instead of full-file parse.
        tail_bytes = 256 * 1024
        with ledger_path.open("rb") as fh:
            if size > tail_bytes:
                fh.seek(size - tail_bytes)
                fh.readline()  # discard partial leading line
            chunk = fh.read().decode("utf-8", errors="ignore")
        for line in chunk.splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                if str(rec.get("capture_hour_utc") or "") == capture_hour_utc:
                    existing_keys.add(
                        (
                            str(rec.get("station_code") or ""),
                            str(rec.get("target_date") or ""),
                            capture_hour_utc,
                        )
                    )
            except Exception:
                continue
    return existing_keys


def _save_hour_ledger_keys(
    ledger_path: Path,
    capture_hour_utc: str,
    keys: set[tuple[str, str, str]],
) -> None:
    index_path = ledger_path.with_name(f"{ledger_path.stem}_index.json")
    payload = {
        "schema_version": "forward_forecast_ledger_index.v1",
        "capture_hour_utc": capture_hour_utc,
        "keys": sorted([k[0], k[1]] for k in keys if k[2] == capture_hour_utc),
    }
    tmp = index_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.replace(index_path)


def _append_forward_forecast_ledger(
    ledger_path: Path,
    station_evaluations: list[dict[str, Any]],
    specs_by_code: dict[str, dict[str, Any]],
    gamma_by_slug: dict[str, dict[str, Any]],
    *,
    now_utc: datetime,
) -> int:
    """Append pre-settlement forecast + live market price snapshot, deduplicated by (station, target_date, hour_utc)."""
    capture_hour_utc = now_utc.strftime("%Y-%m-%dT%H:00:00Z")
    existing_keys = _load_hour_ledger_keys(ledger_path, capture_hour_utc)

    new_rows: list[dict[str, Any]] = []
    for ev in station_evaluations:
        code = str(ev.get("station_code") or "").upper()
        target_date = str(ev.get("target_date") or "")
        if not code or not target_date:
            continue
        key = (code, target_date, capture_hour_utc)
        if key in existing_keys:
            continue

        spec = specs_by_code.get(code) or {}
        tz_name = str(spec.get("tz_name") or "UTC")
        city_slug = str(spec.get("city_slug") or "")
        slug = _format_gamma_temp_slug(city_slug, target_date) if city_slug else ""
        gamma_entry = gamma_by_slug.get(slug) or {}
        total_sigma_c = ev.get("total_sigma_c")
        if total_sigma_c is None and isinstance(ev.get("sigma_components"), dict):
            total_sigma_c = ev["sigma_components"].get("sigma_total_c")

        row = {
            "schema_version": "forward_forecast_ledger.v1",
            "captured_at_utc": now_utc.isoformat(),
            "capture_hour_utc": capture_hour_utc,
            "station_code": code,
            "target_date": target_date,
            "tz_name": tz_name,
            "bucket_unit": ev.get("bucket_unit", "celsius"),
            "bucket_mapping": ev.get("bucket_mapping", "half_int_round"),
            "best_match_used": False,
            "corrected_mean_c": ev.get("corrected_mean_c"),
            "total_sigma_c": total_sigma_c,
            "regime_flag": ev.get("regime_flag"),
            "observed_max_so_far": ev.get("observed_max_so_far"),
            "truncation_applied": bool(ev.get("truncation_applied", False)),
            "buckets": ev.get("buckets") or [],
            "baseline_1_probs": ev.get("baseline_1_probs") or ev.get("buckets") or [],
            "candidate_2_shadow_probs": ev.get("candidate_2_shadow_probs") or [],
            "step2_gate_applied": bool(ev.get("step2_gate_applied", False)),
            "step2_hour_bucket": ev.get("step2_hour_bucket"),
            "step2_fallback_reason": ev.get("step2_fallback_reason"),
            "upper_tail_floor_applied": bool(ev.get("upper_tail_floor_applied", False)),
            "candidate_3_mos_taf_shadow_probs": ev.get("candidate_3_mos_taf_shadow_probs") or [],
            "mos_prior_applied": bool(ev.get("mos_prior_applied", False)),
            "taf_mean_fusion_applied": bool(ev.get("taf_mean_fusion_applied", False)),
            "mos_taf_corrected_mean_c": ev.get("mos_taf_corrected_mean_c"),
            "mos_taf_sigma_c": ev.get("mos_taf_sigma_c"),
            "mos_fallback_reason": ev.get("mos_fallback_reason"),
            "event_id": gamma_entry.get("event_id") or None,
            "slug": slug or None,
            "market_prices": gamma_entry.get("market_prices") or {},
        }
        new_rows.append(row)
        existing_keys.add(key)

    if new_rows:
        ledger_path.parent.mkdir(parents=True, exist_ok=True)
        with ledger_path.open("a", encoding="utf-8") as fh:
            for row in new_rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        _save_hour_ledger_keys(ledger_path, capture_hour_utc, existing_keys)
    return len(new_rows)


def run_p1_pipeline_cycle(
    platform_root: Path,
    *,
    now_utc: datetime | None = None,
    allow_live_klga_fetch: bool = False,
    allow_live_multisite_fetch: bool = False,
    allow_live_intraday_obs: bool = False,
    allow_live_gamma_prices: bool = False,
    record_forward_ledger: bool = True,
    intraday_obs_by_station: dict[str, dict[str, Any]] | None = None,
    gamma_prices_by_slug: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    rules_dir = platform_root / "weather-rules-research" / "data" / "outputs"
    comp_dir = platform_root / "weather-comparison-engine" / "data" / "outputs"
    comp_dir.mkdir(parents=True, exist_ok=True)

    verified_specs = _load_verified_station_specs()
    specs_by_code = {s["station_code"]: s for s in verified_specs}
    step2_manifest = load_step2_gate_manifest()
    mos_priors = load_station_mos_priors()

    snapshots_by_code: dict[str, dict[str, Any]] = {}
    active_specs: list[dict[str, Any]] = []

    to_fetch: list[tuple[dict[str, Any], Path]] = []
    for spec in verified_specs:
        code = spec["station_code"]
        cache_path = rules_dir / f"{code.lower()}_taf_bias_snapshot.json"
        if code == "ZSPD":
            snap = _read_json(cache_path)
            if isinstance(snap, dict) and snap.get("forward_outlook"):
                snapshots_by_code[code] = snap
            elif allow_live_multisite_fetch:
                to_fetch.append((spec, cache_path))
        elif allow_live_multisite_fetch or (allow_live_klga_fetch and code == "KLGA"):
            to_fetch.append((spec, cache_path))
        else:
            snap = _read_json(cache_path)
            if isinstance(snap, dict) and snap.get("forward_outlook"):
                snapshots_by_code[code] = snap

    if to_fetch:
        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = {
                pool.submit(fetch_station_explicit_snapshot, spec, cache_path, now_utc=now): spec["station_code"]
                for spec, cache_path in to_fetch
            }
            for fut, code in futs.items():
                try:
                    snap = fut.result()
                except Exception:
                    snap = None
                if isinstance(snap, dict) and snap.get("forward_outlook"):
                    snapshots_by_code[code] = snap

    for spec in verified_specs:
        if spec["station_code"] in snapshots_by_code:
            active_specs.append(spec)

    obs_map = dict(intraday_obs_by_station or {})
    if allow_live_intraday_obs and not obs_map and active_specs:
        obs_map = _fetch_live_intraday_obs_map(active_specs, now=now)

    gamma_map = dict(gamma_prices_by_slug or {})
    if allow_live_gamma_prices and not gamma_map and active_specs:
        gamma_map = _fetch_live_gamma_market_prices(
            comp_dir / "gamma_weather_market_prices_cache.json",
            now_utc=now,
        )

    training_events: list[dict[str, Any]] = []
    seen_event_keys: set[tuple[str, str]] = set()
    for src_path in (comp_dir / "forward_eval_samples.jsonl", comp_dir / "training_samples.jsonl"):
        if not src_path.exists():
            continue
        for line in src_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            sc = str(row.get("station_code") or row.get("station_id") or "").upper()
            td = str(row.get("target_date") or row.get("event_date") or "")
            if sc and td:
                if (sc, td) in seen_event_keys:
                    continue
                seen_event_keys.add((sc, td))
            training_events.append(row)

    station_evaluations: list[dict[str, Any]] = []
    for spec in active_specs:
        code = spec["station_code"]
        bucket_mode = str(spec.get("bucket_mode") or ("fahrenheit_2f" if spec.get("unit") == "fahrenheit" else "celsius_1c"))
        bucket_mapping = str(spec.get("bucket_mapping") or "half_int_round")
        tz_name = str(spec.get("tz_name") or "UTC")
        station_evaluations.extend(
            _evaluate_station_snapshot(
                snapshots_by_code[code],
                default_station_code=code,
                bucket_mode=bucket_mode,
                tz_name=tz_name,
                now=now,
                bucket_mapping=bucket_mapping,
                intraday_obs_by_station=obs_map,
                step2_manifest=step2_manifest,
                mos_priors=mos_priors,
            )
        )

    ledger_appended = 0
    if record_forward_ledger and station_evaluations:
        ledger_appended = _append_forward_forecast_ledger(
            comp_dir / "forward_forecast_ledger.jsonl",
            station_evaluations,
            specs_by_code,
            gamma_map,
            now_utc=now,
        )

    stations_evaluated = list(dict.fromkeys(ev["station_code"] for ev in station_evaluations))
    primary_regime = station_evaluations[0]["regime_flag"] if station_evaluations else "NO_EXPLICIT_FORECAST"

    family_gates = {
        fam: evaluate_family_graduation_and_breaker(training_events, market_family=fam)
        for fam in ("station_temperature", "global_temperature_index", "sea_ice_extent")
    }
    station_cal_mode = family_gates["station_temperature"]["deployment_mode"]
    step2_shadow_active = sum(1 for e in station_evaluations if e.get("step2_gate_applied"))
    mos_taf_shadow_active = sum(
        1 for e in station_evaluations if e.get("mos_prior_applied") or e.get("taf_mean_fusion_applied")
    )

    status_payload = {
        "schema_version": "p1_pipeline_status.v5",
        "generated_at": now.isoformat(),
        "best_match_used": False,
        "stations_evaluated": stations_evaluated,
        "stations_count": len(stations_evaluated),
        "regime_flag": primary_regime,
        "calibration_mode": station_cal_mode,
        "live_execution_authorized": False,
        "intraday_truncation_enabled": True,
        "step2_shadow_only_enabled": True,
        "step2_shadow_active_count": step2_shadow_active,
        "mos_taf_shadow_only_enabled": True,
        "mos_taf_shadow_active_count": mos_taf_shadow_active,
        "forward_ledger_appended": ledger_appended,
        "gamma_live_events_cached": len(gamma_map),
        "station_evaluations": station_evaluations,
        "family_graduation_gates": family_gates,
    }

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
    parser = argparse.ArgumentParser(description="Run integrated P0/P1/P2 main pipeline cycle (all VERIFIED_ORACLE stations).")
    parser.add_argument("--platform-root", type=Path, default=DEFAULT_PLATFORM_ROOT)
    parser.add_argument("--no-live-multisite", action="store_true", help="Disable live Open-Meteo/TAF fetch for non-ZSPD stations")
    parser.add_argument("--no-live-intraday-obs", action="store_true", help="Disable live intraday METAR truncation fetch")
    parser.add_argument("--no-live-gamma-prices", action="store_true", help="Disable live Polymarket Gamma bucket price fetch")
    args = parser.parse_args()
    res = run_p1_pipeline_cycle(
        args.platform_root,
        allow_live_multisite_fetch=not args.no_live_multisite,
        allow_live_intraday_obs=not args.no_live_intraday_obs,
        allow_live_gamma_prices=not args.no_live_gamma_prices,
    )
    trunc_count = sum(1 for e in res["station_evaluations"] if e.get("truncation_applied"))
    print(
        f"[p1-pipeline] stations({res['stations_count']})={res['stations_evaluated']} "
        f"best_match_used={res['best_match_used']} regime_flag={res['regime_flag']} "
        f"calibration_mode={res['calibration_mode']} wal={res['wal_journal_mode']} "
        f"evals={len(res['station_evaluations'])} truncated={trunc_count} "
        f"step2_shadow={res['step2_shadow_active_count']} "
        f"ledger_new={res['forward_ledger_appended']} gamma_events={res['gamma_live_events_cached']} "
        f"live_exec={res['live_execution_authorized']}"
    )


if __name__ == "__main__":
    main()
