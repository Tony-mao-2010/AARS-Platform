"""Multisite daily append-only raw METAR archiver and 14-day Gamma dual-track reconciler (TASK-20261229-002 3.4).

Processes only VERIFIED_ORACLE stations from station_oracle_spec.yaml (ZSPD, KLGA; skips UNVERIFIED_ORACLE like HKO).
Strictly read-only on external public feeds (AWC METAR + Polymarket Gamma API).
"""
from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import yaml

from weather_rules_research.official_obs.oracle_settlement_pipeline import (
    DEFAULT_ORACLE_SPEC_PATH,
    archive_daily_raw_metar,
    load_oracle_spec,
    parse_raw_metar_line,
    reconcile_dual_track_settlement,
)

AWC_RAW_METAR_URL = "https://aviationweather.gov/api/data/metar"
GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"

STATION_CITY_SLUGS = {
    "ZSPD": "shanghai",
    "KLGA": "nyc",
}

_BUCKET_INT_RE = re.compile(r"(?P<neg>-?)(?P<val>\d+)\s*°\s*[CF]", re.IGNORECASE)
_BUCKET_RANGE_RE = re.compile(
    r"(?P<lo>-?\d+)\s*(?:°\s*[CF])?\s*(?:-|to)\s*(?P<hi>-?\d+)\s*°\s*[CF]",
    re.IGNORECASE,
)


def _extract_winning_bucket_value(event: dict[str, Any]) -> tuple[int | None, str | None]:
    """Identify the settled winning market bucket from a closed Gamma event."""
    for m in event.get("markets") or []:
        prices = m.get("outcomePrices")
        if isinstance(prices, str):
            try:
                prices = json.loads(prices)
            except Exception:
                prices = None
        if isinstance(prices, list) and len(prices) >= 1:
            try:
                yes_p = float(prices[0])
            except (TypeError, ValueError):
                continue
            if yes_p >= 0.99:
                label = str(m.get("groupItemTitle") or m.get("question") or "")
                rng = _BUCKET_RANGE_RE.search(label)
                if rng:
                    # For 2-degree Fahrenheit ranges like "44-45°F", return midpoint-checkable label
                    return int(rng.group("lo")), label
                single = _BUCKET_INT_RE.search(label)
                if single:
                    val = int(single.group("val"))
                    if single.group("neg") == "-":
                        val = -val
                    return val, label
    return None, None


def _bucket_matches_label(physical_val: int, label: str) -> bool:
    """Check if physical rounded integer falls inside a Gamma bucket label (single, range, or below/higher)."""
    lbl = label.lower()
    rng = _BUCKET_RANGE_RE.search(label)
    if rng:
        lo, hi = int(rng.group("lo")), int(rng.group("hi"))
        return lo <= physical_val <= hi
    single = _BUCKET_INT_RE.search(label)
    if not single:
        return False
    bound = int(single.group("val"))
    if single.group("neg") == "-":
        bound = -bound
    if "or below" in lbl or "or less" in lbl:
        return physical_val <= bound
    if "or higher" in lbl or "or above" in lbl or "or more" in lbl:
        return physical_val >= bound
    return physical_val == bound


def _group_raw_metar_by_local_date(
    raw_lines: list[str],
    *,
    tz_name: str,
    now_utc: datetime,
) -> dict[str, list[str]]:
    tz = ZoneInfo(tz_name)
    grouped: dict[str, list[str]] = defaultdict(list)
    for ln in raw_lines:
        parsed = parse_raw_metar_line(ln, exclude_speci=True)
        if not parsed or not parsed.get("obs_ddhhmmz"):
            continue
        ddhhmm = parsed["obs_ddhhmmz"]
        day = int(ddhhmm[0:2])
        hour = int(ddhhmm[2:4])
        minute = int(ddhhmm[4:6])
        # Resolve day against now_utc (handles previous month rollover within 14d window)
        year, month = now_utc.year, now_utc.month
        if day > now_utc.day + 2:
            month -= 1
            if month < 1:
                month = 12
                year -= 1
        try:
            obs_utc = datetime(year, month, day, hour, minute, tzinfo=timezone.utc)
        except ValueError:
            continue
        local_date = obs_utc.astimezone(tz).date().isoformat()
        grouped[local_date].append(ln)
    return dict(grouped)


def run_multisite_archive_and_reconcile(
    *,
    archive_dir: Path,
    report_path: Path,
    spec_path: Path = DEFAULT_ORACLE_SPEC_PATH,
    days_back: int = 14,
) -> dict[str, Any]:
    now_utc = datetime.now(timezone.utc)
    spec_data = yaml.safe_load(spec_path.read_text(encoding="utf-8")) or {}
    all_stations = list((spec_data.get("stations") or {}).keys())

    verified_stations = []
    skipped_unverified = []
    for code in all_stations:
        spec = load_oracle_spec(code, spec_path)
        if spec.get("verification_status") == "VERIFIED_ORACLE":
            verified_stations.append(spec)
        else:
            skipped_unverified.append(
                {
                    "station_code": code,
                    "verification_status": spec.get("verification_status"),
                    "reason": spec.get("unverified_reason") or "not_verified",
                }
            )

    station_results: dict[str, Any] = {}
    status_counts: Counter[str] = Counter()

    with httpx.Client(timeout=20.0, headers={"User-Agent": "AARS-Research/1.0"}) as client:
        for spec in verified_stations:
            code = spec["station_code"]
            tz_name = str(spec.get("tz_name") or "UTC")

            # Dedicated HKO Daily Extract path (NEVER uses AWC / VHHH METAR)
            if spec.get("fetcher_type") == "hko_daily_extract" or code == "HKO":
                from weather_rules_research.official_obs.hko_daily_extract_fetcher import (
                    run_hko_archive_and_reconcile,
                )

                try:
                    hko_res = run_hko_archive_and_reconcile(
                        archive_dir=archive_dir,
                        days_back=days_back,
                    )
                    for rec in hko_res.get("reconciled_days") or []:
                        status_counts[rec["label_status"]] += 1
                    station_results[code] = hko_res
                except Exception as exc:
                    station_results[code] = {"status": "fetch_error", "error": str(exc)}
                continue

            hours = min(days_back * 24, 336)  # 14 days = 336h (within AWC ~15d window)

            raw_lines: list[str] = []
            try:
                resp = client.get(
                    AWC_RAW_METAR_URL,
                    params={"ids": code, "format": "raw", "hours": hours},
                )
                resp.raise_for_status()
                raw_lines = [ln.strip() for ln in resp.text.splitlines() if ln.strip()]
            except Exception as exc:
                station_results[code] = {"status": "fetch_error", "error": str(exc)}
                continue

            by_date = _group_raw_metar_by_local_date(raw_lines, tz_name=tz_name, now_utc=now_utc)
            today_local = now_utc.astimezone(ZoneInfo(tz_name)).date()
            archived_days: list[dict[str, Any]] = []
            reconciled_days: list[dict[str, Any]] = []
            city_slug = spec.get("city_slug") or STATION_CITY_SLUGS.get(code)

            for offset in range(1, days_back + 1):
                target_d = today_local - timedelta(days=offset)
                date_str = target_d.isoformat()
                day_lines = by_date.get(date_str) or []
                if not day_lines:
                    continue

                meta = archive_daily_raw_metar(
                    station_code=code,
                    local_date=date_str,
                    raw_lines=day_lines,
                    archive_dir=archive_dir,
                    tz_name=tz_name,
                    min_unique_local_hours=18,
                )
                archived_days.append(
                    {
                        "local_date": date_str,
                        "obs_quality_status": meta["obs_quality_status"],
                        "routine_valid_count": meta["routine_valid_count"],
                        "physical_max_c": meta["physical_max_c"],
                        "sha256": meta["sha256"][:16],
                    }
                )

                # Dual-track reconciliation against closed Gamma event for that station-day
                if not city_slug:
                    continue
                month_name = target_d.strftime("%B").lower()
                slug = f"highest-temperature-in-{city_slug}-on-{month_name}-{target_d.day}-{target_d.year}"
                gamma_val: int | None = None
                gamma_label: str | None = None
                event_id: str | None = None
                try:
                    g_resp = client.get(GAMMA_EVENTS_URL, params={"slug": slug})
                    g_resp.raise_for_status()
                    evs = g_resp.json()
                    if isinstance(evs, list) and evs:
                        event_id = str(evs[0].get("id") or "")
                        gamma_val, gamma_label = _extract_winning_bucket_value(evs[0])
                except Exception:
                    pass

                if gamma_label is not None and meta["physical_max_c"] is not None:
                    # Use OracleSpec conversion + range-aware bucket matching
                    base_rec = reconcile_dual_track_settlement(
                        oracle_spec=spec,
                        physical_max_c=Decimal(meta["physical_max_c"]),
                        gamma_winning_bucket_c=gamma_val,
                        obs_quality_status=meta["obs_quality_status"],
                    )
                    phys_bucket = base_rec["physical_bucket_c"]
                    if (
                        base_rec["label_status"] == "QUARANTINED_ORACLE_MISMATCH"
                        and phys_bucket is not None
                        and _bucket_matches_label(phys_bucket, gamma_label)
                    ):
                        base_rec["label_status"] = "VERIFIED_LABEL"
                        base_rec["eligible_for_training"] = True
                        base_rec["reason"] = f"physical={phys_bucket}_contained_in_gamma_bucket:{gamma_label}"
                else:
                    base_rec = reconcile_dual_track_settlement(
                        oracle_spec=spec,
                        physical_max_c=Decimal(meta["physical_max_c"]) if meta["physical_max_c"] else None,
                        gamma_winning_bucket_c=None,
                        obs_quality_status=meta["obs_quality_status"],
                    )

                status_counts[base_rec["label_status"]] += 1
                reconciled_days.append(
                    {
                        "local_date": date_str,
                        "event_id": event_id,
                        "slug": slug,
                        "gamma_winning_label": gamma_label,
                        **base_rec,
                    }
                )

            station_results[code] = {
                "unit": spec.get("unit"),
                "tz_name": tz_name,
                "raw_metar_lines_fetched": len(raw_lines),
                "archived_days_count": len(archived_days),
                "reconciled_days_count": len(reconciled_days),
                "reconciled_days": reconciled_days,
            }

    total_reconciled = sum(status_counts.values())
    verified_count = status_counts.get("VERIFIED_LABEL", 0)
    report = {
        "schema_version": "multisite_reconciliation_report.v1",
        "generated_at": now_utc.isoformat(),
        "days_back": days_back,
        "verified_stations": [s["station_code"] for s in verified_stations],
        "skipped_unverified_stations": skipped_unverified,
        "status_distribution": dict(status_counts),
        "total_reconciled_station_days": total_reconciled,
        "verified_label_count": verified_count,
        "verified_label_ratio": round(verified_count / total_reconciled, 4) if total_reconciled else 0.0,
        "stations": station_results,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = report_path.with_name(f".{report_path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, report_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Archive raw METAR and run 14-day Gamma dual-track reconciliation.")
    parser.add_argument(
        "--archive-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "outputs" / "raw_metar_archive",
    )
    parser.add_argument(
        "--report-path",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "outputs" / "multisite_reconciliation_report.json",
    )
    parser.add_argument("--days-back", type=int, default=14)
    args = parser.parse_args()

    report = run_multisite_archive_and_reconcile(
        archive_dir=args.archive_dir,
        report_path=args.report_path,
        days_back=args.days_back,
    )
    print(
        f"[multisite-reconcile] stations={report['verified_stations']} "
        f"total={report['total_reconciled_station_days']} "
        f"dist={report['status_distribution']} "
        f"verified_ratio={report['verified_label_ratio']}"
    )


if __name__ == "__main__":
    main()
