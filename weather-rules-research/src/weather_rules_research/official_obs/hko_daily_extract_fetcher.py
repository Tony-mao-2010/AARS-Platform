"""Dedicated Hong Kong Observatory (HKO) Daily Extract fetcher, append-only archiver, and Gamma reconciler.

Strictly fetches official HKO Daily Extract ("Absolute Daily Max (deg. C)") at exact 0.1°C precision
(rounding_mode_enum: none_0.1c_exact) from:
    https://www.weather.gov.hk/cis/dailyExtract/dailyExtract_{YYYYMM}.xml
which is the official backing dataset of https://www.weather.gov.hk/en/cis/climat.htm.

NEVER falls back to AWC / VHHH airport METAR.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import date, datetime, timedelta, timezone
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import httpx

HKO_DAILY_EXTRACT_URL_TEMPLATE = "https://www.weather.gov.hk/cis/dailyExtract/dailyExtract_{yyyymm}.xml"
GAMMA_EVENTS_URL = "https://gamma-api.polymarket.com/events"

_BUCKET_INT_RE = re.compile(r"(?P<neg>-?)(?P<val>\d+)\s*°\s*C", re.IGNORECASE)


def build_hko_daily_extract_url(year: int, month: int) -> str:
    return HKO_DAILY_EXTRACT_URL_TEMPLATE.format(yyyymm=f"{year:04d}{month:02d}")


def parse_hko_daily_extract_payload(
    raw_text: str,
    *,
    year: int,
    month: int,
) -> dict[str, dict[str, Any]]:
    """Parse official HKO Daily Extract JSON payload into per-date exact 0.1°C records.

    Columns in HKO `dayData`:
      [0] Day ("01".."31")
      [1] Mean Pressure (hPa)
      [2] Absolute Daily Max Air Temperature (°C, exact 0.1°C)
      [3] Mean Air Temperature (°C)
      [4] Absolute Daily Min Air Temperature (°C)
    """
    payload = json.loads(raw_text)
    data_list = (payload.get("stn") or {}).get("data") or []
    records: dict[str, dict[str, Any]] = {}
    for block in data_list:
        block_month = int(block.get("month") or month)
        if block_month != month:
            continue
        for row in block.get("dayData") or []:
            if not isinstance(row, list) or len(row) < 3:
                continue
            day_token = str(row[0]).strip()
            if not day_token.isdigit():
                continue
            day_num = int(day_token)
            raw_max = str(row[2]).strip().replace("#", "").strip()
            if not raw_max or raw_max in {"***", "-", "N/A"}:
                continue
            try:
                max_dec = Decimal(raw_max)
            except InvalidOperation:
                continue
            local_date = f"{year:04d}-{month:02d}-{day_num:02d}"
            records[local_date] = {
                "station_code": "HKO",
                "local_date": local_date,
                "absolute_daily_max_c": float(max_dec),
                "absolute_daily_max_str": f"{max_dec:.1f}",
                "floor_bucket_c": math.floor(float(max_dec)),
                "rounding_mode": "none_0.1c_exact",
                "bucket_mapping": "floor_0.1c_bucket",
                "raw_row": row,
            }
    return records


def archive_hko_daily_extract_append_only(
    raw_text: str,
    *,
    year: int,
    month: int,
    archive_dir: Path,
    source_url: str,
    fetched_at_utc: datetime | None = None,
) -> dict[str, Any]:
    """Append-only archive of raw HKO Daily Extract payload with SHA-256 integrity hash."""
    now = (fetched_at_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    station_dir = archive_dir / "HKO"
    station_dir.mkdir(parents=True, exist_ok=True)

    raw_bytes = raw_text.encode("utf-8")
    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
    yyyymm = f"{year:04d}-{month:02d}"

    # Content-addressed immutable raw payload file (append-only: never overwrites different content)
    raw_file = station_dir / f"{yyyymm}.{raw_sha256[:12]}.raw.json"
    if not raw_file.exists():
        raw_file.write_bytes(raw_bytes)

    parsed = parse_hko_daily_extract_payload(raw_text, year=year, month=month)
    manifest_entry = {
        "station_code": "HKO",
        "month": yyyymm,
        "source_url": source_url,
        "fetched_at_utc": now.isoformat(),
        "raw_sha256": raw_sha256,
        "raw_bytes": len(raw_bytes),
        "raw_file": str(raw_file),
        "days_parsed": len(parsed),
    }

    # Append-only JSONL ledger of archive snapshots
    ledger_path = station_dir / "hko_archive_ledger.jsonl"
    existing_hashes: set[str] = set()
    if ledger_path.exists():
        for ln in ledger_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    existing_hashes.add(json.loads(ln).get("raw_sha256", ""))
                except json.JSONDecodeError:
                    pass
    if raw_sha256 not in existing_hashes:
        with ledger_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(manifest_entry, ensure_ascii=False) + "\n")

    return {
        "manifest": manifest_entry,
        "records": parsed,
    }


def fetch_hko_daily_extract_for_dates(
    target_dates: list[str],
    *,
    archive_dir: Path,
    client: httpx.Client | None = None,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Fetch and append-only archive HKO Daily Extract covering all target_dates."""
    months_needed = sorted({(int(d[0:4]), int(d[5:7])) for d in target_dates})
    all_records: dict[str, dict[str, Any]] = {}
    manifests: list[dict[str, Any]] = []

    owns_client = client is None
    http = client or httpx.Client(timeout=15.0, follow_redirects=True)
    try:
        for year, month in months_needed:
            url = build_hko_daily_extract_url(year, month)
            resp = http.get(url)
            resp.raise_for_status()
            archived = archive_hko_daily_extract_append_only(
                resp.text,
                year=year,
                month=month,
                archive_dir=archive_dir,
                source_url=url,
            )
            all_records.update(archived["records"])
            manifests.append(archived["manifest"])
    finally:
        if owns_client:
            http.close()

    return all_records, manifests


def hko_temp_matches_gamma_label(temp_c: float, label: str) -> bool:
    """Match exact 0.1°C HKO Daily Max against Polymarket HK bucket label.

    Empirically verified across 14/14 settled HK markets: Polymarket resolves integer
    label `k°C` to `[k.0, k.9]` (i.e. `math.floor(temp_c) == k`).
    """
    lbl = str(label or "").strip().lower()
    m = _BUCKET_INT_RE.search(label or "")
    if not m:
        return False
    bound = int(m.group("val"))
    if m.group("neg") == "-":
        bound = -bound
    floored = math.floor(float(temp_c))
    if "or below" in lbl or "or less" in lbl:
        return floored <= bound
    if "or higher" in lbl or "or above" in lbl or "or more" in lbl:
        return floored >= bound
    return floored == bound


def reconcile_hko_record_with_gamma(
    *,
    local_date: str,
    hko_record: dict[str, Any] | None,
    gamma_event: dict[str, Any] | None,
) -> dict[str, Any]:
    """Dual-track reconciliation between official HKO Daily Extract (0.1°C) and Gamma HK event."""
    if not hko_record or hko_record.get("absolute_daily_max_c") is None:
        return {
            "station_code": "HKO",
            "local_date": local_date,
            "label_status": "INCOMPLETE_OBS",
            "eligible_for_training": False,
            "reason": "missing_hko_daily_extract_record",
            "hko_max_c": None,
            "gamma_winning_label": None,
        }

    hko_max_c = float(hko_record["absolute_daily_max_c"])
    if not gamma_event or not gamma_event.get("closed"):
        return {
            "station_code": "HKO",
            "local_date": local_date,
            "event_id": (gamma_event or {}).get("id"),
            "label_status": "PENDING_GAMMA_SETTLEMENT",
            "eligible_for_training": False,
            "reason": "gamma_event_not_closed",
            "hko_max_c": hko_max_c,
            "gamma_winning_label": None,
        }

    winning_label = None
    for m in gamma_event.get("markets") or []:
        prices = m.get("outcomePrices")
        if isinstance(prices, str):
            try:
                prices = json.loads(prices)
            except json.JSONDecodeError:
                prices = None
        if isinstance(prices, list) and prices:
            try:
                if float(prices[0]) >= 0.99:
                    winning_label = str(m.get("groupItemTitle") or m.get("question") or "")
                    break
            except (TypeError, ValueError):
                continue

    if not winning_label:
        return {
            "station_code": "HKO",
            "local_date": local_date,
            "event_id": gamma_event.get("id"),
            "label_status": "PENDING_GAMMA_SETTLEMENT",
            "eligible_for_training": False,
            "reason": "gamma_winning_bucket_unresolved",
            "hko_max_c": hko_max_c,
            "gamma_winning_label": None,
        }

    if hko_temp_matches_gamma_label(hko_max_c, winning_label):
        return {
            "station_code": "HKO",
            "local_date": local_date,
            "event_id": gamma_event.get("id"),
            "slug": gamma_event.get("slug"),
            "hko_max_c": hko_max_c,
            "hko_floor_bucket_c": math.floor(hko_max_c),
            "gamma_winning_label": winning_label,
            "label_status": "VERIFIED_LABEL",
            "eligible_for_training": True,
            "reason": "hko_daily_extract_and_gamma_matched",
        }

    return {
        "station_code": "HKO",
        "local_date": local_date,
        "event_id": gamma_event.get("id"),
        "slug": gamma_event.get("slug"),
        "hko_max_c": hko_max_c,
        "hko_floor_bucket_c": math.floor(hko_max_c),
        "gamma_winning_label": winning_label,
        "label_status": "QUARANTINED_ORACLE_MISMATCH",
        "eligible_for_training": False,
        "reason": f"hko_max={hko_max_c}_floor={math.floor(hko_max_c)}_vs_gamma={winning_label}",
    }


def run_hko_archive_and_reconcile(
    *,
    archive_dir: Path,
    days_back: int = 14,
    today_hkt: date | None = None,
) -> dict[str, Any]:
    """Archive HKO Daily Extract and reconcile last `days_back` completed days against Gamma HK."""
    ref_day = today_hkt or datetime.now(timezone(timedelta(hours=8))).date()
    target_dates = [(ref_day - timedelta(days=i)).isoformat() for i in range(1, days_back + 1)]

    with httpx.Client(timeout=15.0, follow_redirects=True) as client:
        hko_records, manifests = fetch_hko_daily_extract_for_dates(
            target_dates,
            archive_dir=archive_dir,
            client=client,
        )
        reconciled_days: list[dict[str, Any]] = []
        for dstr in target_dates:
            dt = date.fromisoformat(dstr)
            slug = f"highest-temperature-in-hong-kong-on-{dt.strftime('%B').lower()}-{dt.day}-{dt.year}"
            gamma_event = None
            try:
                r = client.get(GAMMA_EVENTS_URL, params={"slug": slug})
                if r.status_code == 200:
                    evs = r.json()
                    if isinstance(evs, list) and evs:
                        gamma_event = evs[0]
            except Exception:
                gamma_event = None
            reconciled_days.append(
                reconcile_hko_record_with_gamma(
                    local_date=dstr,
                    hko_record=hko_records.get(dstr),
                    gamma_event=gamma_event,
                )
            )

    return {
        "station_code": "HKO",
        "unit": "celsius",
        "tz_name": "Asia/Hong_Kong",
        "rounding_mode": "none_0.1c_exact",
        "bucket_mapping": "floor_0.1c_bucket",
        "archive_manifests": manifests,
        "reconciled_days_count": len(reconciled_days),
        "reconciled_days": reconciled_days,
    }
