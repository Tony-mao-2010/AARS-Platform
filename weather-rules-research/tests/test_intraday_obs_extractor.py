from __future__ import annotations

from datetime import datetime, timezone

from weather_rules_research.official_obs.intraday_obs_extractor import (
    extract_intraday_observed_max_from_raw_metar,
)


def test_zspd_extracts_today_routine_max_and_excludes_speci_and_cross_day() -> None:
    # 2026-12-30 15:00 Asia/Shanghai == 2026-12-30 07:00 UTC
    now_utc = datetime(2026, 12, 30, 7, 10, tzinfo=timezone.utc)
    raw_lines = [
        # Previous local day (2026-12-29 23:30 CST == 291530Z) -> must be ignored!
        "METAR ZSPD 291530Z 02003MPS CAVOK 14/06 Q1024 NOSIG",
        # Today routine 08:30 CST (300030Z) -> 9C
        "METAR ZSPD 300030Z 11004MPS CAVOK 09/06 Q1022 NOSIG",
        # Today routine 15:00 CST (300700Z) -> 11C
        "METAR ZSPD 300700Z 13002MPS CAVOK 11/09 Q1016 NOSIG",
        # Today SPECI spike -> 15C, MUST be excluded!
        "SPECI ZSPD 300710Z 13005MPS CAVOK 15/09 Q1015 NOSIG",
    ]
    res = extract_intraday_observed_max_from_raw_metar(
        "ZSPD",
        raw_lines,
        target_local_date="2026-12-30",
        now_utc=now_utc,
    )
    assert res["truncation_status"] == "OBSERVED_FLOOR_READY"
    assert res["locked_min_settled_value"] == 11
    assert res["observed_max_c"] == 11.0
    assert res["routine_obs_count"] == 2
    assert res["speci_excluded_count"] == 1


def test_klga_extracts_fahrenheit_rounded_t_group_and_excludes_speci() -> None:
    # 2026-12-30 10:00 America/New_York == 2026-12-30 15:00 UTC
    now_utc = datetime(2026, 12, 30, 15, 0, tzinfo=timezone.utc)
    raw_lines = [
        # T0044 = 4.4C = 39.92F -> half_towards_pos_inf = 40F
        "METAR KLGA 301451Z 31008KT 10SM FEW045 04/M03 A3010 RMK AO2 T00441033",
        # SPECI with 10.0C (50F) must be ignored
        "SPECI KLGA 301455Z 31012KT 10SM FEW045 10/M03 A3010 RMK AO2 T01001033",
    ]
    res = extract_intraday_observed_max_from_raw_metar(
        "KLGA",
        raw_lines,
        target_local_date="2026-12-30",
        now_utc=now_utc,
    )
    assert res["truncation_status"] == "OBSERVED_FLOOR_READY"
    assert res["unit"] == "fahrenheit"
    assert res["locked_min_settled_value"] == 40
    assert res["speci_excluded_count"] == 1


def test_hko_strictly_refuses_metar_truncation() -> None:
    now_utc = datetime(2026, 12, 30, 7, 10, tzinfo=timezone.utc)
    res = extract_intraday_observed_max_from_raw_metar(
        "HKO",
        ["METAR VHHH 300700Z 09008KT 9999 FEW020 21/14 Q1018 NOSIG"],
        target_local_date="2026-12-30",
        now_utc=now_utc,
    )
    assert res["truncation_status"] == "SKIPPED_NO_OFFICIAL_INTRADAY_SOURCE"
    assert res["locked_min_settled_value"] is None
    assert res["routine_obs_count"] == 0
