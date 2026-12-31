from __future__ import annotations

from decimal import Decimal
from pathlib import Path

from weather_rules_research.official_obs.oracle_settlement_pipeline import (
    archive_daily_raw_metar,
    load_oracle_spec,
    parse_raw_metar_line,
    reconcile_dual_track_settlement,
    round_polymarket_celsius,
)


def test_polymarket_decimal_rounding_avoids_bankers_rounding() -> None:
    # Exact half values must round UP toward +infinity (never Python's banker's round)
    assert round_polymarket_celsius(Decimal("12.5")) == 13
    assert round_polymarket_celsius(Decimal("13.5")) == 14
    assert round_polymarket_celsius(Decimal("16.5")) == 17
    assert round_polymarket_celsius(Decimal("13.9")) == 14
    assert round_polymarket_celsius(Decimal("17.4")) == 17
    assert round_polymarket_celsius(Decimal("-1.7")) == -2
    assert round_polymarket_celsius(Decimal("-8.5")) == -8


def test_parse_raw_metar_excludes_speci_and_parses_t_group_and_body_integer() -> None:
    assert parse_raw_metar_line("SPECI ZSPD 290615Z 04004MPS 12/03 Q1028") is None

    t_pos = parse_raw_metar_line("METAR KLGA 290651Z 04005KT 10SM CLR 14/13 A3010 RMK T01390133")
    assert t_pos is not None
    assert t_pos["precision_source"] == "t_group_0.1c"
    assert t_pos["temp_c"] == Decimal("13.9")
    assert t_pos["rounded_c"] == 14

    t_neg = parse_raw_metar_line("METAR KLGA 290651Z 04005KT 10SM CLR M02/M02 A3010 RMK T10171022")
    assert t_neg is not None
    assert t_neg["precision_source"] == "t_group_0.1c"
    assert t_neg["temp_c"] == Decimal("-1.7")
    assert t_neg["rounded_c"] == -2

    body_zspd = parse_raw_metar_line("METAR ZSPD 290600Z 04004MPS CAVOK 11/03 Q1028 NOSIG")
    assert body_zspd is not None
    assert body_zspd["precision_source"] == "body_integer_1c"
    assert body_zspd["temp_c"] == Decimal("11")
    assert body_zspd["rounded_c"] == 11

    body_neg = parse_raw_metar_line("METAR ZSPD 262200Z 34003MPS CAVOK M01/M05 Q1030 NOSIG")
    assert body_neg is not None
    assert body_neg["temp_c"] == Decimal("-1")
    assert body_neg["rounded_c"] == -1


def test_oracle_spec_blocks_unverified_stations() -> None:
    zspd = load_oracle_spec("ZSPD")
    assert zspd["verification_status"] == "VERIFIED_ORACLE"
    assert zspd["eligible_for_training"] is True

    hko = load_oracle_spec("HKO")
    assert hko["verification_status"] == "VERIFIED_ORACLE"
    assert hko["eligible_for_training"] is True

    unknown = load_oracle_spec("ZZZZ")
    assert unknown["verification_status"] == "UNVERIFIED_ORACLE"
    assert unknown["eligible_for_training"] is False


def test_append_only_archive_and_peak_window_completeness(tmp_path: Path) -> None:
    # Local 11:00..17:00 Asia/Shanghai == UTC 03:00..09:00 (7 hours)
    complete_lines = [
        f"METAR ZSPD 29{h:02d}00Z 04004MPS CAVOK {10 if h != 6 else 11}/03 Q1028"
        for h in range(3, 10)
    ]
    meta = archive_daily_raw_metar(
        station_code="ZSPD",
        local_date="2026-12-29",
        raw_lines=complete_lines,
        archive_dir=tmp_path,
    )
    assert meta["obs_quality_status"] == "COMPLETE_OBS"
    assert meta["missing_peak_hours"] == 0
    assert meta["physical_rounded_c"] == 11
    assert len(meta["sha256"]) == 64
    assert meta["archive_action"] == "archived"

    # Second call on same date must preserve sealed archive (append-only)
    second = archive_daily_raw_metar(
        station_code="ZSPD",
        local_date="2026-12-29",
        raw_lines=["METAR ZSPD 290600Z 04004MPS CAVOK 99/03 Q1028"],
        archive_dir=tmp_path,
    )
    assert second["archive_action"] == "already_sealed"
    assert second["physical_rounded_c"] == 11

    # Missing >2 peak hours triggers INCOMPLETE_OBS
    sparse_lines = [
        "METAR ZSPD 290300Z 04004MPS CAVOK 09/03 Q1028",
        "METAR ZSPD 290600Z 04004MPS CAVOK 11/03 Q1028",
    ]
    sparse_meta = archive_daily_raw_metar(
        station_code="ZSPD",
        local_date="2026-12-30",
        raw_lines=sparse_lines,
        archive_dir=tmp_path,
    )
    assert sparse_meta["obs_quality_status"] == "INCOMPLETE_OBS"
    assert sparse_meta["missing_peak_hours"] == 5


def test_dual_track_reconciler_verified_vs_quarantined_vs_unverified() -> None:
    zspd = load_oracle_spec("ZSPD")
    ok = reconcile_dual_track_settlement(
        oracle_spec=zspd,
        physical_max_c=Decimal("12.5"),
        gamma_winning_bucket_c=13,
    )
    assert ok["label_status"] == "VERIFIED_LABEL"
    assert ok["eligible_for_training"] is True

    mismatch = reconcile_dual_track_settlement(
        oracle_spec=zspd,
        physical_max_c=Decimal("12.5"),
        gamma_winning_bucket_c=12,
    )
    assert mismatch["label_status"] == "QUARANTINED_ORACLE_MISMATCH"
    assert mismatch["eligible_for_training"] is False

    unverified = reconcile_dual_track_settlement(
        oracle_spec=load_oracle_spec("ZZZZ"),
        physical_max_c=Decimal("20.0"),
        gamma_winning_bucket_c=20,
    )
    assert unverified["label_status"] == "UNVERIFIED_ORACLE"
    assert unverified["eligible_for_training"] is False


def test_rounding_mode_enum_and_klga_verified_fahrenheit_conversion() -> None:
    from weather_rules_research.official_obs.oracle_settlement_pipeline import (
        convert_and_round_oracle_temp,
        round_by_oracle_mode,
    )

    # Explicit contrast on negative half value -8.5
    assert round_by_oracle_mode(Decimal("-8.5"), "half_towards_pos_inf") == -8
    assert round_by_oracle_mode(Decimal("-8.5"), "half_away_from_zero") == -9

    # Polymarket KLGA official rule example: 18.3C -> 64.94F -> 65F
    klga = load_oracle_spec("KLGA")
    assert klga["verification_status"] == "VERIFIED_ORACLE"
    assert klga["unit"] == "fahrenheit"
    assert convert_and_round_oracle_temp(Decimal("18.3"), unit="fahrenheit", rounding_mode="half_towards_pos_inf") == 65

    rec = reconcile_dual_track_settlement(
        oracle_spec=klga,
        physical_max_c=Decimal("18.3"),
        gamma_winning_bucket_c=65,
    )
    assert rec["label_status"] == "VERIFIED_LABEL"
    assert rec["eligible_for_training"] is True


def test_wave1_and_wave2_20_verified_stations_have_complete_oracle_metadata() -> None:
    expected = (
        "ZSPD", "KLGA", "HKO",
        "ZBAA", "RJTT", "RKSI", "WSSS", "EGLC", "KORD", "KMIA",
        "ZGGG", "ZGSZ", "ZUUU", "ZHHH", "KLAX", "KSEA", "KDEN", "KATL", "LFPB", "SAEZ",
    )
    for code in expected:
        spec = load_oracle_spec(code)
        assert spec["verification_status"] == "VERIFIED_ORACLE"
        assert spec["eligible_for_training"] is True
        assert spec.get("city_slug")
        assert spec.get("tz_name")
        assert spec.get("lat") is not None and spec.get("lon") is not None
        assert spec.get("unit") in {"celsius", "fahrenheit"}
        if code == "HKO":
            assert spec.get("forbid_metar_fallback") is True
            assert spec.get("bucket_mapping") == "floor_0.1c_bucket"
        else:
            assert spec.get("rounding_mode") == "half_towards_pos_inf"
            assert spec.get("exclude_speci") is True

