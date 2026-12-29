from __future__ import annotations

from datetime import datetime, timezone

from weather_rules_research.official_obs import (
    build_taf_bias_snapshot,
    compute_rolling_station_bias,
    parse_taf_max_temps,
)


def test_parse_taf_max_temps_handles_positive_and_negative_temperatures() -> None:
    raw_taf = (
        "TAF ZSPD 290306Z 2906/3012 07004MPS 8000 SCT030 "
        "TX12/2906Z TX12/3006Z TXM02/3106Z TN05/2922Z"
    )
    entries = parse_taf_max_temps(
        raw_taf,
        reference_utc=datetime(2026, 12, 29, 10, 0, tzinfo=timezone.utc),
    )

    assert len(entries) == 3
    assert [(e["local_date"], e["taf_max_c"]) for e in entries] == [
        ("2026-12-29", 12.0),
        ("2026-12-30", 12.0),
        ("2026-12-31", -2.0),
    ]


def test_compute_rolling_station_bias_and_taf_divergence_flag() -> None:
    # Build 2 complete local days (24 obs/day) where forecast is systematically -1.0 C cold
    metar_rows = []
    for day, max_temp in ((27, 5.0), (28, 11.0)):
        for hour in range(24):
            # Local Asia/Shanghai hours -> subtract 8h for UTC
            utc_hour = hour - 8
            utc_day = day
            if utc_hour < 0:
                utc_hour += 24
                utc_day -= 1
            metar_rows.append(
                {
                    "reportTime": f"2026-12-{utc_day:02d}T{utc_hour:02d}:00:00Z",
                    "temp": max_temp if hour == 14 else max_temp - 3.0,
                }
            )

    hist_payload = {
        "daily": {
            "time": ["2026-12-27", "2026-12-28"],
            "temperature_2m_max": [4.0, 10.0],
        }
    }
    fwd_payload = {
        "daily": {
            "time": ["2026-12-29", "2026-12-30"],
            "temperature_2m_max": [10.0, 14.0],
            "temperature_2m_min": [2.0, 5.5],
        }
    }
    taf_rows = [
        {
            "issueTime": "2026-12-29T03:06:00Z",
            "rawTAF": "TAF ZSPD 290306Z 2906/3012 TX12/2906Z TX12/3006Z",
        }
    ]

    bias = compute_rolling_station_bias(metar_rows, hist_payload)
    assert bias["days_evaluated"] == 2
    assert bias["mean_bias_c"] == -1.0
    assert bias["mae_c"] == 1.0
    assert bias["within_1c_hit_rate"] == 1.0

    snap = build_taf_bias_snapshot(
        metar_rows=metar_rows,
        taf_rows=taf_rows,
        historical_forecast_payload=hist_payload,
        forward_forecast_payload=fwd_payload,
        fetched_at=datetime(2026, 12, 29, 10, 0, tzinfo=timezone.utc),
    )
    assert snap["best_match_used"] is False
    assert snap["source_divergence_detected"] is True
    day30 = [d for d in snap["forward_outlook"] if d["local_date"] == "2026-12-30"][0]
    assert day30["grid_forecast_max_c"] == 14.0
    assert day30["regime_flag"] == "NO_TRADE_REGIME_DIVERGENCE"
    assert day30["applied_bias_c"] == 0.0
    assert day30["bias_corrected_max_c"] == 14.0
    assert day30["taf_max_c"] == 12.0
    assert day30["taf_vs_grid_gap_c"] == -2.0
    assert day30["source_divergence_flag"] is True
