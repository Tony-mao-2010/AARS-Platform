"""CLI runner for TASK-20261230-003 offline Homleid + EMOS Purged Walk-Forward backtest."""
from __future__ import annotations

import argparse
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from weather_comparison_engine.probability.station_bucket_engine import (
    QUANTIZATION_VARIANCE_WHOLE_C,
    apply_observed_lower_bound_truncation,
    integrate_discrete_buckets,
)
from weather_comparison_engine.research.intraday_emos_homleid_backtest import (
    STATION_META,
    build_station_buckets,
    compute_max_distribution_buckets,
    evaluate_go_no_go_decision,
    fetch_and_cache_station_hourly_dataset,
    homleid_remaining_forecast_c,
    run_purged_walk_forward_backtest,
)


def replay_zspd_2026_12_30_1500(fitted_params: dict[str, float]) -> dict[str, Any]:
    """Post-hoc replay of 2026-12-30 15:00 UTC+8 ZSPD (10 consecutive 11°C METARs vs Polymarket 11°C=87.9%)."""
    with httpx.Client(timeout=15.0) as client:
        om = client.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": 31.1443,
                "longitude": 121.8083,
                "hourly": "temperature_2m",
                "models": "ecmwf_ifs025,gfs_seamless",
                "timezone": "Asia/Shanghai",
                "start_date": "2026-12-30",
                "end_date": "2026-12-30",
            },
        ).json()["hourly"]
    ec_h = {int(t.split("T")[1].split(":")[0]): float(v) for t, v in zip(om["time"], om["temperature_2m_ecmwf_ifs025"]) if v is not None}
    gf_h = {int(t.split("T")[1].split(":")[0]): float(v) for t, v in zip(om["time"], om["temperature_2m_gfs_seamless"]) if v is not None}
    mean_h = {h: (ec_h[h] + gf_h[h]) / 2.0 for h in sorted(set(ec_h) & set(gf_h))}

    nwp_daily_max = (max(ec_h.values()) + max(gf_h.values())) / 2.0
    spread_day = abs(max(ec_h.values()) - max(gf_h.values())) / 2.0
    sigma_day = math.sqrt((1.2 ** 2) + (spread_day ** 2) + QUANTIZATION_VARIANCE_WHOLE_C)
    grid = build_station_buckets(nwp_daily_max, "celsius")

    b0 = integrate_discrete_buckets(nwp_daily_max, sigma_day, grid)
    b1 = apply_observed_lower_bound_truncation(b0, locked_min_settled_value=11, unit="celsius")["buckets"]

    rem_mean_c, bias_15 = homleid_remaining_forecast_c(
        mean_h,
        eval_hour=15,
        obs_temp_c=11.0,
        alpha=float(fitted_params.get("alpha", 0.35)),
    )
    rem_hours = [h for h in range(16, 24) if h in ec_h and h in gf_h]
    spread_rem = abs(max(ec_h[h] for h in rem_hours) - max(gf_h[h] for h in rem_hours)) / 2.0 if rem_hours else 0.0
    rem_var = max(
        0.04,
        float(fitted_params.get("c0", 0.25))
        + float(fitted_params.get("c1", 0.5)) * (spread_rem ** 2)
        + float(fitted_params.get("c2", 1.0)) * (8.0 / 24.0),
    )
    b2 = compute_max_distribution_buckets(
        grid,
        rem_mean_c=rem_mean_c,
        rem_sigma_c=math.sqrt(rem_var),
        locked_min_settled=11,
        unit="celsius",
    )

    return {
        "case": "ZSPD 2026-12-30 15:00 UTC+8 (10 consecutive 11C routine METARs)",
        "polymarket_live_1516": {"<=10C": 0.0005, "11C": 0.8790, "12C": 0.1250, "13C": 0.0085},
        "nwp_1500_c": round(mean_h.get(15, nwp_daily_max), 2),
        "nowcast_bias_1500_c": round(bias_15, 2),
        "homleid_rem_peak_c": round(rem_mean_c, 2),
        "emos_rem_sigma_c": round(math.sqrt(rem_var), 3),
        "baseline_0": {b["label"]: b["probability"] for b in b0},
        "baseline_1": {b["label"]: b["probability"] for b in b1},
        "candidate_2": {b["label"]: b["probability"] for b in b2},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TASK-20261230-003 offline Homleid + EMOS backtest.")
    parser.add_argument("--start-date", default="2026-01-01")
    parser.add_argument("--end-date", default="2026-12-29")
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "research_backtest",
    )
    args = parser.parse_args()

    station_reports: dict[str, Any] = {}
    dataset_stats: dict[str, Any] = {}
    alpha_sensitivity: dict[str, dict[str, Any]] = {}

    for idx, stn in enumerate(("ZSPD", "KLGA")):
        if idx > 0:
            time.sleep(3)
        days, stats = fetch_and_cache_station_hourly_dataset(
            stn,
            start_date=args.start_date,
            end_date=args.end_date,
            cache_dir=args.cache_dir,
        )
        dataset_stats[stn] = stats
        station_reports[stn] = run_purged_walk_forward_backtest(
            days,
            station_code=stn,
            unit=STATION_META[stn]["unit"],
            min_train_days=90,
            refit_step_days=30,
            purge_gap_days=1,
        )

        # Alpha sensitivity sweep on 15:00 local hour
        sens: dict[str, Any] = {}
        for alpha in (0.10, 0.20, 0.35, 0.50):
            rep_a = run_purged_walk_forward_backtest(
                days,
                station_code=stn,
                unit=STATION_META[stn]["unit"],
                min_train_days=90,
                refit_step_days=30,
                purge_gap_days=1,
                fixed_alpha=alpha,
            )
            sens[str(alpha)] = {
                "12:00": rep_a["metrics_by_hour"]["12:00"]["candidate_2"],
                "15:00": rep_a["metrics_by_hour"]["15:00"]["candidate_2"],
                "18:00": rep_a["metrics_by_hour"]["18:00"]["candidate_2"],
            }
        alpha_sensitivity[stn] = sens

    go_no_go = evaluate_go_no_go_decision(station_reports)
    zspd_15_params = station_reports["ZSPD"]["metrics_by_hour"]["15:00"]["last_fitted_params"]
    zspd_replay = replay_zspd_2026_12_30_1500(zspd_15_params)

    report = {
        "schema_version": "intraday_emos_homleid_backtest.v1",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "hko_hourly_availability": "NO_PUBLIC_REPRODUCIBLE_HISTORICAL_HOURLY_OFFICIAL_SOURCE (HKO Open Data exposes daily CLMMAXT/CLMTEMP and current-hour rhrread only; VHHH METAR strictly forbidden per OracleSpec)",
        "dataset_stats": dataset_stats,
        "station_reports": station_reports,
        "alpha_sensitivity": alpha_sensitivity,
        "zspd_2026_12_30_1500_replay": zspd_replay,
        "go_no_go": go_no_go,
    }
    out_path = args.cache_dir / "intraday_emos_backtest_report.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[emos-backtest] decision={go_no_go['decision']} out={out_path}")
    for stn, rep in station_reports.items():
        print(f"=== {stn} (valid_days={rep['total_valid_days']}, range={rep['date_range']}) ===")
        for h, m in rep["metrics_by_hour"].items():
            print(
                f"  {h} | B0 crps={m['baseline_0']['crps']:.4f} brier={m['baseline_0']['brier']:.4f} | "
                f"B1 crps={m['baseline_1']['crps']:.4f} brier={m['baseline_1']['brier']:.4f} | "
                f"C2 crps={m['candidate_2']['crps']:.4f} ({m['c2_vs_b1_crps_delta_pct']:+.2f}%) "
                f"brier={m['candidate_2']['brier']:.4f} ({m['c2_vs_b1_brier_delta_pct']:+.2f}%) "
                f"ece={m['candidate_2']['ece']:.4f}"
            )


if __name__ == "__main__":
    main()
