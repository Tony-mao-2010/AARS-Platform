from __future__ import annotations

from weather_comparison_engine.research.intraday_emos_homleid_backtest import (
    build_station_buckets,
    compute_max_distribution_buckets,
    evaluate_go_no_go_decision,
    homleid_remaining_forecast_c,
    run_purged_walk_forward_backtest,
)


def test_homleid_exponential_decay_shifts_near_hours_more_than_far_hours() -> None:
    hourly = {15: 13.0, 16: 12.8, 17: 12.0, 20: 10.0}
    # Observed 11.0C at 15:00 -> bias = -2.0C
    rem_peak_fast, bias = homleid_remaining_forecast_c(hourly, eval_hour=15, obs_temp_c=11.0, alpha=0.5)
    rem_peak_slow, _ = homleid_remaining_forecast_c(hourly, eval_hour=15, obs_temp_c=11.0, alpha=0.1)
    assert bias == -2.0
    # Slower decay carries more of the -2.0C cold bias into 16:00 -> lower remaining peak
    assert rem_peak_slow < rem_peak_fast < 12.8


def test_max_distribution_buckets_zeroes_infeasible_and_sums_to_one() -> None:
    grid = build_station_buckets(12.0, "celsius")
    probs = compute_max_distribution_buckets(
        grid,
        rem_mean_c=10.5,
        rem_sigma_c=0.6,
        locked_min_settled=11,
        unit="celsius",
    )
    pmap = {b["label"]: b["probability"] for b in probs}
    assert pmap["<=9C"] == 0.0
    assert pmap["10C"] == 0.0
    assert pmap["11C"] > 0.80
    assert abs(sum(pmap.values()) - 1.0) < 1e-6


def test_purged_walk_forward_runs_chronologically_and_evaluates_go_no_go() -> None:
    # Build 120 synthetic days with realistic diurnal curve + afternoon cold bias
    days = []
    for idx in range(120):
        d_str = f"2026-{(idx // 28) + 1:02d}-{(idx % 28) + 1:02d}"
        base = 10.0 + (idx % 10) * 0.5
        cold_shift = -1.2 if (idx % 2 == 0) else 0.4
        obs_h = {h: base + (3.0 if 12 <= h <= 14 else 1.0) + cold_shift for h in range(24)}
        ec_h = {h: base + (3.0 if 12 <= h <= 14 else 1.0) for h in range(24)}
        gf_h = {h: base + (3.2 if 12 <= h <= 14 else 1.1) for h in range(24)}
        mean_h = {h: (ec_h[h] + gf_h[h]) / 2.0 for h in range(24)}
        obs_max = max(obs_h.values())
        days.append(
            {
                "local_date": d_str,
                "obs_hourly_c": obs_h,
                "ecmwf_hourly_c": ec_h,
                "gfs_hourly_c": gf_h,
                "nwp_mean_hourly_c": mean_h,
                "obs_daily_max_c": obs_max,
                "settled_max": round(obs_max),
                "ecmwf_daily_max_c": max(ec_h.values()),
                "gfs_daily_max_c": max(gf_h.values()),
                "nwp_daily_max_c": (max(ec_h.values()) + max(gf_h.values())) / 2.0,
            }
        )
    rep = run_purged_walk_forward_backtest(
        days,
        station_code="ZSPD",
        unit="celsius",
        min_train_days=60,
        refit_step_days=30,
        purge_gap_days=1,
        fixed_alpha=0.20,
    )
    assert rep["total_valid_days"] == 120
    assert rep["metrics_by_hour"]["15:00"]["oos_days"] == 59
    assert rep["metrics_by_hour"]["15:00"]["candidate_2"]["crps"] < rep["metrics_by_hour"]["15:00"]["baseline_1"]["crps"]
    decision = evaluate_go_no_go_decision({"ZSPD": rep})
    assert decision["decision"] in {"GO", "NO-GO"}
