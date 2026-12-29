from __future__ import annotations

import pytest

from weather_comparison_engine.probability.station_bucket_engine import (
    ModelForecastInput,
    classify_wind_sector,
    compute_ewma_shrunk_mos,
    compute_min_variance_weights,
    evaluate_station_bucket_distribution,
    student_t_cdf,
)


def test_student_t_cdf_df6_symmetry_and_bounds() -> None:
    assert abs(student_t_cdf(0.0, df=6) - 0.5) < 1e-12
    assert abs(student_t_cdf(2.0, df=6) + student_t_cdf(-2.0, df=6) - 1.0) < 1e-12
    # Known exact value for t=1, df=6 is ~0.82204
    assert 0.82 < student_t_cdf(1.0, df=6) < 0.825


def test_rejects_blackbox_best_match_provider() -> None:
    with pytest.raises(ValueError, match="best_match"):
        evaluate_station_bucket_distribution(
            station_code="ZSPD",
            target_date="2026-12-30",
            model_forecasts=[
                ModelForecastInput("best_match", "2026-12-29T00:00:00Z", 14.0),
            ],
            taf_max_c=12.0,
            wind_direction_deg=130.0,
            history_records=[],
            buckets=[{"label": "12C", "lower_c": 11.5, "upper_c": 12.5}],
        )


def test_wind_sector_stratification_forbids_cross_sector_bias_transfer() -> None:
    assert classify_wind_sector(130.0) == "onshore_sea_breeze"
    assert classify_wind_sector(310.0) == "offshore_land_breeze"

    # History has 20 offshore days with -1.0C bias, 0 onshore days
    offshore_history = [
        {"error_c": -1.0, "age_days": float(i), "wind_deg": 320.0}
        for i in range(20)
    ]
    onshore_mos = compute_ewma_shrunk_mos(offshore_history, target_sector="onshore_sea_breeze")
    assert onshore_mos["n_sector"] == 0
    assert onshore_mos["shrunk_bias_c"] == 0.0
    assert onshore_mos["sector_sample_sufficient"] is False


def test_min_variance_covariance_weighting_rewards_orthogonal_source() -> None:
    # Two highly correlated NWP models (var=1.0, cov=0.9) + one orthogonal TAF (var=1.0, cov=0.1)
    cov = [
        [1.0, 0.9, 0.1],
        [0.9, 1.0, 0.1],
        [0.1, 0.1, 1.0],
    ]
    weights = compute_min_variance_weights(cov, l2_lambda=0.05)
    assert len(weights) == 3
    assert abs(sum(weights) - 1.0) < 1e-5
    # Orthogonal source (index 2) gets higher weight than each correlated duplicate
    assert weights[2] > weights[0]
    assert weights[2] > weights[1]


def test_replay_zspd_2026_12_30_triggers_no_trade_regime_divergence() -> None:
    """P0.1 DoD Acceptance Replay: 2026-12-30 ZSPD (grid 14.0C vs TAF 12.0C, SE sea breeze 130 deg)."""
    # 7 days of cold bias (~ -0.76C) mostly in offshore/mixed sector
    history = [
        {"error_c": -0.76, "age_days": float(i), "wind_deg": 300.0}
        for i in range(7)
    ]
    buckets = [
        {"label": "<=10C", "lower_c": None, "upper_c": 10.5},
        {"label": "11C", "lower_c": 10.5, "upper_c": 11.5},
        {"label": "12C", "lower_c": 11.5, "upper_c": 12.5},
        {"label": "13C", "lower_c": 12.5, "upper_c": 13.5},
        {"label": "14C", "lower_c": 13.5, "upper_c": 14.5},
        {"label": ">=15C", "lower_c": 14.5, "upper_c": None},
    ]

    result = evaluate_station_bucket_distribution(
        station_code="ZSPD",
        target_date="2026-12-30",
        model_forecasts=[
            ModelForecastInput("ecmwf_ifs025", "2026-12-29T00:00:00Z", 13.9, ensemble_spread_c=0.4),
            ModelForecastInput("gfs_seamless", "2026-12-29T00:00:00Z", 14.1, ensemble_spread_c=0.5),
        ],
        taf_max_c=12.0,
        wind_direction_deg=130.0,  # SE onshore sea breeze
        history_records=history,
        buckets=buckets,
        has_t_group_precision=False,
        metar_trend_confirmed=False,
    )

    assert result["best_match_used"] is False
    assert result["wind_sector"] == "onshore_sea_breeze"
    assert result["regime_flag"] == "NO_TRADE_REGIME_DIVERGENCE"
    assert result["position_scale"] == 0.0
    # Must NOT stack erroneous +0.76C cold-bias correction onto 14.0C
    assert result["applied_bias_c"] == 0.0
    assert result["corrected_mean_c"] == 14.0
    # Quantization floor 1/12 included
    assert abs(result["sigma_components"]["quantization_var_c2"] - (1.0 / 12.0)) < 1e-5
    # Bucket probabilities sum to 1.0
    total_p = sum(b["probability"] for b in result["buckets"])
    assert abs(total_p - 1.0) < 1e-4
