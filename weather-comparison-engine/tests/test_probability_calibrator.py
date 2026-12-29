from __future__ import annotations

from weather_comparison_engine.schemas.training_sample import TrainingSample
from weather_comparison_engine.validation.model_validation_report import build_model_validation_report
from weather_comparison_engine.validation.probability_calibrator import evaluate_walk_forward_calibration


def _make_sample(idx: int, model_p: float, outcome: str) -> TrainingSample:
    return TrainingSample(
        timestamp=f"2026-12-{1 + (idx // 24):02d}T{idx % 24:02d}:00:00+00:00",
        market_id=f"m_{idx}",
        market_family="global_temperature_index",
        model_probability=model_p,
        market_probability=0.5,
        outcome=outcome,
        is_labeled=True,
    )


def test_walk_forward_platt_reduces_ece_without_leakage() -> None:
    # Overconfident heuristic: predicts 0.85 when empirical YES rate is ~0.25
    samples = [
        _make_sample(i, 0.85, "YES" if i % 4 == 0 else "NO")
        for i in range(40)
    ]

    result = evaluate_walk_forward_calibration(samples, min_train_size=10)

    assert result["status"] == "evaluated"
    assert result["leakage_free"] is True
    assert result["out_of_fold_sample_count"] == 30
    assert result["calibrated_metrics"]["calibration_error"] < result["raw_metrics"]["calibration_error"]
    assert result["calibrated_metrics"]["brier_score"] < result["raw_metrics"]["brier_score"]
    assert result["ece_reduction"] > 0.2


def test_walk_forward_platt_handles_insufficient_samples() -> None:
    samples = [_make_sample(i, 0.7, "YES") for i in range(5)]
    result = evaluate_walk_forward_calibration(samples, min_train_size=10)

    assert result["status"] == "insufficient_samples"
    assert result["out_of_fold_sample_count"] == 0
    assert result["calibrated_metrics"] is None


def test_model_validation_report_includes_calibrated_shadow_and_keeps_gate() -> None:
    samples = [
        _make_sample(i, 0.85, "YES" if i % 4 == 0 else "NO")
        for i in range(30)
    ]
    cal_report, _, val_report = build_model_validation_report(samples)

    assert "walk_forward_platt_calibration" in cal_report
    assert "calibrated_shadow_evaluation" in val_report
    assert val_report["calibrated_shadow_evaluation"]["leakage_free"] is True
    assert val_report["approved_for_live"] is False
