"""Leakage-free walk-forward probability calibration evaluator (L2-regularized Platt scaling).

Standard-library only. Strictly respects chronological order (fits only on past samples
[0, i) before predicting sample i) and never modifies live execution authorization gates.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from weather_comparison_engine.schemas.training_sample import TrainingSample


def _clip_prob(p: float, eps: float = 1e-4) -> float:
    return min(1.0 - eps, max(eps, float(p)))


def _logit(p: float) -> float:
    c = _clip_prob(p)
    return math.log(c / (1.0 - c))


def _sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


@dataclass(frozen=True)
class PlattParams:
    slope: float
    intercept: float

    def predict(self, probability: float) -> float:
        z = self.slope * _logit(probability) + self.intercept
        return _clip_prob(_sigmoid(z), eps=1e-2)


def fit_platt_scaling(
    probabilities: list[float],
    outcomes: list[int],
    *,
    l2_penalty: float = 0.5,
    max_iter: int = 80,
    lr: float = 0.25,
) -> PlattParams:
    """Fit L2-regularized logistic calibration sigmoid(a * logit(p) + b)."""
    if not probabilities or len(probabilities) != len(outcomes):
        return PlattParams(slope=1.0, intercept=0.0)

    xs = [_logit(p) for p in probabilities]
    ys = [1 if y else 0 for y in outcomes]
    n = float(len(xs))

    # Initialize near identity slope=1, empirical log-odds intercept
    pos = sum(ys)
    prior = _clip_prob((pos + 1.0) / (n + 2.0), eps=1e-3)
    a = 0.5
    b = math.log(prior / (1.0 - prior))

    for _ in range(max_iter):
        grad_a = 0.0
        grad_b = 0.0
        for x, y in zip(xs, ys):
            pred = _sigmoid(a * x + b)
            diff = pred - y
            grad_a += diff * x
            grad_b += diff
        # Regularize slope toward 0 (shrinkage) and intercept mildly
        grad_a = (grad_a / n) + (l2_penalty / n) * a
        grad_b = (grad_b / n) + (0.1 * l2_penalty / n) * b
        step_a = max(-1.0, min(1.0, lr * grad_a))
        step_b = max(-1.0, min(1.0, lr * grad_b))
        a -= step_a
        b -= step_b
        if abs(step_a) < 1e-6 and abs(step_b) < 1e-6:
            break

    return PlattParams(slope=round(a, 6), intercept=round(b, 6))


def _metrics_for_rows(rows: list[tuple[float, int]], *, bucket_count: int = 10) -> dict[str, float]:
    n = len(rows)
    brier = sum((p - y) ** 2 for p, y in rows) / n
    log_loss = sum(
        -(y * math.log(_clip_prob(p, 1e-6)) + (1 - y) * math.log(1.0 - _clip_prob(p, 1e-6)))
        for p, y in rows
    ) / n
    hit_rate = sum((1 if p >= 0.5 else 0) == y for p, y in rows) / n

    buckets: list[list[tuple[float, int]]] = [[] for _ in range(bucket_count)]
    for p, y in rows:
        idx = min(int(p * bucket_count), bucket_count - 1)
        buckets[idx].append((p, y))

    ece = 0.0
    for bucket in buckets:
        if not bucket:
            continue
        avg_p = sum(p for p, _ in bucket) / len(bucket)
        emp_y = sum(y for _, y in bucket) / len(bucket)
        ece += (len(bucket) / n) * abs(avg_p - emp_y)

    return {
        "brier_score": round(brier, 6),
        "log_loss": round(log_loss, 6),
        "calibration_error": round(ece, 6),
        "hit_rate": round(hit_rate, 6),
    }


def evaluate_walk_forward_calibration(
    samples: list[TrainingSample],
    *,
    probability_field: str = "model_probability",
    bucket_count: int = 10,
    min_train_size: int = 10,
    l2_penalty: float = 0.5,
) -> dict[str, Any]:
    """Run expanding-window out-of-fold Platt calibration in chronological order."""
    labeled = []
    for sample in samples:
        if sample.outcome not in {"YES", "NO"}:
            continue
        val = getattr(sample, probability_field, None)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and 0.0 <= float(val) <= 1.0:
            labeled.append((str(sample.timestamp or ""), float(val), 1 if sample.outcome == "YES" else 0))

    labeled.sort(key=lambda item: item[0])
    total = len(labeled)

    if total <= min_train_size:
        return {
            "method": "walk_forward_platt_l2",
            "status": "insufficient_samples",
            "leakage_free": True,
            "labeled_sample_count": total,
            "min_train_size": min_train_size,
            "out_of_fold_sample_count": 0,
            "raw_metrics": None,
            "calibrated_metrics": None,
            "ece_reduction": None,
            "brier_reduction": None,
            "latest_params": None,
        }

    raw_oof: list[tuple[float, int]] = []
    cal_oof: list[tuple[float, int]] = []

    for i in range(min_train_size, total):
        train_ps = [item[1] for item in labeled[:i]]
        train_ys = [item[2] for item in labeled[:i]]
        params = fit_platt_scaling(train_ps, train_ys, l2_penalty=l2_penalty)
        _, raw_p, y = labeled[i]
        cal_p = params.predict(raw_p)
        raw_oof.append((raw_p, y))
        cal_oof.append((cal_p, y))

    raw_metrics = _metrics_for_rows(raw_oof, bucket_count=bucket_count)
    cal_metrics = _metrics_for_rows(cal_oof, bucket_count=bucket_count)
    latest_params = fit_platt_scaling(
        [item[1] for item in labeled],
        [item[2] for item in labeled],
        l2_penalty=l2_penalty,
    )

    ece_reduction = round(raw_metrics["calibration_error"] - cal_metrics["calibration_error"], 6)
    brier_reduction = round(raw_metrics["brier_score"] - cal_metrics["brier_score"], 6)

    return {
        "method": "walk_forward_platt_l2",
        "status": "evaluated",
        "leakage_free": True,
        "labeled_sample_count": total,
        "min_train_size": min_train_size,
        "out_of_fold_sample_count": len(cal_oof),
        "raw_metrics": raw_metrics,
        "calibrated_metrics": cal_metrics,
        "ece_reduction": ece_reduction,
        "brier_reduction": brier_reduction,
        "latest_params": {
            "slope": latest_params.slope,
            "intercept": latest_params.intercept,
            "l2_penalty": l2_penalty,
        },
    }
