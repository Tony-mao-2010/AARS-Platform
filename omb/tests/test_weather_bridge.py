from __future__ import annotations

import asyncio
import json
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

from scripts.bridge_weather_to_omb import (
    OMB_ROOT,
    build_desired_tasks,
    compute_proposal_id,
    load_weather_snapshot,
    sync_weather_to_omb,
)


def _write_sample_weather_outputs(
    outputs_dir: Path,
    *,
    gap: float = 3.0,
    edge: float = 0.10,
    overall_status: str = "degraded",
) -> None:
    outputs_dir.mkdir(parents=True, exist_ok=True)
    (outputs_dir / "gate_stack_api.json").write_text(
        json.dumps(
            {
                "schema_version": "gate_stack_api.v1",
                "generated_at": "2026-12-29T06:40:00+00:00",
                "overall_status": overall_status,
                "can_execute": False,
                "severity": "medium",
                "primary_block_reason": "execution_gateway_blocked",
                "block_reasons": ["execution_gateway_blocked", "label_coverage_blocked"],
                "recommended_operator_action": "keep_paper_only",
            }
        ),
        encoding="utf-8",
    )
    (outputs_dir / "monitoring_status.json").write_text(
        json.dumps(
            {
                "schema_version": "monitoring_status.v1",
                "generated_at": "2026-12-29T06:40:05+00:00",
                "overall_status": "degraded",
                "counts": {"healthy": 8, "warning": 0, "stale": 0, "missing": 0, "blocked": 2},
                "workers": [
                    {"worker_id": "execution_gateway", "status": "blocked"},
                    {"worker_id": "label_coverage", "status": "blocked"},
                ],
            }
        ),
        encoding="utf-8",
    )
    (outputs_dir / "source_policy_status.json").write_text(
        json.dumps(
            {
                "schema_version": "source_policy_status.v1",
                "generated_at": "2026-12-29T06:40:05+00:00",
                "overall_status": "healthy",
                "counts": {"fresh": 13, "stale": 0, "unavailable": 0},
                "problem_sources": [],
            }
        ),
        encoding="utf-8",
    )
    (outputs_dir / "latest_dashboard_rows.json").write_text(
        json.dumps(
            [
                {
                    "market_id": "678689",
                    "market_question": "Will 2026 be the hottest year on record?",
                    "location_name": "Global",
                    "market_family": "global_temperature_index",
                    "target_date": "2026-12-31",
                    "target_date_source": "question_year",
                    "market_probability": 0.001,
                    "yes_price": 0.001,
                    "no_price": 0.999,
                    "favored_side": "NO",
                    "model_band": "top_1",
                    "market_band": "top_4",
                    "band_scheme": "global_temperature_index_ordinal",
                    "band_distance": gap,
                    "confidence_adjusted_gap": gap,
                    "edge": edge,
                    "comparison_status": "strong_divergence",
                    "action_hint": "manual_advisory_only",
                    "rule_status": "matched",
                    "required_data_source": "nasa_giss",
                    "comparison_reason": "model_band_differs_from_market_band",
                    "timestamp": "2026-12-29T06:40:00+00:00",
                }
            ]
        ),
        encoding="utf-8",
    )


def test_build_desired_tasks_bounds_and_deterministic_proposal_id(tmp_path: Path) -> None:
    _write_sample_weather_outputs(tmp_path)
    snapshot = load_weather_snapshot(tmp_path)
    t0 = datetime(2026, 12, 29, 14, 0, 0, tzinfo=timezone.utc)
    tasks = build_desired_tasks(snapshot, now_utc=t0)

    assert len(tasks) == 2
    for item in tasks:
        assert item["purpose"] == "CATALOG_METADATA"
        assert 1 <= len(item["title"]) <= 200
        assert len(item["description"]) <= 4000
        assert len(item["proposal_id"]) == 64
        assert "apiKey" not in item["description"]

    pid1 = compute_proposal_id(
        market_id="678689", bucket="top_1", side="NO", limit_price=0.001,
        max_size=0.0, model_version="aars-p1.1", regime_flag="strong_divergence",
        expires_at_utc="2026-12-29T14:10:00+00:00",
    )
    pid2 = compute_proposal_id(
        market_id="678689", bucket="top_1", side="NO", limit_price=0.001,
        max_size=0.0, model_version="aars-p1.1", regime_flag="strong_divergence",
        expires_at_utc="2026-12-29T14:10:00+00:00",
    )
    assert pid1 == pid2


def test_event_driven_sync_skips_cooldown_and_emits_on_gate_or_edge_shift(tmp_path: Path) -> None:
    weather_dir = tmp_path / "weather_outputs"
    _write_sample_weather_outputs(weather_dir, edge=0.10, overall_status="degraded")

    devdata_base = OMB_ROOT / ".devdata"
    devdata_base.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="weather-bridge-test-", dir=devdata_base) as data_root_str:
        data_root = Path(data_root_str)
        t0 = datetime(2026, 12, 29, 14, 0, 0, tzinfo=timezone.utc)

        # 1. Initial sync creates both tasks with immutable proposal_id
        first = asyncio.run(
            sync_weather_to_omb(weather_dir, data_root, python_executable=sys.executable, now_utc=t0)
        )
        assert first["mcp_tools_count"] == 9
        assert first["emitted_count"] == 2
        assert first["execution_authorized"] is False
        assert [a["action"] for a in first["actions"]] == ["created", "created"]

        # 2. 60s later with no gate transition -> skipped by 15m cooldown (zero churn)
        second = asyncio.run(
            sync_weather_to_omb(
                weather_dir,
                data_root,
                python_executable=sys.executable,
                now_utc=t0 + timedelta(seconds=60),
            )
        )
        assert second["emitted_count"] == 0
        assert all(a["action"] == "skipped_event_filter" for a in second["actions"])

        # 3. 16m later with >=3pp edge shift -> emits update for market only
        _write_sample_weather_outputs(weather_dir, edge=0.15, overall_status="degraded")
        third = asyncio.run(
            sync_weather_to_omb(
                weather_dir,
                data_root,
                python_executable=sys.executable,
                now_utc=t0 + timedelta(minutes=16),
            )
        )
        assert third["emitted_count"] == 1
        updated = [a for a in third["actions"] if a["action"] == "updated"]
        assert len(updated) == 1
        assert updated[0]["reason"] == "edge_shift_ge_3pp"
        assert updated[0]["execution_authorized"] is False
