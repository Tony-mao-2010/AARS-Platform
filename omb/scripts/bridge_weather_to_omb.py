"""Event-driven weather stack -> OMB (aars-task-manager) stdio MCP bridge (P1.1).

Upgrades from blind 60s refresh to event-driven immutable proposal snapshots:
- Emits/updates OMB DRAFT tasks ONLY on gate-state transition OR edge shift >= 3pp (0.03)
  subject to a 15-minute per-topic cooldown (900s), unless --force is passed.
- Computes deterministic SHA-256 proposal_id over immutable proposal fields with 10-minute TTL.
- Strictly read-only on weather outputs; never bypasses operator approval (`execution_authorized=False`).
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

OMB_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_ROOT = OMB_ROOT / ".devdata" / "weather-ops"
DEFAULT_WEATHER_OUTPUTS = Path(
    "/home/antigravity/bujjikojinki-Tony/AARS-Platform/weather-comparison-engine/data/outputs"
)

OVERVIEW_TITLE_PREFIX = "[Weather-Ops] Gate & Monitoring Snapshot"
MARKET_TITLE_PREFIX = "[Weather-Market]"
DEFAULT_PROPOSAL_TTL_SECONDS = 600       # 10 minutes
DEFAULT_COOLDOWN_SECONDS = 900           # 15 minutes
DEFAULT_EDGE_DELTA_THRESHOLD = 0.03      # 3 percentage points


def _read_json_optional(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)


def compute_proposal_id(
    *,
    market_id: str,
    bucket: str,
    side: str,
    limit_price: float,
    max_size: float,
    model_version: str,
    regime_flag: str,
    expires_at_utc: str,
) -> str:
    """Compute immutable SHA-256 proposal_id per TASK-20261229-001 P1.1 spec."""
    payload = {
        "market_id": str(market_id),
        "bucket": str(bucket),
        "side": str(side).upper(),
        "limit_price": round(float(limit_price), 6),
        "max_size": round(float(max_size), 6),
        "model_version": str(model_version),
        "regime_flag": str(regime_flag),
        "expires_at_utc": str(expires_at_utc),
    }
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def should_emit_proposal(
    prev_state: dict[str, Any] | None,
    *,
    gate_signature: str,
    edge_value: float | None,
    now_utc: datetime,
    edge_delta_threshold: float = DEFAULT_EDGE_DELTA_THRESHOLD,
    cooldown_seconds: int = DEFAULT_COOLDOWN_SECONDS,
    force: bool = False,
) -> tuple[bool, str]:
    """Event-driven trigger: emit on first run, gate transition, or >=3pp edge shift outside cooldown."""
    if force:
        return True, "forced"
    if not isinstance(prev_state, dict):
        return True, "initial_proposal"

    prev_gate = str(prev_state.get("gate_signature") or "")
    if gate_signature != prev_gate:
        return True, "gate_transition"

    prev_ts_raw = prev_state.get("last_emitted_at")
    in_cooldown = False
    if isinstance(prev_ts_raw, str) and prev_ts_raw:
        try:
            prev_dt = datetime.fromisoformat(prev_ts_raw.replace("Z", "+00:00"))
            if prev_dt.tzinfo is None:
                prev_dt = prev_dt.replace(tzinfo=timezone.utc)
            in_cooldown = (now_utc - prev_dt).total_seconds() < cooldown_seconds
        except ValueError:
            in_cooldown = False

    if in_cooldown:
        return False, "cooldown_active"

    prev_edge = prev_state.get("edge_value")
    if (
        isinstance(edge_value, (int, float))
        and isinstance(prev_edge, (int, float))
        and abs(float(edge_value) - float(prev_edge)) >= edge_delta_threshold
    ):
        return True, "edge_shift_ge_3pp"

    if edge_value is not None and prev_edge is None:
        return True, "edge_appeared"

    return False, "no_material_change"


def load_weather_snapshot(weather_outputs_dir: Path) -> dict[str, Any]:
    """Read latest atomic weather comparison & governance JSON outputs."""
    gate_stack = _read_json_optional(weather_outputs_dir / "gate_stack_api.json") or {}
    monitoring = _read_json_optional(weather_outputs_dir / "monitoring_status.json") or {}
    source_policy = _read_json_optional(weather_outputs_dir / "source_policy_status.json") or {}
    dashboard_rows = _read_json_optional(weather_outputs_dir / "latest_dashboard_rows.json") or []
    if not isinstance(dashboard_rows, list):
        dashboard_rows = []
    return {
        "weather_outputs_dir": str(weather_outputs_dir),
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "gate_stack": gate_stack,
        "monitoring": monitoring,
        "source_policy": source_policy,
        "dashboard_rows": dashboard_rows,
    }


def _priority_for_overview(gate_stack: dict[str, Any], source_policy: dict[str, Any]) -> int:
    if source_policy.get("overall_status") not in (None, "healthy"):
        return 4
    if gate_stack.get("severity") in ("critical", "high"):
        return 3
    if not gate_stack.get("can_execute", False):
        return 2
    return 1


def _priority_for_market(row: dict[str, Any]) -> int:
    status = str(row.get("comparison_status") or "").lower()
    if "strong_divergence" in status:
        return 4
    if "divergence" in status:
        return 3
    return 2


def build_desired_tasks(
    snapshot: dict[str, Any],
    *,
    now_utc: datetime | None = None,
    ttl_seconds: int = DEFAULT_PROPOSAL_TTL_SECONDS,
) -> list[dict[str, Any]]:
    """Convert a weather snapshot into bounded OMB event-driven proposal drafts."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    expires_at_utc = (now + timedelta(seconds=ttl_seconds)).isoformat()

    gate = snapshot.get("gate_stack") or {}
    mon = snapshot.get("monitoring") or {}
    sp = snapshot.get("source_policy") or {}
    rows = snapshot.get("dashboard_rows") or []

    mon_counts = mon.get("counts") or {}
    sp_counts = sp.get("counts") or {}
    blocked_workers = [
        w.get("worker_id") or w.get("name") or w.get("worker")
        for w in (mon.get("workers") or [])
        if isinstance(w, dict) and w.get("status") != "healthy"
    ]
    problem_sources = sp.get("problem_sources") or []
    block_reasons = gate.get("block_reasons") or []

    overview_gate_sig = json.dumps(
        {
            "overall": gate.get("overall_status"),
            "can_execute": bool(gate.get("can_execute", False)),
            "primary_block": gate.get("primary_block_reason"),
            "sp": sp.get("overall_status"),
            "mon_blocked": mon_counts.get("blocked"),
        },
        sort_keys=True,
    )
    overview_proposal_id = compute_proposal_id(
        market_id="WEATHER-OPS-OVERVIEW",
        bucket="GATE_STACK",
        side="WATCH",
        limit_price=0.0,
        max_size=0.0,
        model_version="aars-p1.1",
        regime_flag=str(gate.get("overall_status") or "unknown"),
        expires_at_utc=expires_at_utc,
    )

    overview_lines = [
        f"Proposal ID (SHA-256): {overview_proposal_id}",
        f"Proposal Expires At (UTC): {expires_at_utc} (TTL={ttl_seconds}s)",
        f"Captured At (UTC): {snapshot.get('captured_at')}",
        f"Gate Stack Generated At: {gate.get('generated_at', 'N/A')}",
        f"Gate Overall Status: {gate.get('overall_status', 'unknown')} | can_execute={bool(gate.get('can_execute', False))}",
        f"Primary Block Reason: {gate.get('primary_block_reason', 'none')}",
        f"Block Reasons: {', '.join(str(x) for x in block_reasons) or 'none'}",
        f"Recommended Operator Action: {gate.get('recommended_operator_action', 'none')}",
        f"Source Policy: {sp.get('overall_status', 'unknown')} (fresh={sp_counts.get('fresh', 0)}, stale={sp_counts.get('stale', 0)}, unavailable={sp_counts.get('unavailable', 0)})",
        f"Problem Sources: {', '.join(str(x) for x in problem_sources) or 'none'}",
        f"Monitoring: {mon.get('overall_status', 'unknown')} (healthy={mon_counts.get('healthy', 0)}, warning={mon_counts.get('warning', 0)}, stale={mon_counts.get('stale', 0)}, blocked={mon_counts.get('blocked', 0)})",
        f"Non-Healthy Workers: {', '.join(str(x) for x in blocked_workers if x) or 'none'}",
        "Execution Policy: PAPER_ONLY / dry_run locked; operator approval required for any execution transition.",
    ]

    tasks: list[dict[str, Any]] = [
        {
            "match_key": OVERVIEW_TITLE_PREFIX,
            "title": OVERVIEW_TITLE_PREFIX[:200],
            "description": "\n".join(overview_lines)[:4000],
            "priority": _priority_for_overview(gate, sp),
            "purpose": "CATALOG_METADATA",
            "gate_signature": overview_gate_sig,
            "edge_value": None,
            "proposal_id": overview_proposal_id,
            "expires_at_utc": expires_at_utc,
        }
    ]

    for row in rows[:10]:
        if not isinstance(row, dict):
            continue
        market_id = str(row.get("market_id") or "unknown").strip()
        question = str(row.get("market_question") or "").strip()
        prefix = f"{MARKET_TITLE_PREFIX} {market_id}"
        title = f"{prefix} {question}".strip()[:200]
        prob = row.get("market_probability")
        limit_price = float(prob) if isinstance(prob, (int, float)) else 0.0
        gap_val = row.get("confidence_adjusted_gap")
        edge_proxy = float(gap_val) * 0.05 if isinstance(gap_val, (int, float)) else None
        if isinstance(row.get("edge"), (int, float)):
            edge_proxy = float(row["edge"])
        regime_flag = str(row.get("comparison_status") or "unknown")
        market_proposal_id = compute_proposal_id(
            market_id=market_id,
            bucket=str(row.get("model_band") or row.get("market_band") or "unknown"),
            side=str(row.get("favored_side") or "WATCH"),
            limit_price=limit_price,
            max_size=0.0,
            model_version="aars-p1.1",
            regime_flag=regime_flag,
            expires_at_utc=expires_at_utc,
        )
        market_gate_sig = json.dumps(
            {
                "rule_status": row.get("rule_status"),
                "comparison_status": regime_flag,
                "model_band": row.get("model_band"),
                "market_band": row.get("market_band"),
            },
            sort_keys=True,
        )

        market_lines = [
            f"Proposal ID (SHA-256): {market_proposal_id}",
            f"Proposal Expires At (UTC): {expires_at_utc} (TTL={ttl_seconds}s)",
            f"Captured At (UTC): {snapshot.get('captured_at')}",
            f"Row Timestamp: {row.get('timestamp', 'N/A')}",
            f"Market ID: {market_id}",
            f"Question: {question or 'N/A'}",
            f"Location / Family: {row.get('location_name', 'N/A')} / {row.get('market_family', 'N/A')}",
            f"Target Date: {row.get('target_date', 'N/A')} ({row.get('target_date_source', 'N/A')})",
            f"Market Probability: {prob} (yes={row.get('yes_price')}, no={row.get('no_price')}, favored={row.get('favored_side')})",
            f"Model Band vs Market Band: {row.get('model_band')} vs {row.get('market_band')} (scheme={row.get('band_scheme')}, gap={gap_val})",
            f"Comparison Status: {regime_flag} | Action Hint: {row.get('action_hint', 'none')}",
            f"Rule Status: {row.get('rule_status', 'unknown')} | Required Source: {row.get('required_data_source', 'N/A')}",
            f"Reason: {row.get('comparison_reason', 'N/A')}",
            "Execution Policy: Advisory metadata only; no execution authority.",
        ]
        tasks.append(
            {
                "match_key": prefix,
                "title": title,
                "description": "\n".join(market_lines)[:4000],
                "priority": _priority_for_market(row),
                "purpose": "CATALOG_METADATA",
                "gate_signature": market_gate_sig,
                "edge_value": edge_proxy,
                "proposal_id": market_proposal_id,
                "expires_at_utc": expires_at_utc,
            }
        )

    return tasks


def _parse_tool_result(call_result: Any) -> dict[str, Any]:
    if not call_result.content:
        raise RuntimeError("Empty MCP tool response")
    return json.loads(call_result.content[0].text)


async def _list_all_tasks(session: ClientSession) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    cursor: str | None = None
    while True:
        args: dict[str, Any] = {"limit": 50}
        if cursor:
            args["cursor"] = cursor
        resp = _parse_tool_result(await session.call_tool("aars_task_list_v1", args))
        if not resp.get("ok"):
            raise RuntimeError(f"aars_task_list_v1 failed: {resp}")
        data = resp.get("data") or {}
        batch = data.get("tasks") or []
        tasks.extend(batch)
        cursor = data.get("next_cursor")
        if not cursor or not batch:
            break
    return tasks


async def sync_weather_to_omb(
    weather_outputs_dir: Path,
    data_root: Path,
    python_executable: str | None = None,
    *,
    now_utc: datetime | None = None,
    cooldown_seconds: int = DEFAULT_COOLDOWN_SECONDS,
    edge_delta_threshold: float = DEFAULT_EDGE_DELTA_THRESHOLD,
    force: bool = False,
) -> dict[str, Any]:
    """Event-driven sync of weather proposals into OMB via stdio MCP."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    snapshot = load_weather_snapshot(weather_outputs_dir)
    desired_tasks = build_desired_tasks(snapshot, now_utc=now)

    data_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(data_root, 0o700)

    state_path = data_root / "proposal_state.json"
    proposal_state = _read_json_optional(state_path)
    if not isinstance(proposal_state, dict):
        proposal_state = {}

    # Pre-filter desired tasks using event-driven trigger (avoid spinning up MCP if nothing changed)
    to_emit: list[tuple[dict[str, Any], str]] = []
    actions: list[dict[str, Any]] = []
    for spec in desired_tasks:
        prev = proposal_state.get(spec["match_key"])
        emit, trigger_reason = should_emit_proposal(
            prev,
            gate_signature=spec["gate_signature"],
            edge_value=spec["edge_value"],
            now_utc=now,
            edge_delta_threshold=edge_delta_threshold,
            cooldown_seconds=cooldown_seconds,
            force=force,
        )
        if not emit:
            actions.append(
                {
                    "action": "skipped_event_filter",
                    "reason": trigger_reason,
                    "match_key": spec["match_key"],
                    "title": spec["title"],
                    "proposal_id": (prev or {}).get("proposal_id"),
                    "execution_authorized": False,
                }
            )
        else:
            to_emit.append((spec, trigger_reason))

    tool_names: list[str] = []
    total_tasks = len(proposal_state)

    if to_emit:
        py_bin = python_executable or sys.executable
        py_path = f"{OMB_ROOT / 'src'}:{OMB_ROOT / 'frozen_payload' / 'source' / 'src'}"
        server_params = StdioServerParameters(
            command=py_bin,
            args=[
                "-m",
                "aars_task_manager.mcp_server",
                "--supervise",
                "--data-root",
                str(data_root),
            ],
            env={
                "PYTHONPATH": py_path,
                "PYTHONDONTWRITEBYTECODE": "1",
            },
            cwd=str(OMB_ROOT),
        )

        async with stdio_client(server_params) as (read_stream, write_stream):
            async with ClientSession(read_stream, write_stream) as session:
                await session.initialize()
                tools_res = await session.list_tools()
                tool_names = sorted(t.name for t in tools_res.tools)

                existing = await _list_all_tasks(session)
                existing_by_prefix: dict[str, dict[str, Any]] = {}
                for item in existing:
                    title = str(item.get("title") or "")
                    for spec, _ in to_emit:
                        if title.startswith(spec["match_key"]) and spec["match_key"] not in existing_by_prefix:
                            existing_by_prefix[spec["match_key"]] = item

                for spec, trigger_reason in to_emit:
                    matched = existing_by_prefix.get(spec["match_key"])
                    if matched is None:
                        create_resp = _parse_tool_result(
                            await session.call_tool(
                                "aars_task_create_v1",
                                {
                                    "idempotency_key": str(uuid.uuid4()),
                                    "title": spec["title"],
                                    "description": spec["description"],
                                    "purpose": spec["purpose"],
                                },
                            )
                        )
                        if not create_resp.get("ok"):
                            raise RuntimeError(f"aars_task_create_v1 failed: {create_resp}")
                        task_obj = create_resp["data"]["task"]
                        if spec["priority"] > 0:
                            upd_resp = _parse_tool_result(
                                await session.call_tool(
                                    "aars_task_update_v1",
                                    {
                                        "task_id": task_obj["task_id"],
                                        "expected_version": task_obj["version"],
                                        "idempotency_key": str(uuid.uuid4()),
                                        "patch": {"priority": spec["priority"]},
                                    },
                                )
                            )
                            if upd_resp.get("ok"):
                                task_obj = upd_resp["data"]["task"]

                        actions.append(
                            {
                                "action": "created",
                                "reason": trigger_reason,
                                "task_id": task_obj["task_id"],
                                "version": task_obj["version"],
                                "state": task_obj["state"],
                                "priority": task_obj.get("priority"),
                                "proposal_id": spec["proposal_id"],
                                "expires_at_utc": spec["expires_at_utc"],
                                "title": task_obj["title"],
                                "execution_authorized": create_resp.get("execution_authorized", False),
                            }
                        )
                    else:
                        if matched.get("state") != "DRAFT":
                            actions.append(
                                {
                                    "action": "skipped_non_draft",
                                    "reason": "task_not_draft",
                                    "task_id": matched["task_id"],
                                    "version": matched["version"],
                                    "state": matched.get("state"),
                                    "title": matched.get("title"),
                                    "execution_authorized": False,
                                }
                            )
                            continue

                        upd_resp = _parse_tool_result(
                            await session.call_tool(
                                "aars_task_update_v1",
                                {
                                    "task_id": matched["task_id"],
                                    "expected_version": matched["version"],
                                    "idempotency_key": str(uuid.uuid4()),
                                    "patch": {
                                        "title": spec["title"],
                                        "description": spec["description"],
                                        "priority": spec["priority"],
                                    },
                                },
                            )
                        )
                        if not upd_resp.get("ok"):
                            raise RuntimeError(f"aars_task_update_v1 failed: {upd_resp}")
                        task_obj = upd_resp["data"]["task"]
                        actions.append(
                            {
                                "action": "updated",
                                "reason": trigger_reason,
                                "task_id": task_obj["task_id"],
                                "version": task_obj["version"],
                                "state": task_obj["state"],
                                "priority": task_obj.get("priority"),
                                "proposal_id": spec["proposal_id"],
                                "expires_at_utc": spec["expires_at_utc"],
                                "title": task_obj["title"],
                                "execution_authorized": upd_resp.get("execution_authorized", False),
                            }
                        )

                    proposal_state[spec["match_key"]] = {
                        "gate_signature": spec["gate_signature"],
                        "edge_value": spec["edge_value"],
                        "proposal_id": spec["proposal_id"],
                        "expires_at_utc": spec["expires_at_utc"],
                        "last_emitted_at": now.isoformat(),
                    }

                final_tasks = await _list_all_tasks(session)
                total_tasks = len(final_tasks)

        _write_json_atomic(state_path, proposal_state)

    summary = {
        "schema_version": "omb_weather_bridge_summary.v2",
        "mode": "event_driven",
        "synced_at": now.isoformat(),
        "weather_outputs_dir": str(weather_outputs_dir),
        "omb_data_root": str(data_root),
        "mcp_tools_count": len(tool_names),
        "mcp_tools": tool_names,
        "emitted_count": len(to_emit),
        "actions": actions,
        "total_omb_tasks": total_tasks,
        "execution_authorized": False,
    }
    _write_json_atomic(data_root / "last_sync_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Event-driven sync of weather proposals into OMB via stdio MCP."
    )
    parser.add_argument("--weather-outputs", type=Path, default=DEFAULT_WEATHER_OUTPUTS)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--cooldown-seconds", type=int, default=DEFAULT_COOLDOWN_SECONDS)
    parser.add_argument("--force", action="store_true", help="Bypass event-driven cooldown filter")
    parser.add_argument("--json", action="store_true", help="Print full JSON summary")
    args = parser.parse_args()

    summary = asyncio.run(
        sync_weather_to_omb(
            args.weather_outputs,
            args.data_root,
            cooldown_seconds=args.cooldown_seconds,
            force=args.force,
        )
    )
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(
            f"[omb-weather-bridge] mode={summary['mode']} synced_at={summary['synced_at']} "
            f"emitted={summary['emitted_count']} actions={len(summary['actions'])} "
            f"total_tasks={summary['total_omb_tasks']} execution_authorized={summary['execution_authorized']}"
        )
        for act in summary["actions"]:
            print(
                f"  - {act['action']:20s} ({act.get('reason','')}) | {act.get('title')}"
            )


if __name__ == "__main__":
    main()
