"""Bridge weather stack read-only status snapshots into OMB (aars-task-manager) via stdio MCP.

Design boundaries:
- Strictly read-only on weather stack JSON outputs.
- Communicates with aars_task_manager exclusively through the official stdio MCP server
  (`python -m aars_task_manager.mcp_server --supervise --data-root <dir>`).
- Uses purpose="CATALOG_METADATA" and DRAFT task drafts only; never bypasses operator
  presence approval or live execution gates (`execution_authorized` remains False).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
import uuid
from datetime import datetime, timezone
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


def _read_json_optional(path: Path) -> Any:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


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


def build_desired_tasks(snapshot: dict[str, Any]) -> list[dict[str, Any]]:
    """Convert a weather snapshot into bounded OMB task drafts (title<=200, desc<=4000)."""
    gate = snapshot.get("gate_stack") or {}
    mon = snapshot.get("monitoring") or {}
    sp = snapshot.get("source_policy") or {}
    rows = snapshot.get("dashboard_rows") or []

    mon_counts = mon.get("counts") or {}
    sp_counts = sp.get("counts") or {}
    blocked_workers = [
        w.get("worker_id") or w.get("name") or w.get("id")
        for w in (mon.get("workers") or [])
        if isinstance(w, dict) and w.get("status") != "healthy"
    ]
    problem_sources = sp.get("problem_sources") or []
    block_reasons = gate.get("block_reasons") or []

    overview_lines = [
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
        }
    ]

    for row in rows[:10]:
        if not isinstance(row, dict):
            continue
        market_id = str(row.get("market_id") or "unknown").strip()
        question = str(row.get("market_question") or "").strip()
        prefix = f"{MARKET_TITLE_PREFIX} {market_id}"
        title = f"{prefix} {question}".strip()[:200]
        market_lines = [
            f"Captured At (UTC): {snapshot.get('captured_at')}",
            f"Row Timestamp: {row.get('timestamp', 'N/A')}",
            f"Market ID: {market_id}",
            f"Question: {question or 'N/A'}",
            f"Location / Family: {row.get('location_name', 'N/A')} / {row.get('market_family', 'N/A')}",
            f"Target Date: {row.get('target_date', 'N/A')} ({row.get('target_date_source', 'N/A')})",
            f"Market Probability: {row.get('market_probability')} (yes={row.get('yes_price')}, no={row.get('no_price')}, favored={row.get('favored_side')})",
            f"Model Band vs Market Band: {row.get('model_band')} vs {row.get('market_band')} (scheme={row.get('band_scheme')}, gap={row.get('band_distance')})",
            f"Comparison Status: {row.get('comparison_status', 'unknown')} | Action Hint: {row.get('action_hint', 'none')}",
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
            }
        )

    return tasks


def _parse_tool_result(call_result: Any) -> dict[str, Any]:
    if not call_result.content:
        raise RuntimeError("Empty MCP tool response")
    text = call_result.content[0].text
    return json.loads(text)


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
) -> dict[str, Any]:
    """Sync weather snapshots into OMB via stdio MCP, returning a verified receipt."""
    snapshot = load_weather_snapshot(weather_outputs_dir)
    desired_tasks = build_desired_tasks(snapshot)

    data_root.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(data_root, 0o700)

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

    actions: list[dict[str, Any]] = []
    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()
            tools_res = await session.list_tools()
            tool_names = sorted(t.name for t in tools_res.tools)

            existing = await _list_all_tasks(session)
            existing_by_prefix: dict[str, dict[str, Any]] = {}
            for item in existing:
                title = str(item.get("title") or "")
                for spec in desired_tasks:
                    if title.startswith(spec["match_key"]) and spec["match_key"] not in existing_by_prefix:
                        existing_by_prefix[spec["match_key"]] = item

            for spec in desired_tasks:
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
                    task_id = task_obj["task_id"]
                    version = task_obj["version"]

                    # Apply priority in a follow-up update if non-zero
                    if spec["priority"] > 0:
                        upd_resp = _parse_tool_result(
                            await session.call_tool(
                                "aars_task_update_v1",
                                {
                                    "task_id": task_id,
                                    "expected_version": version,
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
                            "task_id": task_obj["task_id"],
                            "version": task_obj["version"],
                            "state": task_obj["state"],
                            "priority": task_obj.get("priority"),
                            "title": task_obj["title"],
                            "execution_authorized": create_resp.get("execution_authorized", False),
                        }
                    )
                else:
                    task_id = matched["task_id"]
                    version = matched["version"]
                    state = matched.get("state")
                    if state != "DRAFT":
                        actions.append(
                            {
                                "action": "skipped_non_draft",
                                "task_id": task_id,
                                "version": version,
                                "state": state,
                                "title": matched.get("title"),
                                "execution_authorized": False,
                            }
                        )
                        continue

                    upd_resp = _parse_tool_result(
                        await session.call_tool(
                            "aars_task_update_v1",
                            {
                                "task_id": task_id,
                                "expected_version": version,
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
                            "task_id": task_obj["task_id"],
                            "version": task_obj["version"],
                            "state": task_obj["state"],
                            "priority": task_obj.get("priority"),
                            "title": task_obj["title"],
                            "execution_authorized": upd_resp.get("execution_authorized", False),
                        }
                    )

            final_tasks = await _list_all_tasks(session)

    summary = {
        "synced_at": datetime.now(timezone.utc).isoformat(),
        "weather_outputs_dir": str(weather_outputs_dir),
        "omb_data_root": str(data_root),
        "mcp_tools_count": len(tool_names),
        "mcp_tools": tool_names,
        "actions": actions,
        "total_omb_tasks": len(final_tasks),
        "execution_authorized": False,
    }

    summary_path = data_root / "last_sync_summary.json"
    tmp_path = summary_path.with_name(f".{summary_path.name}.{os.getpid()}.tmp")
    tmp_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, summary_path)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Sync read-only weather stack status snapshots into OMB via stdio MCP."
    )
    parser.add_argument(
        "--weather-outputs",
        type=Path,
        default=DEFAULT_WEATHER_OUTPUTS,
        help="Path to weather-comparison-engine/data/outputs",
    )
    parser.add_argument(
        "--data-root",
        type=Path,
        default=DEFAULT_DATA_ROOT,
        help="OMB supervised data directory under omb/.devdata/",
    )
    parser.add_argument("--json", action="store_true", help="Print full JSON summary")
    args = parser.parse_args()

    summary = asyncio.run(sync_weather_to_omb(args.weather_outputs, args.data_root))
    if args.json:
        print(json.dumps(summary, indent=2, ensure_ascii=False))
    else:
        print(
            f"[omb-weather-bridge] synced_at={summary['synced_at']} "
            f"tools={summary['mcp_tools_count']} "
            f"actions={len(summary['actions'])} "
            f"total_tasks={summary['total_omb_tasks']} "
            f"execution_authorized={summary['execution_authorized']}"
        )
        for act in summary["actions"]:
            print(
                f"  - {act['action']:8s} {act['task_id']} v{act['version']} "
                f"state={act['state']} p={act.get('priority')} | {act['title']}"
            )


if __name__ == "__main__":
    main()
