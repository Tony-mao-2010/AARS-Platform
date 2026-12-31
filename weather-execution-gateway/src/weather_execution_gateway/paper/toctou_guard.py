"""P1.1 Paper-mode anti-TOCTOU three-step verification guard for weather-execution-gateway.

Enforces three sequential checks before any paper-mode order intent can proceed:
1. Proposal integrity & operator signature binding (recomputed SHA-256 proposal_id + non-revoked signature).
2. Strict TTL check (default 10-minute expiry).
3. Live CLOB slippage & TAF regime-divergence re-check (invalidates signature on violation).

Hard safety invariant: live_execution_authorized is ALWAYS False (PAPER_ONLY / dry_run).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any


def compute_immutable_proposal_id(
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
    """Compute deterministic SHA-256 proposal_id over immutable execution proposal fields."""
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


@dataclass(frozen=True)
class SignedProposal:
    proposal_id: str
    market_id: str
    bucket: str
    side: str  # "BUY" or "SELL"
    limit_price: float
    max_size: float
    model_version: str
    regime_flag: str
    expires_at_utc: str
    operator_signature: str
    signed_proposal_id: str


def _parse_utc(ts: str) -> datetime:
    dt = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def verify_proposal_for_paper_execution(
    proposal: SignedProposal,
    *,
    live_clob_price: float | None,
    live_regime_flag: str,
    now_utc: datetime | None = None,
    max_slippage: float = 0.02,
    revoked_signatures: set[str] | None = None,
) -> dict[str, Any]:
    """Run P1.1 three-step anti-TOCTOU verification in strict PAPER_ONLY mode."""
    now = (now_utc or datetime.now(timezone.utc)).astimezone(timezone.utc)
    revoked = revoked_signatures if revoked_signatures is not None else set()

    def _reject(code: str, reason: str, *, revoke_sig: bool = True) -> dict[str, Any]:
        if revoke_sig and proposal.operator_signature:
            revoked.add(proposal.operator_signature)
        return {
            "accepted": False,
            "decision": code,
            "reason": reason,
            "proposal_id": proposal.proposal_id,
            "signature_revoked": revoke_sig and bool(proposal.operator_signature),
            "execution_mode": "PAPER_ONLY",
            "live_execution_authorized": False,
            "checked_at_utc": now.isoformat(),
        }

    # Step 1: Integrity hash & operator signature binding
    expected_id = compute_immutable_proposal_id(
        market_id=proposal.market_id,
        bucket=proposal.bucket,
        side=proposal.side,
        limit_price=proposal.limit_price,
        max_size=proposal.max_size,
        model_version=proposal.model_version,
        regime_flag=proposal.regime_flag,
        expires_at_utc=proposal.expires_at_utc,
    )
    if proposal.proposal_id != expected_id:
        return _reject("REJECTED_HASH_MISMATCH", "proposal_id does not match canonical payload hash")
    if not proposal.operator_signature or proposal.signed_proposal_id != proposal.proposal_id:
        return _reject("REJECTED_INVALID_SIGNATURE", "missing or mismatched operator signature binding")
    if proposal.operator_signature in revoked:
        return _reject("REJECTED_SIGNATURE_REVOKED", "operator signature was already revoked", revoke_sig=False)

    # Step 2: Strict TTL expiration check
    try:
        expires_dt = _parse_utc(proposal.expires_at_utc)
    except ValueError:
        return _reject("REJECTED_INVALID_TTL", "invalid expires_at_utc timestamp")
    if now > expires_dt:
        return _reject("REJECTED_TTL_EXPIRED", f"proposal expired at {proposal.expires_at_utc}")

    # Step 3: Live CLOB slippage & TAF regime re-verification
    if live_regime_flag == "NO_TRADE_REGIME_DIVERGENCE":
        return _reject(
            "REJECTED_REGIME_DIVERGENCE",
            "live TAF/NWP regime switched to NO_TRADE_REGIME_DIVERGENCE",
        )
    if live_clob_price is None:
        return _reject("REJECTED_MISSING_LIVE_CLOB", "live CLOB price unavailable for TOCTOU check")

    side = proposal.side.upper()
    if side == "BUY":
        adverse_slippage = float(live_clob_price) - float(proposal.limit_price)
    else:
        adverse_slippage = float(proposal.limit_price) - float(live_clob_price)

    if adverse_slippage > max_slippage + 1e-12:
        return _reject(
            "REJECTED_SLIPPAGE_EXCEEDED",
            f"adverse slippage {adverse_slippage:.4f} exceeds max_slippage {max_slippage:.4f}",
        )

    # All three checks passed (strictly paper-only dry-run)
    return {
        "accepted": True,
        "decision": "PAPER_AUTHORIZED_DRY_RUN",
        "reason": "signature_ttl_clob_regime_verified",
        "proposal_id": proposal.proposal_id,
        "adverse_slippage": round(adverse_slippage, 6),
        "signature_revoked": False,
        "execution_mode": "PAPER_ONLY",
        "live_execution_authorized": False,
        "checked_at_utc": now.isoformat(),
    }
