from __future__ import annotations

from datetime import datetime, timezone

from weather_execution_gateway.paper.toctou_guard import (
    SignedProposal,
    compute_immutable_proposal_id,
    verify_proposal_for_paper_execution,
)


def _make_signed_proposal(
    *,
    limit_price: float = 0.365,
    expires_at_utc: str = "2026-12-29T14:10:00+00:00",
    sig: str = "sig-hw-001",
    regime_flag: str = "ALIGNED",
) -> SignedProposal:
    pid = compute_immutable_proposal_id(
        market_id="8085576",
        bucket="13C",
        side="BUY",
        limit_price=limit_price,
        max_size=25.0,
        model_version="station_bucket_v1",
        regime_flag=regime_flag,
        expires_at_utc=expires_at_utc,
    )
    return SignedProposal(
        proposal_id=pid,
        market_id="8085576",
        bucket="13C",
        side="BUY",
        limit_price=limit_price,
        max_size=25.0,
        model_version="station_bucket_v1",
        regime_flag=regime_flag,
        expires_at_utc=expires_at_utc,
        operator_signature=sig,
        signed_proposal_id=pid,
    )


def test_toctou_passes_when_signature_ttl_and_clob_are_valid() -> None:
    prop = _make_signed_proposal()
    res = verify_proposal_for_paper_execution(
        prop,
        live_clob_price=0.375,  # +0.01 <= 0.02 max_slippage
        live_regime_flag="ALIGNED",
        now_utc=datetime(2026, 12, 29, 14, 5, 0, tzinfo=timezone.utc),
    )
    assert res["accepted"] is True
    assert res["decision"] == "PAPER_AUTHORIZED_DRY_RUN"
    assert res["live_execution_authorized"] is False
    assert res["execution_mode"] == "PAPER_ONLY"


def test_toctou_rejects_expired_ttl_and_revokes_signature() -> None:
    revoked: set[str] = set()
    prop = _make_signed_proposal(sig="sig-expired")
    res = verify_proposal_for_paper_execution(
        prop,
        live_clob_price=0.365,
        live_regime_flag="ALIGNED",
        now_utc=datetime(2026, 12, 29, 14, 10, 1, tzinfo=timezone.utc),
        revoked_signatures=revoked,
    )
    assert res["accepted"] is False
    assert res["decision"] == "REJECTED_TTL_EXPIRED"
    assert res["signature_revoked"] is True
    assert "sig-expired" in revoked


def test_toctou_rejects_slippage_and_revokes_signature() -> None:
    revoked: set[str] = set()
    prop = _make_signed_proposal(limit_price=0.365, sig="sig-slip")
    res = verify_proposal_for_paper_execution(
        prop,
        live_clob_price=0.41,  # +0.045 > 0.02 max_slippage
        live_regime_flag="ALIGNED",
        now_utc=datetime(2026, 12, 29, 14, 5, 0, tzinfo=timezone.utc),
        revoked_signatures=revoked,
    )
    assert res["accepted"] is False
    assert res["decision"] == "REJECTED_SLIPPAGE_EXCEEDED"
    assert "sig-slip" in revoked

    # Replaying revoked signature must be rejected even if price returns
    replay = verify_proposal_for_paper_execution(
        prop,
        live_clob_price=0.365,
        live_regime_flag="ALIGNED",
        now_utc=datetime(2026, 12, 29, 14, 6, 0, tzinfo=timezone.utc),
        revoked_signatures=revoked,
    )
    assert replay["accepted"] is False
    assert replay["decision"] == "REJECTED_SIGNATURE_REVOKED"


def test_toctou_rejects_live_regime_divergence() -> None:
    prop = _make_signed_proposal(sig="sig-div")
    res = verify_proposal_for_paper_execution(
        prop,
        live_clob_price=0.365,
        live_regime_flag="NO_TRADE_REGIME_DIVERGENCE",
        now_utc=datetime(2026, 12, 29, 14, 5, 0, tzinfo=timezone.utc),
    )
    assert res["accepted"] is False
    assert res["decision"] == "REJECTED_REGIME_DIVERGENCE"
    assert res["live_execution_authorized"] is False
