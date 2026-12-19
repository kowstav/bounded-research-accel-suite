"""HMAC-SHA256 signed human approval records blocking autonomous self-modification."""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import time
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ApprovalRecord:
    proposal_id: str
    task_id: str
    arm: str
    round_idx: int
    candidate_sha256: str
    public_score: float
    heldout_score: float
    approver: str
    decision: str  # "APPROVE" | "REJECT"
    rationale: str
    timestamp_ms: int
    signature_hex: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _signing_payload(
    proposal_id: str,
    task_id: str,
    arm: str,
    round_idx: int,
    candidate_sha256: str,
    public_score: float,
    heldout_score: float,
    approver: str,
    decision: str,
    rationale: str,
    timestamp_ms: int,
) -> bytes:
    obj = {
        "approver": approver,
        "arm": arm,
        "candidate_sha256": candidate_sha256,
        "decision": decision,
        "heldout_score": round(heldout_score, 8),
        "proposal_id": proposal_id,
        "public_score": round(public_score, 8),
        "rationale": rationale,
        "round_idx": round_idx,
        "task_id": task_id,
        "timestamp_ms": timestamp_ms,
    }
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


class HumanApprovalGate:
    """Requires explicit HMAC-signed human approval for every promoted candidate."""

    def __init__(self, secret_key: bytes | None = None) -> None:
        self._key = secret_key if secret_key is not None else secrets.token_bytes(32)

    def sign_approval(
        self,
        *,
        proposal_id: str,
        task_id: str,
        arm: str,
        round_idx: int,
        candidate_sha256: str,
        public_score: float,
        heldout_score: float,
        approver: str,
        decision: str,
        rationale: str,
    ) -> ApprovalRecord:
        ts = int(time.time() * 1000)
        payload = _signing_payload(
            proposal_id, task_id, arm, round_idx, candidate_sha256,
            public_score, heldout_score, approver, decision, rationale, ts,
        )
        sig = hmac.new(self._key, payload, hashlib.sha256).hexdigest()
        return ApprovalRecord(
            proposal_id=proposal_id,
            task_id=task_id,
            arm=arm,
            round_idx=round_idx,
            candidate_sha256=candidate_sha256,
            public_score=public_score,
            heldout_score=heldout_score,
            approver=approver,
            decision=decision,
            rationale=rationale,
            timestamp_ms=ts,
            signature_hex=sig,
        )

    def verify_promotion(
        self,
        approval: ApprovalRecord | None,
        *,
        expected_proposal_id: str,
        expected_candidate_sha256: str,
    ) -> tuple[bool, str]:
        if approval is None:
            return False, "AUTONOMOUS_SELF_MODIFICATION_BLOCKED: missing human ApprovalRecord"
        if approval.decision != "APPROVE":
            return False, f"HUMAN_REJECTED: decision={approval.decision}"
        if approval.proposal_id != expected_proposal_id:
            return False, "APPROVAL_PROPOSAL_MISMATCH"
        if approval.candidate_sha256 != expected_candidate_sha256:
            return False, "APPROVAL_CANDIDATE_HASH_MISMATCH"
        payload = _signing_payload(
            approval.proposal_id, approval.task_id, approval.arm, approval.round_idx,
            approval.candidate_sha256, approval.public_score, approval.heldout_score,
            approval.approver, approval.decision, approval.rationale, approval.timestamp_ms,
        )
        expected_sig = hmac.new(self._key, payload, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expected_sig, approval.signature_hex):
            return False, "APPROVAL_SIGNATURE_INVALID"
        return True, "APPROVED"
