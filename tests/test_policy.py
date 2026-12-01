"""Tests for AutonomyPolicy, HITL gate, and LoopDetector."""

from pathlib import Path
import pytest

from aegis_secops.engine.policy import (
    AutonomyPolicy,
    HumanApprovalRequired,
    LoopDetector,
    PolicyViolation,
)


def test_workspace_confinement(tmp_path: Path) -> None:
    policy = AutonomyPolicy(tmp_path)
    inside = policy.resolve_workspace_path("logs/pfsense.log")
    assert inside == (tmp_path / "logs" / "pfsense.log").resolve()

    with pytest.raises(PolicyViolation):
        policy.resolve_workspace_path("../etc/passwd")


def test_command_safety_and_hitl_gate(tmp_path: Path) -> None:
    policy = AutonomyPolicy(tmp_path, allow_shell=True, hitl_approval=True)
    policy.check_command("python3 --version")

    with pytest.raises(PolicyViolation):
        policy.check_command("rm -rf /")

    with pytest.raises(HumanApprovalRequired):
        policy.check_command("rm temp_alert.log")

    policy.grant_once("cmd:rm temp_alert.log")
    policy.check_command("rm temp_alert.log")


def test_loop_detector() -> None:
    ld = LoopDetector(window=6, repeat_threshold=3)
    assert ld.record_and_check("rag_search", {"query": "dpdp"}) is False
    assert ld.record_and_check("rag_search", {"query": "dpdp"}) is False
    assert ld.record_and_check("rag_search", {"query": "dpdp"}) is True
