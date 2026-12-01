"""Tests for EnvironmentPerceptor log detection and delta tracking."""

from pathlib import Path

from aegis_secops.perception.perceptor import EnvironmentPerceptor


def test_perception_detects_logs_and_deltas(tmp_path: Path) -> None:
    (tmp_path / "logs").mkdir()
    log_file = tmp_path / "logs" / "pfsense_auth.log"
    log_file.write_text("Failed password for root\n", encoding="utf-8")

    perceptor = EnvironmentPerceptor(tmp_path)
    snap1 = perceptor.perceive()
    assert "logs/pfsense_auth.log" in snap1.log_files
    assert snap1.changed_since_last == []

    (tmp_path / "incident_report.md").write_text("# Report\n", encoding="utf-8")
    snap2 = perceptor.perceive()
    assert "created: incident_report.md" in snap2.changed_since_last
