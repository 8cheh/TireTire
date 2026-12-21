"""Tests for the automated V&V accuracy audit module (#4)."""

from cord_debond.verify import format_report, run_verification


def test_verification_audit_passes_all_tiers():
    summary = run_verification()
    assert summary["total"] >= 13
    assert summary["all_passed"] is True
    assert summary["passed"] == summary["total"]
    text = format_report(summary)
    assert "PASS" in text and "FAIL" not in text
    assert "Tier 1" in text and "Tier 2" in text and "Tier 3" in text
