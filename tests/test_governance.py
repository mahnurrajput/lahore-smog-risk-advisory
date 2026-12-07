"""Candidate-vs-champion comparison and rollback (Module 11.4). No MLflow server needed."""

from governance.model_comparison import compare, format_report

LABELS = ["risk_0_5h", "risk_5_10h", "risk_10_15h"]


def metrics(f1, acc=0.8):
    m = {f"macro_f1_{label}": f1 for label in LABELS}
    m.update({f"accuracy_{label}": acc for label in LABELS})
    m["avg_macro_f1"] = f1
    return m


def test_candidate_better_than_champion_passes():
    result = compare(metrics(0.50), metrics(0.45), LABELS, 0.35)
    assert result["would_pass_gate"] is True
    assert len(result["rows"]) == 3


def test_candidate_worse_than_champion_fails():
    result = compare(metrics(0.40), metrics(0.45), LABELS, 0.35)
    assert result["would_pass_gate"] is False


def test_candidate_below_minimum_fails_even_without_champion():
    result = compare(metrics(0.30), None, LABELS, 0.35)
    assert result["would_pass_gate"] is False
    assert result["champion_avg_macro_f1"] is None


def test_failed_gate_demo_value_blocks_everything():
    # The documented demo: minimum set to 0.99 once, so no realistic model passes.
    assert compare(metrics(0.50), metrics(0.45), LABELS, 0.99)["would_pass_gate"] is False


def test_report_shows_verdict_and_difference():
    text = format_report(compare(metrics(0.50), metrics(0.45), LABELS, 0.35))
    assert "WOULD PASS" in text
    assert "+0.0500" in text
    assert "no champion" in format_report(compare(metrics(0.50), None, LABELS, 0.35))
