"""Candidate-vs-champion comparison and rollback (Module 11.4). No MLflow server needed."""

import pytest

from governance.model_comparison import compare, format_report
from governance.rollback import pick_target_version, rollback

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


# ---- rollback ----------------------------------------------------------------


def test_rollback_picks_the_highest_older_version():
    assert pick_target_version(["1", "2", "3", "5"], current=5) == 3
    assert pick_target_version(["1", "2", "3", "5"], current=3) == 2


def test_rollback_with_no_older_version_raises():
    with pytest.raises(ValueError, match="nothing to roll back"):
        pick_target_version(["4", "5"], current=4)


def test_rollback_to_a_chosen_version_is_checked():
    assert pick_target_version(["1", "2", "3"], current=3, to_version=1) == 1
    with pytest.raises(ValueError, match="does not exist"):
        pick_target_version(["1", "2", "3"], current=3, to_version=9)
    with pytest.raises(ValueError, match="already the champion"):
        pick_target_version(["1", "2", "3"], current=3, to_version=3)


class FakeClient:
    def __init__(self, champion, versions):
        self.alias = {"champion": str(champion)}
        self.versions = versions
        self.tags = {}

    def get_model_version_by_alias(self, name, alias):
        return type("MV", (), {"version": self.alias[alias]})()

    def search_model_versions(self, query):
        return [type("MV", (), {"version": v})() for v in self.versions]

    def set_registered_model_alias(self, name, alias, version):
        self.alias[alias] = version

    def set_model_version_tag(self, name, version, key, value):
        self.tags[(version, key)] = value


def test_rollback_moves_the_alias_and_tags_the_version():
    client = FakeClient(champion=4, versions=["1", "2", "4"])
    assert rollback("m", "champion", client=client) == (4, 2)
    assert client.alias["champion"] == "2"
    assert client.tags[("2", "rolled_back_from")] == "4"


def test_rollback_dry_run_changes_nothing():
    client = FakeClient(champion=4, versions=["1", "2", "4"])
    assert rollback("m", "champion", dry_run=True, client=client) == (4, 2)
    assert client.alias["champion"] == "4"
    assert client.tags == {}
