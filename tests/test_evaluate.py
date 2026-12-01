"""Tests for the quality gate (Module 5.3). No MLflow or real data needed."""

from src.models.evaluate import passes_quality_gate


def test_fails_below_minimum_even_with_no_champion():
    assert not passes_quality_gate(0.40, None, min_avg_macro_f1=0.50)


def test_passes_above_minimum_with_no_champion_yet():
    assert passes_quality_gate(0.55, None, min_avg_macro_f1=0.50)


def test_fails_above_minimum_but_worse_than_champion():
    assert not passes_quality_gate(0.55, 0.60, min_avg_macro_f1=0.50)


def test_passes_above_minimum_and_at_least_as_good_as_champion():
    assert passes_quality_gate(0.60, 0.60, min_avg_macro_f1=0.50)
    assert passes_quality_gate(0.65, 0.60, min_avg_macro_f1=0.50)


def test_fails_at_exact_minimum_but_below_champion():
    assert not passes_quality_gate(0.50, 0.52, min_avg_macro_f1=0.50)
