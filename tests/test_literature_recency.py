"""Tests for the literature recency fields (published_at / checked_at)."""

from __future__ import annotations

from datetime import date

from arx.literature.search import Paper


def test_to_dict_carries_recency_fields():
    p = Paper(
        title="T",
        year=2026,
        published_at="2026-12-10T18:59:30Z",
        checked_at="2026-12-11",
    )
    d = p.to_dict()
    assert d["published_at"] == "2026-12-10T18:59:30Z"
    assert d["checked_at"] == "2026-12-11"


def test_recency_ok_true_inside_window():
    p = Paper(title="T", checked_at="2026-12-11")
    assert p.recency_ok(max_age_days=180, today=date(2027, 6, 8)) is True


def test_recency_ok_false_outside_window():
    p = Paper(title="T", checked_at="2026-12-11")
    assert p.recency_ok(max_age_days=180, today=date(2027, 6, 10)) is False


def test_unchecked_is_not_fresh():
    # Empty checked_at means "never checked"; it must not be read as fresh.
    assert Paper(title="T").recency_ok(today=date(2026, 12, 31)) is False


def test_malformed_checked_at_is_not_fresh():
    assert Paper(title="T", checked_at="not-a-date").recency_ok(today=date(2026, 12, 31)) is False
