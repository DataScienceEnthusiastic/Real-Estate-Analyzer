from __future__ import annotations

from src.data_quality import assess_locality_data_confidence, score_market_data_quality


def test_data_quality_scoring_bands() -> None:
    high = score_market_data_quality(observation_count=35, latest_observation_age_days=30, has_verified_transactions=True)
    med = score_market_data_quality(observation_count=12, latest_observation_age_days=120, has_verified_transactions=False)
    low = score_market_data_quality(observation_count=0, latest_observation_age_days=None, has_verified_transactions=False)

    assert high.confidence_label == "high" and high.confidence_score >= 80
    assert med.confidence_label == "medium" and 50 <= med.confidence_score < 80
    assert low.confidence_label == "low" and low.confidence_score < 50
    assert "not verified comparable transactions" in low.reason


def test_default_locality_confidence_is_honestly_low() -> None:
    report = assess_locality_data_confidence()
    assert report.confidence_label == "low"
    assert len(report.warnings) > 0
