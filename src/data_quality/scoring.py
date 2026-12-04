from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional


@dataclass(frozen=True)
class DataQualityReport:
    """Transparent scoring of market/comparable observation coverage and recency."""

    source_count: int
    recent_observation_count: int
    latest_observation_date: Optional[str]
    confidence_score: float
    confidence_label: str
    warnings: list[str]
    reason: str = ""


def score_market_data_quality(
    observation_count: int,
    latest_observation_age_days: Optional[int],
    has_verified_transactions: bool = False,
    source_count: int = 1,
    latest_observation_date: Optional[str] = None,
) -> DataQualityReport:
    """Scores market data confidence on a transparent 0-100 scale without black-box claims."""
    score = 0
    if observation_count >= 30:
        score += 50
    elif observation_count >= 10:
        score += 35
    elif observation_count >= 5:
        score += 20
    elif observation_count > 0:
        score += 10

    if latest_observation_age_days is not None:
        if latest_observation_age_days <= 90:
            score += 30
        elif latest_observation_age_days <= 180:
            score += 20
        elif latest_observation_age_days <= 365:
            score += 10

    if has_verified_transactions:
        score += 20

    score = min(score, 100)

    if score >= 80:
        label = "high"
    elif score >= 50:
        label = "medium"
    else:
        label = "low"

    warnings: list[str] = []
    if observation_count == 0 or not has_verified_transactions:
        warnings.append(
            "Current values rely on locality-level aggregate assumptions, not verified comparable transactions."
        )
    if latest_observation_age_days is None or latest_observation_age_days > 180:
        warnings.append("Market data recency is older than 180 days or unverified; confirm active asking/closing prices.")
    if source_count <= 1:
        warnings.append("Single benchmark snapshot without multi-source cross-verification.")

    if observation_count == 0 and not has_verified_transactions:
        reason = "Current values are locality-level assumptions, not verified comparable transactions."
    else:
        age_str = f"{latest_observation_age_days} days old" if latest_observation_age_days is not None else "age unknown"
        verified_str = "verified transaction data included" if has_verified_transactions else "no verified transaction data"
        reason = f"{observation_count} observations, latest {age_str}, {verified_str}."

    return DataQualityReport(
        source_count=source_count,
        recent_observation_count=observation_count,
        latest_observation_date=latest_observation_date,
        confidence_score=float(score),
        confidence_label=label,
        warnings=warnings,
        reason=reason,
    )


def assess_locality_data_confidence(
    locality_metadata: Optional[dict[str, Any]] = None,
) -> DataQualityReport:
    """
    Evaluates the default Pune CSV benchmark row confidence honestly.
    Unless observation-level transaction logs are supplied, score stays Low.
    """
    meta = locality_metadata or {}
    obs_count = int(meta.get("observation_count", 0))
    age_days_raw = meta.get("latest_observation_age_days")
    age_days = int(age_days_raw) if age_days_raw is not None else None
    has_verified = bool(meta.get("has_verified_transactions", False))
    source_count = int(meta.get("source_count", 1))
    latest_date = meta.get("latest_observation_date")
    return score_market_data_quality(
        observation_count=obs_count,
        latest_observation_age_days=age_days,
        has_verified_transactions=has_verified,
        source_count=source_count,
        latest_observation_date=str(latest_date) if latest_date else None,
    )
