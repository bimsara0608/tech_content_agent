"""
Automated Quality Assurance & Risk Gate Engine (Gates A-E).
"""

from src.review.engine import (
    GateResult,
    ReviewEngine,
    ReviewReport,
    compute_trigram_overlap_percent,
)

__all__ = [
    "GateResult",
    "ReviewEngine",
    "ReviewReport",
    "compute_trigram_overlap_percent",
]
