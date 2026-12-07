"""Green score calculation."""


def score_coverage(coverage_pct: float, full_score_coverage_pct: float) -> int:
    """Return the 0-100 green score."""
    score = min(100.0, coverage_pct / full_score_coverage_pct * 100.0)
    return int(score + 0.5)


def score_label(coverage_pct: float, labels: dict[str, float]) -> str:
    """Map coverage percentage to the configured label band."""
    if coverage_pct < labels["low_max"]:
        return "Low"
    if coverage_pct < labels["moderate_max"]:
        return "Moderate"
    if coverage_pct < labels["good_max"]:
        return "Good"
    return "High"
