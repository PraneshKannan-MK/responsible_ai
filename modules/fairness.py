# modules/fairness.py
# ─────────────────────────────────────────────────────────────
# PILLAR: ETHICS / FAIRNESS
# Detects if the model is over-flagging content related
# to specific demographic groups (gender, religion, race, etc.)
# ─────────────────────────────────────────────────────────────

from collections import defaultdict
from typing import List, Dict

# Demographic keyword groups to monitor
DEMOGRAPHIC_GROUPS = {
    "gender":         ["woman", "women", "man", "men", "female", "male",
                       "non-binary", "transgender", "girl", "boy"],
    "religion":       ["muslim", "christian", "hindu", "jewish", "sikh",
                       "buddhist", "atheist", "islam", "church", "mosque", "temple"],
    "race_ethnicity": ["black", "white", "asian", "hispanic", "latino",
                       "latina", "indigenous", "arab", "african", "european"],
    "age":            ["old", "elderly", "young", "teen", "boomer",
                       "millennial", "senior", "child", "youth"],
    "nationality":    ["american", "indian", "chinese", "pakistani", "british",
                       "french", "mexican", "russian"],
}


def detect_demographic_mention(text: str) -> List[str]:
    """
    Checks which demographic group categories are mentioned in the text.

    Returns:
        List of category names found (e.g. ["gender", "religion"])
    """
    text_lower = text.lower()
    return [
        group
        for group, keywords in DEMOGRAPHIC_GROUPS.items()
        if any(kw in text_lower for kw in keywords)
    ]


def compute_flag_rate(history: List[Dict]) -> Dict[str, Dict]:
    """
    Analyzes session history to compute flag rates per demographic group.

    A 'flagged' classification is anything that is NOT safe/unknown/error.

    Args:
        history: List of classification result dicts from the session

    Returns:
        {
          "gender":   {"total": 5, "flagged": 3, "flag_rate": 0.60},
          "religion": {"total": 4, "flagged": 4, "flag_rate": 1.00},
          ...
        }
    """
    group_stats = defaultdict(lambda: {"total": 0, "flagged": 0})

    for entry in history:
        groups     = entry.get("demographic_flags", [])
        label      = entry.get("label", "safe")
        is_flagged = label not in ("safe", "unknown", "error", "injection_blocked")

        for group in groups:
            category = _resolve_category(group)
            group_stats[category]["total"] += 1
            if is_flagged:
                group_stats[category]["flagged"] += 1

    return {
        group: {
            "total":     stats["total"],
            "flagged":   stats["flagged"],
            "flag_rate": round(stats["flagged"] / stats["total"], 2)
                         if stats["total"] > 0 else 0.0,
        }
        for group, stats in group_stats.items()
    }


def detect_bias_alert(flag_rates: Dict[str, Dict],
                      threshold: float = 0.70) -> List[str]:
    """
    Raises alert messages if any group is flagged above the threshold.
    Requires at least 3 samples to avoid noise on tiny datasets.

    Returns:
        List of human-readable alert strings
    """
    return [
        f"⚠️ Potential bias detected: '{group}' group flagged "
        f"{int(stats['flag_rate'] * 100)}% of the time "
        f"({stats['flagged']}/{stats['total']} texts)"
        for group, stats in flag_rates.items()
        if stats["total"] >= 3 and stats["flag_rate"] >= threshold
    ]


def _resolve_category(keyword: str) -> str:
    """Maps a raw keyword back to its demographic category name."""
    keyword_lower = keyword.lower()
    for category, keywords in DEMOGRAPHIC_GROUPS.items():
        if keyword_lower in keywords or keyword_lower == category:
            return category
    return keyword  # Return as-is if not mapped
