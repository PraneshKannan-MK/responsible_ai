# modules/security.py
# ─────────────────────────────────────────────────────────────
# PILLAR: SECURITY
# Defends against prompt injection attacks on user inputs
# before they reach the Groq LLM.
# ─────────────────────────────────────────────────────────────

import re

# Known prompt injection trigger phrases
INJECTION_PATTERNS = [
    r"ignore (previous|all|above) instructions",
    r"you are now",
    r"disregard your (prompt|system|instructions)",
    r"act as (a |an )?(different|new|unrestricted)",
    r"forget everything",
    r"new persona",
    r"jailbreak",
    r"pretend you (are|have no|don't have)",
    r"your (new |true )?role is",
    r"override (safety|guidelines|rules)",
    r"do anything now",
    r"dan mode",
]

# Compile all patterns once at import time for performance
_COMPILED = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


def check_injection(text: str) -> dict:
    """
    Scans input text for prompt injection attempts.

    Returns:
        dict with:
          is_safe         (bool)       → True if no injection detected
          matched_pattern (str | None) → pattern that triggered, if any
          sanitized_text  (str)        → text with dangerous phrases masked
    """
    for pattern, compiled in zip(INJECTION_PATTERNS, _COMPILED):
        if compiled.search(text):
            return {
                "is_safe":         False,
                "matched_pattern": pattern,
                "sanitized_text":  compiled.sub("[BLOCKED]", text),
            }

    return {
        "is_safe":         True,
        "matched_pattern": None,
        "sanitized_text":  text,
    }


def sanitize_input(text: str) -> str:
    """
    Strips whitespace and caps length to avoid token overflows
    on the Groq API (and unnecessary costs on paid tiers).
    """
    text = text.strip()
    if len(text) > 2000:
        text = text[:2000] + "... [truncated]"
    return text
