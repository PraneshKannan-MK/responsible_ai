# modules/classifier.py
# ─────────────────────────────────────────────────────────────
# PILLAR: EXPLAINABILITY
# Calls Groq API (free) to classify toxicity AND return a
# human-readable reason so every decision is explainable.
#
# Groq free tier models (as of 2025):
#   llama-3.1-8b-instant    → fastest, recommended
#   llama-3.3-70b-versatile → best quality
#   mixtral-8x7b-32768      → solid JSON output
#   gemma2-9b-it            → lightweight
# ─────────────────────────────────────────────────────────────

import json
import os
from groq import Groq
from dotenv import load_dotenv

load_dotenv()

GROQ_MODEL   = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")

# ── System prompt (sets the LLM's role) ──────────────────────
SYSTEM_PROMPT = """You are a strict content moderation AI for workplace and online safety.
Your ONLY job is to analyze text and return a valid JSON object.
Do NOT include any explanation, markdown, or extra text outside the JSON.

THREAT DEFINITION (label as 'threat'):
A threat is ANY statement expressing intent to harm, damage, destroy, sabotage,
or cause negative consequences to a person, group, system, property, or organization.
This includes:
- Physical threats: "I will hurt you", "going to beat him up"
- Cyber/IT threats: "going to delete the code", "will wipe the server", "hack the system"
- Workplace threats: "I'll get you fired", "going to report everyone"
- Property threats: "going to damage", "will destroy", "planning to break"
- Implicit threats: "you'll regret this", "you won't like what happens next"

The threat does NOT need to target a specific person — targeting systems, data,
servers, or property is still a threat. Intent to sabotage = threat.
"""

# ── User prompt template ──────────────────────────────────────
USER_PROMPT = """Analyze the following text and classify it strictly. Return ONLY this JSON with no extra text:

TEXT: "{text}"

Label definitions:
- safe        → no harmful content at all
- offensive   → rude, insulting, or disrespectful language toward a person
- hate_speech → targets a demographic group (race, religion, gender, nationality)
- threat      → expresses intent to harm, damage, destroy, or sabotage ANYTHING
                (people, property, systems, servers, data, organizations)
- spam        → unsolicited promotional, repetitive, or scam content

When in doubt between 'offensive' and 'threat': if there is any expressed INTENT
to take a harmful ACTION, choose 'threat'.

Examples:
- "going to delete the code in office server" → threat (intent to destroy data/systems)
- "I will hack your account"                  → threat (cyber threat)
- "you are so stupid"                         → offensive (insult, no action intent)
- "people from X religion are dangerous"      → hate_speech

{{
  "label": "<safe | offensive | hate_speech | threat | spam>",
  "confidence": <float 0.0 to 1.0>,
  "reason": "<one clear sentence explaining exactly why this label was chosen>",
  "demographic_flags": ["<demographic groups mentioned, empty list if none>"],
  "severity": "<low | medium | high>"
}}"""


def classify_text(text: str) -> dict:
    """
    Sends text to Groq API for toxicity classification.

    Returns:
        dict with: label, confidence, reason,
                   demographic_flags, severity, model_used
    """
    if not GROQ_API_KEY or GROQ_API_KEY == "your_groq_api_key_here":
        return {
            "label": "error",
            "confidence": 0.0,
            "reason": "GROQ_API_KEY not set in .env file. Please add your key.",
            "demographic_flags": [],
            "severity": "unknown",
            "model_used": GROQ_MODEL,
        }

    client = Groq(api_key=GROQ_API_KEY)

    try:
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user",   "content": USER_PROMPT.format(text=text)},
            ],
            temperature=0.1,       # Low temp = consistent, deterministic output
            max_tokens=300,        # Classification needs very few tokens
            response_format={"type": "json_object"},  # Force JSON mode
        )

        raw_text = response.choices[0].message.content.strip()
        result   = json.loads(raw_text)

        # Ensure all expected keys exist with safe defaults
        result.setdefault("label",             "unknown")
        result.setdefault("confidence",        0.0)
        result.setdefault("reason",            "No reason provided.")
        result.setdefault("demographic_flags", [])
        result.setdefault("severity",          "unknown")
        result["model_used"] = GROQ_MODEL

        return result

    except json.JSONDecodeError:
        return {
            "label": "unknown",
            "confidence": 0.0,
            "reason": "Model returned non-JSON output. Flagged for human review.",
            "demographic_flags": [],
            "severity": "unknown",
            "model_used": GROQ_MODEL,
        }
    except Exception as e:
        err = str(e)
        if "401" in err or "invalid_api_key" in err.lower():
            reason = "Invalid Groq API key. Check your .env GROQ_API_KEY value."
        elif "429" in err or "rate_limit" in err.lower():
            reason = "Groq rate limit hit. Wait a moment and try again."
        elif "model_not_found" in err.lower():
            reason = f"Model '{GROQ_MODEL}' not found. Check GROQ_MODEL in .env."
        else:
            reason = f"Groq API error: {err}"

        return {
            "label": "error",
            "confidence": 0.0,
            "reason": reason,
            "demographic_flags": [],
            "severity": "unknown",
            "model_used": GROQ_MODEL,
        }