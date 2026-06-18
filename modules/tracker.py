# modules/tracker.py
# ─────────────────────────────────────────────────────────────
# PILLAR: ACCOUNTABILITY
# Logs every classification to MLflow for:
#   - Full audit trails
#   - Model drift monitoring over time
#   - Human review decision traceability
# ─────────────────────────────────────────────────────────────

import mlflow
import json
import os
import pandas as pd
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "./mlruns")
EXPERIMENT_NAME     = "content_moderation_groq"

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


def get_or_create_experiment() -> str:
    """Returns the experiment ID, creating it if it doesn't exist."""
    experiment = mlflow.get_experiment_by_name(EXPERIMENT_NAME)
    if experiment is None:
        return mlflow.create_experiment(EXPERIMENT_NAME)
    return experiment.experiment_id


def log_classification(
    text: str,
    classification: dict,
    sent_to_review: bool = False,
    reviewer_decision: str = None,
) -> str:
    """
    Logs a complete classification event to MLflow.

    Args:
        text              → original input text
        classification    → result dict from classifier.py
        sent_to_review    → True if confidence was below threshold
        reviewer_decision → human decision string if reviewed

    Returns:
        run_id (str) for UI display and traceability
    """
    experiment_id = get_or_create_experiment()

    with mlflow.start_run(experiment_id=experiment_id) as run:

        # ── Parameters — what went in ──────────────────────
        mlflow.log_param("model",           classification.get("model_used", "unknown"))
        mlflow.log_param("input_length",    len(text))
        mlflow.log_param("label",           classification.get("label", "unknown"))
        mlflow.log_param("severity",        classification.get("severity", "unknown"))
        mlflow.log_param("sent_to_review",  sent_to_review)

        if reviewer_decision:
            mlflow.log_param("reviewer_decision", reviewer_decision)

        # ── Metrics — quantitative signals ────────────────
        mlflow.log_metric("confidence", classification.get("confidence", 0.0))
        mlflow.log_metric(
            "demographic_group_count",
            len(classification.get("demographic_flags", [])),
        )

        # ── Artifact — full JSON record ────────────────────
        record = {
            "timestamp":         datetime.now().isoformat(),
            "input_text":        text[:500],   # cap for privacy
            "classification":    classification,
            "sent_to_review":    sent_to_review,
            "reviewer_decision": reviewer_decision,
        }
        mlflow.log_text(
            json.dumps(record, indent=2),
            "classification_record.json",
        )

        return run.info.run_id


def fetch_recent_runs(n: int = 100) -> pd.DataFrame:
    """
    Fetches recent MLflow runs as a DataFrame for analytics tab.

    Returns:
        DataFrame with: run_id, label, severity, confidence,
                        sent_to_review, timestamp
    """
    experiment_id = get_or_create_experiment()

    try:
        runs = mlflow.search_runs(
            experiment_ids=[experiment_id],
            max_results=n,
            order_by=["start_time DESC"],
        )

        if runs.empty:
            return pd.DataFrame()

        col_map = {
            "run_id":                "run_id",
            "params.label":          "label",
            "params.severity":       "severity",
            "params.sent_to_review": "sent_to_review",
            "metrics.confidence":    "confidence",
            "start_time":            "timestamp",
        }

        available = {k: v for k, v in col_map.items() if k in runs.columns}
        df = runs[list(available.keys())].rename(columns=available)
        df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
        return df.reset_index(drop=True)

    except Exception:
        return pd.DataFrame()
