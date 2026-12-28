"""Step 5: turn scores into a decision, and say whether the month may enter the history."""

import pandas as pd

ACCEPT, WARN, QUARANTINE = "ACCEPT", "WARN", "QUARANTINE"


def decide(schema_ok: bool, score: float, metrics: pd.DataFrame, detector: dict) -> str:
    """QUARANTINE on a schema problem or a high month score; WARN if any metric is unusual."""
    if not schema_ok or score >= detector["tau_q"]:
        return QUARANTINE
    # Metrics covered by the registry count here, so a known change still gives a WARN
    if (metrics["c"] >= detector["tau_w"]).any():
        return WARN
    return ACCEPT


def release(decision: str, policy: str, genuine: bool = True) -> tuple[bool, bool]:
    """Returns (enters the history, needed a person to review it).

    The reviewer is simulated: genuine months are released, injected damage is rejected.
    """
    if policy == "reviewed":
        needs_review = decision != ACCEPT
        return (genuine if needs_review else True), needs_review
    if policy == "auto_warn":
        return decision != QUARANTINE, False
    if policy == "never":
        return decision == ACCEPT, False
    raise ValueError(f"unknown history_policy: {policy}")
