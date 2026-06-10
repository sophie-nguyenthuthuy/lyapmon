"""Alert sinks. An alerter is any callable taking a Verdict.

WebhookAlerter posts a Slack-compatible JSON payload, so it works unchanged
with Slack incoming webhooks, Mattermost, Discord (``/slack`` endpoint), and
most on-call routers.
"""

from __future__ import annotations

import json
import logging
import urllib.request

__all__ = ["LogAlerter", "WebhookAlerter", "format_verdict"]

logger = logging.getLogger("lyapmon")


def format_verdict(verdict) -> str:
    lines = [
        f"lyapmon: retraining loop is {verdict.status} (cycle {verdict.cycle_id})",
        f"V = {verdict.V:.4f}   dV = {verdict.delta_V:+.4f}   "
        f"drift = {verdict.drift_estimate:+.5f} (threshold {verdict.threshold:.5f})",
    ]
    if verdict.detectors_fired:
        lines.append(f"detectors fired: {', '.join(verdict.detectors_fired)}")
    if verdict.top_contributors:
        contrib = ", ".join(f"{name} ({share:.0%})" for name, share in verdict.top_contributors)
        lines.append(f"top contributors to V: {contrib}")
    return "\n".join(lines)


class LogAlerter:
    """Log WARNING/UNSTABLE verdicts via the standard logging module."""

    def __call__(self, verdict) -> None:
        if verdict.status == "UNSTABLE":
            logger.error(format_verdict(verdict))
        elif verdict.status == "WARNING":
            logger.warning(format_verdict(verdict))


class WebhookAlerter:
    """POST UNSTABLE verdicts as ``{"text": ...}`` to a webhook URL."""

    def __init__(self, url: str, timeout: float = 5.0, fire_on: tuple[str, ...] = ("UNSTABLE",)):
        self.url = url
        self.timeout = timeout
        self.fire_on = fire_on

    def __call__(self, verdict) -> None:
        if verdict.status not in self.fire_on:
            return
        payload = json.dumps({"text": format_verdict(verdict)}).encode()
        req = urllib.request.Request(
            self.url, data=payload, headers={"Content-Type": "application/json"}
        )
        try:
            urllib.request.urlopen(req, timeout=self.timeout)
        except Exception:
            # An unreachable chat webhook must never fail the pipeline task.
            logger.exception("lyapmon: webhook alert delivery failed")
