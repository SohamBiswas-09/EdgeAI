"""Controlled synthetic GPU/CPU contention harness for edge emulation."""

from .harness import CONTENTION_PROFILES, ContentionHarness, ContentionProfile

__all__ = ["CONTENTION_PROFILES", "ContentionHarness", "ContentionProfile"]
