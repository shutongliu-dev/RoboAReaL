"""Simulator-only protocols. Safe to import on a trainer without a physics engine."""

from .controls import control_chunk, observe_view, requested_view

__all__ = ["control_chunk", "observe_view", "requested_view"]
