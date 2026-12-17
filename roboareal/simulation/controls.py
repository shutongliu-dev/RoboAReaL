"""Opt-in projections at *control* boundaries, never at physics substeps.

The wire format has no executable hooks. Only trusted adapters construct it.
A full observation is always the default for an unannotated action.
"""

from collections.abc import Mapping
from math import isfinite

from roboareal.capabilities import CapabilityError

CHUNK = "roboareal.controls.v1"
RESET_VIEW = "_roboareal_reset_view"
VIEWS = ("full", "state", "progress")


def check_view(view):
    if view not in VIEWS:
        raise ValueError(f"Unknown simulator observation view: {view!r}")
    return view


def control_chunk(controls, *, view="full"):
    """Encode one or more controls. Never expose 'progress' to the agent.

    'full' includes all sensors required by the policy. 'state' is a control
    boundary with fresh kinematics but no cameras. 'progress' is a non-final
    segment with only counters, reward, success and termination. It must not
    insert an extra forward pass. A terminal result always upgrades to full.
    """
    if not isinstance(controls, (list, tuple)) or not controls:
        raise ValueError("Expected a nonempty sequence of controls")
    return {"kind": CHUNK, "controls": controls, "view": check_view(view)}


def is_chunk(action):
    return isinstance(action, Mapping) and action.get("kind") == CHUNK


def requested_view(action):
    if not is_chunk(action):
        return "full"
    if action.keys() != {"kind", "controls", "view"}:
        raise ValueError("Expected only kind, controls and view in a control chunk")
    return check_view(action["view"])


def observe_view(adapter, view):
    """Read an observation without applying another action to the world."""
    if check_view(view) == "full":
        return adapter.observe()
    observe = getattr(adapter, "observe_view", None)
    if not callable(observe):
        raise CapabilityError("Simulator does not implement projected observations")
    return observe(view)


def split_controls(action, stride):
    """Yield aligned, non-overlapping prefixes ending with the requested view."""
    if not is_chunk(action) or type(stride) is not int or stride <= 0:
        raise ValueError("Only split control chunks at a positive integer stride")
    view = requested_view(action)
    controls = action["controls"]
    if not isinstance(controls, (list, tuple)) or not controls:
        raise ValueError("Expected at least one control in a chunk")
    for start in range(0, len(controls), stride):
        stop = start + stride
        yield control_chunk(controls[start:stop], view=view if stop >= len(controls) else "progress")


def checked_chunk(action, metadata):
    """Validate every row before executing even the first shared segment."""
    if not is_chunk(action):
        if isinstance(action, (list, tuple)) and action and not isinstance(action[0], (list, tuple)):
            action = [action]
        action = control_chunk(action)
    requested_view(action)
    controls = action["controls"]
    limit, width = metadata.get("max_controls"), metadata.get("control_width")
    bound = metadata.get("control_bound")
    if (
        type(limit) is not int
        or type(width) is not int
        or width < 1
        or type(bound) not in (int, float)
        or not isfinite(bound)
        or bound <= 0
    ):
        raise CapabilityError("Segmentation needs max_controls, control_width and control_bound")
    if (
        not isinstance(controls, (list, tuple))
        or not 1 <= len(controls) <= limit
        or any(
            not isinstance(row, (list, tuple))
            or len(row) != width
            or any(type(v) not in (float, int) or not -bound <= v <= bound for v in row)
            for row in controls
        )
    ):
        raise ValueError("Expected a bounded matrix of complete, normalized controls")
    return action
