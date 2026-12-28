"""Import trusted user hooks by name without serializing executable objects."""

from importlib import import_module


def reference(value):
    """Return a portable import path. Never pickle agent or trainer code."""
    if callable(value):
        module = getattr(value, "__module__", None)
        name = getattr(value, "__qualname__", None)
        if not module or not name or getattr(import_module(module), name, None) is not value:
            raise ValueError("Use a top-level function from an importable project module")
        value = f"{module}:{name}"
    module, _, name = value.partition(":") if isinstance(value, str) else ("", "", "")
    if (
        module == "__main__"
        or not all(p.isidentifier() for p in module.split("."))
        or not name.isidentifier()
    ):
        raise ValueError("Use an importable module:function reference")
    return value


def resolve(ref):
    module, name = reference(ref).split(":")
    fn = getattr(import_module(module), name, None)
    if not callable(fn):
        raise ValueError(f"Expected a callable at {ref}")
    return fn
