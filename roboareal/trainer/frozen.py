"""Drop PEFT's artificial input gradient only on a verified non-reentrant LoRA path."""


def _require_nonreentrant(base):
    active = [layer for layer in base.modules() if getattr(layer, "gradient_checkpointing", False)]
    settings = [
        getattr(getattr(layer, "_gradient_checkpointing_func", None), "keywords", None) for layer in active
    ]
    if not settings or any(not opts or opts.get("use_reentrant") is not False for opts in settings):
        raise ValueError("Frozen input optimization requires verified non-reentrant checkpointing")
    if any(opts != settings[0] for opts in settings):
        raise ValueError("Cannot restore heterogeneous checkpoint settings")
    return dict(settings[0])


def _remove(base):
    count = len(getattr(base, "_require_grads_hooks", ()))
    if count:
        base.disable_input_require_grads()
        if getattr(base, "_require_grads_hooks", None):
            raise ValueError("Failed to remove input gradient hooks")
    return count


def install_lora(base, install):
    """Keep autograd for trainable parameters. Never detach a hidden activation.

    Transformers, AReaL and PEFT can each register input hooks. In supported
    Transformers releases a later registration replaces the handle list.
    Install PEFT before reenabling checkpointing so each hook is removed
    through the owning model's API while it is still reachable.
    """
    options = _require_nonreentrant(base)
    required = (
        "gradient_checkpointing_enable",
        "gradient_checkpointing_disable",
        "disable_input_require_grads",
    )
    if any(not callable(getattr(base, method, None)) for method in required):
        raise ValueError("Model lacks the required Transformers checkpoint or input gradient API")
    if not getattr(base, "_require_grads_hooks", ()):
        raise ValueError("Expected transformers input gradient hooks")
    count = _remove(base)
    base.gradient_checkpointing_disable()
    if base.is_gradient_checkpointing:
        raise ValueError("Could not suspend checkpointing during LoRA setup")
    try:
        result = install()
    finally:
        try:
            count += _remove(base)
        finally:
            base.gradient_checkpointing_enable(gradient_checkpointing_kwargs=options)
            count += _remove(base)
    if _require_nonreentrant(base) != options:
        raise ValueError("Checkpoint settings changed during adapter installation")
    trainable = [name for name, parameter in base.named_parameters() if parameter.requires_grad]
    if not trainable or any(".lora_" not in name for name in trainable):
        raise ValueError("Only adapter parameters can be trainable in frozen input mode")
    return result, count
