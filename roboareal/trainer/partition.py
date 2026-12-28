"""Split a fully weighted RUA group into lockstep data-parallel microbatches."""


def uses_vision(batch):
    """The supported external capture schema supplies one or more image payloads."""
    return any("pixel_values" in item for item in batch.get("multi_modal_input", ()))


def partition(batches, world):
    if world < 1 or not batches:
        raise ValueError("Missing data or invalid world size")
    if world == 1:
        return [list(batches)]
    # A text-only turn skips sharded visual layers. Equal row counts alone do
    # not imply equal all-gather counts. Split *within* each execution path.
    shards = [[] for _ in range(world)]
    for visual in (False, True):
        subset = [row for row in batches if uses_vision(row) == visual]
        if subset:
            for shard, rows in zip(shards, _partition_path(subset, world), strict=True):
                shard.extend(rows)
    return shards


def _partition_path(batches, world):
    parts = list(batches)
    # An odd number of tool calls would deadlock synchronous FSDP. Split the
    # supervised positions of a long answer while preserving its causal prefix.
    while len(parts) % world:
        index = max(range(len(parts)), key=lambda i: int(parts[i]["loss_mask"].sum()))
        batch = parts[index]
        mask = batch["loss_mask"]
        if int(mask.sum()) < 2:
            raise ValueError("Insufficient answer tokens to form lockstep microbatches")
        left = mask * (mask.flatten().cumsum(0).view_as(mask) <= int(mask.sum()) // 2)
        parts[index] = {**batch, "loss_mask": left}
        parts.append({**batch, "loss_mask": mask - left})
    ordered = sorted(parts, key=lambda row: row["input_ids"].numel(), reverse=True)
    shards = [[] for _ in range(world)]
    for i in range(0, len(ordered), world):
        for lane, row in enumerate(ordered[i : i + world]):
            rank = lane if i // world % 2 == 0 else world - lane - 1
            shards[rank].append(row)
    return shards


def align_vision_microbatches(layout, ranks):
    """Align collective order after AReaL's length sort and preserve output order.

    Only mixed-modality distributed batches need a second permutation. The
    controller feeds one call per microbatch in this case. Move the original
    and padded rows together, never modify token sequences or image payloads.
    """
    visual = tuple("pixel_values" in row for row in layout.padded_mbs)
    mixed = any(visual) and not all(visual)
    packed = mixed and (layout.forward_indices is None or len(layout.forward_indices) != len(visual))
    signatures = ranks.gather((len(visual), sum(visual), packed))
    if len(set(signatures)) != 1 or packed:
        raise ValueError(f"Cannot align FSDP image and text collectives across ranks: {signatures}")
    return order_modalities(layout)


def order_modalities(layout):
    """Put text calls first, preserving AReaL's inverse output permutation."""
    visual = tuple("pixel_values" in row for row in layout.padded_mbs)
    if not any(visual) or all(visual):
        return layout
    if layout.forward_indices is None or len(layout.forward_indices) != len(visual):
        raise ValueError("Mixed vision and text alignment requires one call per microbatch")
    order = sorted(range(len(visual)), key=visual.__getitem__)
    for name in (
        "mbs",
        "padded_mbs",
        "group_lens",
        "padding_lengths",
        "padded_to_lengths",
        "align_to_lengths",
        "old_cu_seqlens_list",
        "forward_indices",
    ):
        seq = getattr(layout, name, None)
        if seq is not None:
            if len(seq) != len(order):
                raise ValueError(f"Unexpected AReaL microbatch field length: {name}")
            setattr(layout, name, [seq[i] for i in order])
    inverse = [0] * len(order)
    for i, original in enumerate(layout.forward_indices):
        inverse[original] = i
    layout.backward_indices = inverse
    return layout
