"""Split a fully weighted RUA group into lockstep data-parallel microbatches."""


def partition(batches, world):
    if world < 1 or not batches:
        raise ValueError("Missing data or invalid world size")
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
    if world == 1:
        return [parts]
    ordered = sorted(parts, key=lambda row: row["input_ids"].numel(), reverse=True)
    shards = [[] for _ in range(world)]
    for i in range(0, len(ordered), world):
        for lane, row in enumerate(ordered[i : i + world]):
            rank = lane if i // world % 2 == 0 else world - lane - 1
            shards[rank].append(row)
    return shards
