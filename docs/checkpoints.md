# Checkpoint storage and retention

A native update stores policy weights, rank-local optimizer and random states, the learning-rate scheduler, the publication binding and a record of the training group. Full model updates can require tens of GiB per revision. Keep enough space for the next staged publication and recovery before launching a long job.

## Review the plan

Stop the training controller and any readers outside RoboAReaL. Preview the exact files and logical bytes that would be reclaimed.

```bash
roboareal verify runs/train --all
roboareal prune runs/train --keep-last 3 --pin 12 24
```

Use absolute **revision** numbers from the registry for pins. Evaluation step zero can be an imported policy at a nonzero revision. The initial binding is never a deletion candidate. The active revision, the whole allowed staleness window and pinned versions remain available. A lag bound of two preserves at least three recent versions even with `--keep-last 1`. The number of retained versions can grow when pins fall outside that window.

## Apply a reviewed plan

```bash
roboareal prune runs/train --keep-last 3 --pin 12 24 --apply
roboareal verify runs/train --all
```

In Python, `job.prune(keep_last=3, pin=[12, 24])` returns the preview. Pass `apply=True` only to reclaim the payloads permanently. The command recalculates the selection under the controller lock. It requires exclusive archive access. A running trainer or an evaluator reading this archive prevents pruning. Other programs must coordinate their own access. This command uses Linux advisory locks and filesystem durability primitives.

Before removing the first file the tool verifies the committed chain, retained policies, optimizer shards, scheduler and rank RNG files. It selects only generated full-model or adapter tensors and optimizer shards, including generated LoRA serving copies. It rejects unexpected locations, links, replaced payloads and in-progress publication. No directory is recursively removed. Retired revisions keep their metadata, configuration, scheduler, RNG and trajectory records for analysis.

A durable `retired.json` marks a revision unavailable before the first payload is unlinked. A crash at that point leaves the version retired. Run the same maintenance command again to finish the pending files. The plan compares the remaining payloads' device, inode, timestamp and size against the record. Verification reports `verified` and `retired` separately. An evaluation targeting a retired version fails before launching the model. A retired version cannot be restored by adding a pin later.

## Measured full-parameter runs

Two temporary full-parameter validation runs used the preview and then the same plan with `--apply`. Both had `max_lag=1` and `keep_last=1`. The prior all-version verification and the follow-up verification have the same head digest. A second preview found zero eligible bytes.

| Training run | Retired revisions | Verified after | Payloads removed | Verification and apply |
| --- | --- | --- | ---: | ---: |
| [Single-rank 0.8B](evidence/2026-12-15/evidence/retention-ext-full.json) | 1 | 2, 3 | 7,333,232,128 bytes | 16.92 s |
| [Two-rank 4B](evidence/2026-12-15/evidence/retention-lib-full.json) | 1, 2 | 3, 4 | 75,175,720,928 bytes | 69.82 s |

These times include hashing the temporary memory-backed filesystem before deletion. They exclude the independent final verification. The combined 76.8 GiB are logical payload bytes on that filesystem. The operation took place after training. It does not reduce live training time or peak checkpoint space.
