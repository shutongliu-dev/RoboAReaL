# Paired external agent evaluation

A scene seed chooses the physical case. A sampling seed controls model draws. Fix both when comparing checkpoints and repeat the panel at least once before attributing small changes to learning.

```bash
roboareal evaluate runs/policy --output runs/first --steps 0 24 \
  --policy-gpu 0 --render-gpus 0 --sampling-seed 731 --seeds 16 17 18 19
roboareal evaluate runs/policy --output runs/reversed --steps 0 24 \
  --policy-gpu 1 --render-gpus 1 --sampling-seed 731 --seeds 19 18 17 16
roboareal compare runs/reversed --against runs/first
```

These commands assume a LIBERO run with 24 or more committed updates. Supply the external agent and simulator dependencies from the [training setup](quickstart.md). For separate runs, including separate training seeds, pass one complete panel on each side. Each side may contain disjoint shards from one source. Use `--baseline` to select the reference checkpoint within the first panel. The default is step zero.

## What is paired

- With `--sampling-seed`, the vLLM recorder assigns each request a nonnegative 63-bit seed. Its inputs are a versioned scheme, the evaluation seed, the complete canonical task including the agent, and the request's zero-based admission ordinal inside that session. Model revisions and scheduling order across sessions do not enter the key.
- Requests admitted in parallel within a session receive distinct draws. Admission order among parallel calls may vary. Retries consume new draws. An explicit seed provided by the agent is never silently overwritten. Missing, duplicated and conflicting receipts fail evaluation. This mode currently supports the scoped vLLM endpoint only.
- Training and ordinary evaluation leave sampling parameters unchanged. A plan records the optional schedule. Resume requires the exact original panel and schedule. A fresh panel can change order or placement.
- Identical seeds do not enforce identical GPU reductions, tool outputs, prompt metadata, agent behavior or physical trajectories. One different reply can change every subsequent input.

## What the report measures

The main table pairs each step with the selected baseline by complete task. Each `against` block compares the same step across runs. Positive differences favor the first argument. The bootstrap resamples scene seeds and keeps the agents for each scene together. Intervals describe the observed panel, not variation across training runs.

`same_policy` checks the recorded weight digest. `equal_success` counts equal simulator outcomes, including failures. `first_difference` classifies each pair at the first differing rendered input, generated reply, request count or unverified visual input. An identical call sequence requires exact token and referenced-image agreement. `identical_prefix_calls` counts all matching calls up to that point. `shared_draws` sums the shorter call count of each pair. Counts include recorded post-terminal summaries, which are excluded from the training loss.

The audit hashes token IDs, ordered image references and image layout. It never equates inline images solely by placeholder IDs. Hashes indicate equality, so keep the per-case files private. The aggregate report omits raw prompts, responses, images, tool arguments and session identifiers.
