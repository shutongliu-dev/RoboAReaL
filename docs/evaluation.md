# Paired external agent evaluation

A scene seed chooses the physical case. A sampling seed controls model draws. Fix both when comparing checkpoints and repeat the panel at least once before attributing small changes to learning.

## Recover an interrupted panel

```bash
roboareal panel-status runs/first
roboareal panel-status runs/first --finalize
```

The first command reads the plan, cases and checkpoint summaries without starting a model. It reports missing and invalid indices separately, the slowest case, sampling counts and prior failures. A complete panel has one valid result per case and matching summaries. The scan is a snapshot and can change while workers are active.

If an evaluator exited after a worker saved `episode.json` but before the corresponding case was written, look for `recoverable_cases`. Recovery requires a unique task match, an exact policy digest in the closed gateway session, a matching finalized reward and valid sampling receipts. Two competing scores, an unverified outcome or a conflicting summary block recovery. No outcomes are selected by reward.

When `can_finalize` is true, `--finalize` acquires the evaluator lock and rescans before creating missing case records and extending the summary. Existing cases are immutable. The command is idempotent. It cannot infer a score from an unfinished agent or from server logs alone. Only use it on a trusted panel with its original plan.

If cases still need sampling, repeat the original evaluation command with `--resume`. It checks the saved plan and weights, reuses verified results and starts serving at the first incomplete checkpoint. A complete panel needs no policy service. A missing case with no durable episode may require a new attempt. Check the stable agent workspace before resuming.

## Run paired evaluations

```bash
roboareal evaluate runs/policy --output runs/first --steps 0 24 \
  --policy-gpu 0 --render-gpus 0 --sampling-seed 731 --agent-workspace runs/cases --seeds 16 17 18 19
roboareal evaluate runs/policy --output runs/reversed --steps 0 24 \
  --policy-gpu 1 --render-gpus 1 --sampling-seed 731 --agent-workspace runs/cases --seeds 19 18 17 16
roboareal compare runs/reversed --against runs/first
```

These commands assume a LIBERO run with 24 or more committed updates. Supply the external agent and simulator dependencies from the [training setup](quickstart.md). For separate runs, including separate training seeds, pass one complete panel on each side. Each side may contain disjoint shards from one source. Use `--baseline` to select the reference checkpoint within the first panel. The default is step zero.

`roboareal evaluate` also accepts the robot trial directory of a native `cluster` run with a LIBERO arm. It serves the archived adapter of each published update and needs the same `MODEL`, `LIBERO_DATA` and `LIBERO_PYTHON` variables. `roboareal cluster-compare` joins two such panels with training time and GPU cost. See the [paired native study](native-areal-cluster.md#单机配对实验).

## What is paired

- With `--sampling-seed`, the vLLM recorder assigns each request a nonnegative 63-bit seed. Its inputs are a versioned scheme, the evaluation seed, the complete canonical task including the agent, and the request's zero-based admission ordinal inside that session. Model revisions and scheduling order across sessions do not enter the key.
- Requests admitted in parallel within a session receive distinct draws. Admission order among parallel calls may vary. Retries consume new draws. An explicit seed provided by the agent is never silently overwritten. Missing, duplicated and conflicting receipts fail evaluation. This mode currently supports the scoped vLLM endpoint only.
- A request can exceed the context window after the simulator has already terminated. The recorder saves vLLM input-token validation errors during rendering separately. Only a contiguous suffix of these rejections captured at or after the terminal timestamp can close the panel. Each reserved ordinal and seed is checked. The case receipt lists them under `sampling.rejected_after_terminal`. They have no generated tokens and do not enter reply comparisons. Earlier errors, gaps, generation failures and missing traces still fail the audit.
- Training and ordinary evaluation leave sampling parameters unchanged. A plan records the optional schedule. Resume requires the exact original panel and schedule. A fresh panel can change order or placement.
- Identical seeds do not enforce identical GPU reductions, tool outputs, prompt metadata, agent behavior or physical trajectories. One different reply can change every subsequent input.

## Keep incidental path text fixed

Some coding agents insert their absolute working directory and memory locations into the system prompt. With a random session folder, a fixed task and random seed still give the model different input tokens. Use `--agent-workspace runs/cases` for both runs on the same host. Run the panels sequentially. The option is independent of model sampling.

RoboAReaL creates a fresh, private directory identified by the canonical task under this root. Each agent can use `episode.workspace` for cwd, configuration, scratch space and memory files. Configuration for URA and Qwen Code uses it, as does the default cwd for a command adapter. Store durable evidence in `episode.directory`. A project with an explicit cwd retains that setting. The runtime never rewrites the agent's prompt or its sampled token stream.

On normal completion or a handled exception, files move to the episode's `workspace` archive. Use a directory on the output filesystem. Concurrent attempts of the same task cannot share a workspace. If a crash leaves a directory behind, check the previous process and preserve the directory separately before retrying. A new session will never silently consume it. Custom adapters must also keep any external state, caches and memory isolated.

## What the report measures

The main table pairs each step with the selected baseline by complete task. Each `against` block compares the same step across runs. Positive differences favor the first argument. The bootstrap resamples scene seeds and keeps the agents for each scene together. Intervals describe the observed panel, not variation across training runs.

`same_policy` checks the recorded weight digest. `equal_success` counts equal simulator outcomes, including failures. `first_difference` classifies each pair at the first differing rendered input, generated reply, request count or unverified visual input. An identical call sequence requires exact token and referenced-image agreement. `identical_prefix_calls` counts all matching calls up to that point. `shared_draws` sums the shorter call count of each pair. Counts include recorded post-terminal summaries, which are excluded from the training loss.

`paired_inputs` compares model calls against the selected baseline in the same run. `equal_initial_inputs` is the count of identical first prompts with known visual inputs. `equal_initial_pairs` additionally requires matching first replies. `unknown_initial_inputs` reports missing visual identifiers. The `against` block also breaks down call agreement by agent.

The audit hashes token IDs, ordered image references and image layout. It never equates inline images solely by placeholder IDs. Hashes indicate equality, so keep the per-case files private. The aggregate report omits raw prompts, responses, images, tool arguments and session identifiers.

## Reversed-order LIBERO test

We replayed LIBERO demonstration IDs 16 through 19 on two external agents, before training and at update 24. For each condition, the second evaluation used the same policies, seed 731, reversed demo order and another serving GPU on the same host. Each row pools eight cases at two checkpoints.

| Working directory | Matching first prompts | Matching first prompt and reply | Identical full call sequences | Equal simulator success |
| --- | ---: | ---: | ---: | ---: |
| [Session-specific](evidence/2026-12-15/evidence/draws-random-path.json) | 0/16 | 0/16 | 0/16 | 13/16 |
| [Stable, freshly created](evidence/2026-12-15/evidence/draws-stable-path.json) | 16/16 | 16/16 | 4/16 | 10/16 |

The first comparison exposed run directories and random session IDs in both agents' text. Stable directories eliminated first-request differences. In all eight URA runs the first tool response still contained different elapsed times. The image references agreed at this point. Qwen Code matched all recorded calls for the four initial-policy pairs. The four v24 pairs first differed in generated tokens despite matching rendered inputs and draw seeds. Equal initial inputs help diagnose subsequent divergence. They did not improve outcome agreement in this small test.

A [second training seed](evidence/2026-12-15/evidence/draws-two-training-seeds.json) used the original, session-specific directory layout. This is a cross-policy comparison. The first prompts differed, so we cannot attribute changed outcomes to model weights alone.
