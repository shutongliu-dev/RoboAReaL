# How much can a previous LoRA revision delay the next one?

An episode can stay on revision N while another starts on N+1. The two agents can
ask for very different response lengths. A single allowed LoRA per decode batch can
leave the second agent waiting even when the KV cache has room.

## Controlled replay

We started a new Qwen3.5-9B vLLM 0.20.2 service on one shared H100 for each trial.
Each trial warmed both adapters, then alternated the revision assigned to the long
request six times. Each long request was followed after 200 ms by three requests
for 16 tokens on the *other* revision. All used the same three live ManiSkill
views, greedy decoding and a fixed length. The adapter hashes, image digests and
client timestamps are in the raw data. We excluded startup, warmup and idle time
between sets. The short-request median is pooled across the specified trials.

| Revisions | Long tokens | Slots | Short p50 / p95 (ms) | Short finished before long | Decode tokens/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 and 70 | 160 | 1 | 10,546 / 10,774 | 0/36 | 19.68 |
| 0 and 70 | 160 | 2 | 1,099 / 1,534 | 36/36 | 21.79 |
| 70 and 71 | 128 | 1 | 8,281 / 8,751 | 0/18 | 20.65 |
| 70 and 71 | 128 | 2 | 1,025 / 1,347 | 18/18 | 24.31 |

Order was 1,2,2,1 for [0 and 70](bench/version1/results.json), then 2,1 for
[70 and 71](bench/version2/results.json). The second pair tests adjacent policies
encountered during actual training. Much of the benefit was reducing queueing
for the short agent. These rates are not an estimate of overall training speed.

## Behavioral check

For each request the audit checks the admitted revision, model name, weight
fingerprint, prompt token IDs, image references and layout against the corresponding
single-slot call. It also checks the length and finiteness of the sampled log
probabilities. Of 72 paired two-slot outputs, 71 matched the single-slot token
sequence. One long answer on revision 70 diverged at token 135. On matching
prefixes the mean absolute difference in chosen-token log probability was
0.0050–0.0052 per two-slot trial, with maximum 0.107. No comparisons after
divergence contribute to these numbers. The repeated single-slot control on
0 and 70 had zero difference. See [audit 1](bench/version1/audit.json) and
[audit 2](bench/version2/audit.json).

Batch composition can change numerical results. This check cannot prove exact
equivalence of the full distributions or infer the impact on reward. Each
response keeps the probabilities measured during its own generation.

## Reproduction

Use a completed [external agent run](evidence/external-100.json) with committed
LoRA revisions. Start in the checkout with the training, inference and simulator
dependencies installed. Choose a free local port and an available GPU.

```bash
python -m recipes.rua.version_bench "$OUT" runs/versions-0-70 \
  --model "$MODEL" --python "$MANISKILL_PYTHON" --policy-gpu 0 --port 29878 \
  --aliases roboareal-v0 roboareal-v70 --order 1 2 2 1 --long 160
python -m recipes.rua.version_bench "$OUT" runs/versions-70-71 \
  --model "$MODEL" --python "$MANISKILL_PYTHON" --policy-gpu 0 --port 29878 \
  --aliases roboareal-v70 roboareal-v71 --order 2 1 --long 128
```

Set `options.max_loras_per_batch` to 2 to opt into this behavior in a vLLM
training run. The default remains 1 for vLLM. Raising it increases memory
requirements. This tuneable controls concurrent LoRA execution, independent of
the allowed policy lag. Full-parameter publication keeps its admission barrier.
