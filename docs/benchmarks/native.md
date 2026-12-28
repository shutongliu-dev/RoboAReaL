# Native training on one H100

These measurements cover Qwen3.5-4B LoRA, FSDP and SGLang on LIBERO. Training and inference shared one H100 80 GB. See the [deployment guide](../training/native-areal-cluster.md) for GPU placement and the [offline checks](../README.md#benchmarks) to verify the counts.

## Sampling

The [two-group smoke test](../evidence/native/native-smoke.json) retained 18 of 30 episodes across three updates. The [eight-case diagnostic](../evidence/native/held-out-smoke.json) went from 5 to 7 successes. That subset checks evaluation wiring. Use the full held-out panel to assess learning.

### Eight groups per update

With the Integrated simulator, [49 groups of three episodes](../evidence/native/native-eight-groups.json) yielded 24 groups with varied rewards. The learner used all **72 episodes** in those groups across three updates, with zero policy lag. Qwen Code contributed 33 episodes and Uni-Robot-Agent contributed 39. The simulator reused 6,382 of 9,784 control steps. Throughput calculations should distinguish the 147 sampled episodes from the 72 used for training.

## Checkpoints

Two [restart tests](../evidence/native/native-recovery.json) interrupted sampling, restored the first published update and completed three updates. Compact distributed checkpoints (DCP) omit frozen parameters. Keep the original base model available for recovery.

| Metric | Full DCP | Compact DCP |
| --- | ---: | ---: |
| Final DCP payload, bytes | 10,356,702,510 | 5,631,290 |
| Save times, seconds | 28.05, 30.27, 22.35 | 7.27, 7.68, 7.90 |
| Median, seconds | 28.05 | 7.68 |
| Trained response tokens | 3,838 | 5,946 |

The file sizes exclude the installed model, manifests, adapter archives and logs. The 72.6% reduction applies to median checkpoint time. The runs sampled different trajectories.

## Recovering a timed-out publication

In a longer [Reference run](../evidence/native/native-publication.json), revision 17 timed out during publication. The controller restored revision 16 and trained a replacement. Two adapters shared the same revision number. Match their weight digests against the publication log before counting updates. Including failed work, 17 publications took 3.57 controller hours. Only the 408 episodes behind published updates counted as trained.

## Restart accounting

The [restart measurements](../evidence/native/native-restart.json) put the twentieth publication at 6.61 controller hours. The two launches consumed **18.69 hours** including a prolonged wait for another usable group and shutdown. Revision 20 was restored on the next launch. The retained work totaled 480 episodes and 158,861 response tokens. Pending groups contributed no training tokens.

These are partial Reference measurements. Service interruptions and the separate Integrated smoke test do not establish a paired training speedup.
