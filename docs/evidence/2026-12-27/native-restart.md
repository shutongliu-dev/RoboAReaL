# What stalled the single-H100 Reference run?

**The first 20 publications took 6.61 controller hours. By the end of the second launch the same 20 updates had cost 18.69 controller hours.** The trial was waiting for the eighth usable group of its next batch. No further optimizer step ran in that launch.

This is an incident report from a 32-update study. [Measurements](native-restart.json) cover the [same Reference trial](../2026-12-26/native-recovery.md#recovering-a-timed-out-publication) through the third launch's recovery record. A separate hardware test covers SGLang's LoRA handling. Neither result measures the speedup of Integrated training.

## Where progress stopped

| Second launch | Sampling wait (s) | Longest interval without a recorded agent process during that wait (s) | Learning (s) | Publication (s) |
| --- | ---: | ---: | ---: | ---: |
| Update 17 | 908.91 | 23.80 | 433.77 | 3.17 |
| Update 18 | 608.52 | 15.15 | 520.19 | 1.17 |
| Update 19 | 4,998.34 | 2,188.35 | 396.82 | 1.16 |
| Update 20 | 4,042.96 | 2,633.01 | 308.33 | 1.09 |

For each published update we merged overlapping intervals from the local agent launcher's process records, clipped them to the controller's batch wait and measured the longest gap. The controller and launchers shared a host clock. A gap can include setup, service work or missing records. It does not establish GPU utilization or simulator latency.

After publication 20, **218 groups finished**. Rewards were identical in 210 groups, one group failed and seven had varying rewards. Training requires eight groups with varying rewards. Two additional groups were still unresolved at shutdown.

- A group dispatched under revision 19 had one agent start 7,303.80 seconds after dispatch. Its result arrived under revision 20. The worker marked it stale.
- A revision 20 group started two agents within 60 ms of dispatch. Both returned scores. No third start was recorded for the group.
- Across this interval, 657 agent processes recorded exit times. None reported an agent timeout. The last agent exited 3,331.91 seconds after publication 20. The controller reported **11 one-hour rollout timeouts** and finished 40,180.11 seconds after the last recorded agent exit.

The timeouts measure how long the controller waited. An agent timeout requires a separate launcher record. The missing starts are consistent with a session setup problem. The records cannot establish which HTTP responses were lost. A [separate reproduction](../../../tests/test_areal_proxy.py) exercises three simultaneous lost start replies. The [new proxy code](https://github.com/shutongliu-dev/RoboAReaL/commit/988f9978cd4e9f355ca329abedb3be0c74ec71b8) returns the original authenticated reply on a matching retry and limits startup time. That change was outside this trial's pinned training checkout.

## Recovery and accounting

The two launches lasted 11,400.25 and 55,891.57 seconds. Both count in full, including the earlier failed publication, the late wait and shutdown. Time between launches and the separate hardware test are excluded. The timed-out controller was interrupted gracefully. AReaL recorded recovery of revision 20 after 90.77 seconds on the third launch.

The 21 retained adapters, including initialization, passed their digest checks. We matched all 160 trained groups to scored episode receipts and the learner's published steps. They accounted for **480 episodes and 158,861 response tokens**, all at policy lag zero. None of the seven pending groups entered those totals.

All three launches used [the same training checkout](https://github.com/shutongliu-dev/RoboAReaL/commit/f975264f73a832f670c2cb5e043abe926a69337f), H100, model and configuration. The third launch loaded the [SGLang cleanup hook](../../../roboareal/inference/sglang_processors/__init__.py) separately via `SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE`. Its SHA-256 is recorded alongside the test. The historical training receipt has no field for this external hook. The original token limits and proxy implementation stayed in place. These launch differences and service interruptions prevent attributing differences in total training time solely to simulation.

## Can SGLang still unload an adapter after rejecting a request?

**Yes, in the separate H100 regression.** The [test at 988f997](https://github.com/shutongliu-dev/RoboAReaL/blob/988f9978cd4e9f355ca329abedb3be0c74ec71b8/tests/test_native_sglang_gpu.py) used the initial and first updated adapters from the [Integrated preflight](../2026-12-26/native-smoke.md#eight-groups-per-update). The SGLang 0.5.10.post1 server had a 24,704-token window. The training client retained a 24,576-token limit. The test sent requests directly to the server.

| Input | Prompt tokens | Requested new tokens | Result |
| --- | ---: | ---: | --- |
| Synthetic tokens matching an earlier rejection | 23,617 | 959 | All 959 tokens generated |
| Text at the serving boundary | 23,680 | 1,024 | HTTP 400 |
| Image and text above the boundary | 89 | 24,704 | HTTP 400 |

After both rejections, the initial adapter unloaded within the 15-second request deadline and disappeared from the model listing. The updated adapter still gave exactly the same answer and top 12 first-token log probabilities on the test image. The 97.047 seconds cover the entire test, including startup, generation and teardown.

## Verify the measurements

Run this from the repository root with standard-library Python.

```bash
python -IS docs/evidence/2026-12-27/verify.py
```

The script checks the archived arithmetic, adapter identities, retained tokens, process counts and timeout sequence against the [earlier publication record](../2026-12-26/native-publication.json) and [preflight weights](../2026-12-26/native-eight-groups.json). It does not reload model files. To repeat the serving test, use a free assigned GPU, a configured native environment and a trial with two archived adapters.

```bash
export ROBOAREAL_TEST_SGLANG_TRIAL="$AREAL_ROOT/robot/robo_libero/smoke-1"
python -m unittest discover -s tests -p test_native_sglang_gpu.py -v
```
