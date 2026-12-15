# Recovering a lost simulator reply

An agent is still running and its tool has issued a motion. The simulator can fail after applying the motion but before its response arrives. Sending it again to the same environment risks executing the motion twice.

In an external training recipe, opt into recovery with the following entry under `options`.

```json
{
  "simulator_recovery": {"interval": 3, "max_restarts": 1}
}
```

A managed environment must declare level 2, the `snapshot`, `restore`, `migrate`, `controller_state`, `rng` and `pending_ops` features and `metadata.isolated_replay=true`. Only use this flag for a disposable simulator whose state and observations can be reproduced exactly, with no effects outside its process. The LIBERO adapter implements this contract. Never set this flag on hardware or on a service that can move hardware.

## Execution contract

1. At the first call and then every `interval` calls, save a quiescent snapshot. Keep the accepted action chunks since the snapshot and a digest of each reply. A chunk is one adapter `step`, which can contain multiple physics controls.
2. On an EOF, connection error or transport timeout, retire the old worker. Create a fresh environment through the same factory. A project can provide `replacement_environment(slot, gpu, generation)` for an alternate placement.
3. Verify the restore receipt and snapshot digest. Re-execute only accepted chunks and verify their replies and final observation before issuing the uncertain call in this new world.
4. Return one result to the existing tool. The agent, tool code, model version and reward stream stay in the original session. No language generation or tool side effect is repeated.

A changed observation, a refused restore, a terminal scene or an exhausted retry budget invalidates the attempt. Semantic errors from an adapter are not transport errors. A failure before the first confirmed snapshot propagates to the normal group failure handler. A dead agent still needs an independent retry or an agent-level checkpoint. The simulator alone cannot reconstruct hidden context.

Use `roboareal status RUN --summary` to inspect `simulator_continuations` on completed groups. Replacement time includes shutdown, startup, verification and confirmed action replay. It excludes the final step that produces the reply. Replayed chunks do not count as new policy actions. See `resource-profile.json` for the per-process scene pool totals, including queue and preparation time.

## Reproduce the fault in LIBERO

```bash
"$LIBERO_PYTHON" -m recipes.libero.fault_bench "$LIBERO_DATA" runs/fault-check \
    --gpus 0 1 --demos 0 1 2 3 4 5 6 7
```

This test uses a recorded suffix strictly for the replay comparison. It runs a control and drops the first post-contact response in each of two recovery variants. The test closes the worker only after it computes the actual motion. It compares every returned observation and the final simulator state with the control.

LIBERO checkpoint codec 3 stores the controller update flag, cached Jacobians and mass matrix when needed, including their in-memory order. Rebuilding an initial OSC state from joint positions alone changed the first control. Encoding every matrix in row-major order produced small numerical drift even with identical camera pixels. Use a new reset namespace when changing the codec. Codec 2 snapshots are incompatible with this contract.
