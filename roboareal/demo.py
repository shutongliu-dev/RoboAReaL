"""Small deterministic tabletop task for exercising the installed CPU client."""

from tempfile import TemporaryDirectory

from .states import StateStore
from .trajectory import group_advantages

PREFIX = ("approach", "grasp")
BRANCHES = (("lift", "move", "release"), ("release",), ("lift", "release"))
TARGET = 1


def _start():
    return dict(hand=-1, block=0, held=False, lifted=False)


def _execute(scene, commands):
    """A block follows the gripper only when grasped and lifted."""
    for command in commands:
        if command == "approach":
            scene["hand"] = scene["block"]
        elif command == "grasp":
            scene["held"] = scene["hand"] == scene["block"]
        elif command == "lift":
            scene["lifted"] = scene["held"]
        elif command == "move":
            scene["hand"] = TARGET
            if scene["held"] and scene["lifted"]:
                scene["block"] = scene["hand"]
        elif command == "release":
            scene.update(held=False, lifted=False)
        else:
            raise ValueError(f"Unknown command {command}")
    return scene


def run():
    """Run three branches, then independently check each against a fresh replay."""
    with TemporaryDirectory() as directory:
        store = StateStore(directory)
        grasp = _execute(_start(), PREFIX)
        key = store.save(
            contract="tabletop-v1", node="grasp", physical=grasp, context=list(PREFIX), tools={}, rng={}
        )
        # Use an independent reader to exercise on-disk restoration.
        reader = StateStore(directory)
        rows = []
        for actions in BRANCHES:
            state = reader.load(key)
            if state["physical"] != grasp or state["context"] != list(PREFIX):
                raise RuntimeError("A branch changed the saved decision")
            result = _execute(state["physical"], actions)
            if result != _execute(_start(), PREFIX + actions):
                raise RuntimeError("Restored state differs from fresh replay")
            reward = int(result["block"] == TARGET and not result["held"])
            rows.append(dict(actions=list(actions), reward=reward))
    advantages = group_advantages([r["reward"] for r in rows])
    for row, advantage in zip(rows, advantages, strict=True):
        row["advantage"] = round(advantage, 6)
    suffix = sum(map(len, BRANCHES))
    return dict(
        task="scripted pick and place",
        shared_prefix=list(PREFIX),
        branches=rows,
        fresh_actions=len(PREFIX) * len(rows) + suffix,
        branched_actions=len(PREFIX) + suffix,
        replay_matches=len(rows),
    )
