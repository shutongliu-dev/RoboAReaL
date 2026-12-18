"""Isolate a Panda contact difference in a disposable 1.4.1 reference worker."""

import argparse
import json
import sys
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parents[2]))

from recipes.libero.dynamics_bench import GOAL, probe_data, run_case
from recipes.libero.execution import Execution
from recipes.libero.torque_audit import SAMPLE_BYTES, TorqueAudit, compare_torques

LINK = "robot0_link7_collision"
TASK = GOAL[2]
DEMOS = (0, 6, 16, 17, 22, 28, 42, 43)


class Drawer(TorqueAudit):
    """Observe native contacts before integration. No extra forward calls."""

    def __init__(self):
        super().__init__(0, 0, role="physics", task=TASK, size=160, execution=Execution())
        self.model = self.world.sim.model._model
        self.index = self.model.geom(LINK).id
        self.data = self.world.sim.data._data
        self.contact = None

    def _record(self, *args, **kwargs):
        result = super()._record(*args, **kwargs)
        if self.contact is None:
            ids = self.data.contact.geom
            pairs = ids[(ids == self.index).any(axis=1)]
            if len(pairs):
                others = {self.model.geom(i).name for pair in pairs for i in pair if i != self.index}
                self.contact = dict(tick=len(self.samples) // SAMPLE_BYTES - 1, others=sorted(others))
        return result

    def replay(self, source, demo):
        self.contact = None
        result = run_case(self, demo, probe_data(source, TASK, demo), 10, grasp=False)
        del result["seconds"]
        return result


def probe(source, *, mask):
    result = {}
    with closing(Drawer()) as worker:
        if worker.contract["robosuite"] != "1.4.1":
            raise ValueError("This diagnostic requires robosuite 1.4.1")
        if mask:
            # Counterfactual only. The model belongs to this short-lived CPU
            # worker. No XML, production settings, or on-disk assets change.
            worker.model.geom_contype[worker.index] = 0
            worker.model.geom_conaffinity[worker.index] = 0
        for demo in DEMOS:
            result[demo] = worker.replay(source, demo), worker.contact
    return result


def main(source):
    standard = probe(source, mask=False)
    masked = probe(source, mask=True)
    rows = []
    for demo in DEMOS:
        before, contact = standard[demo]
        after, masked_contact = masked[demo]
        if masked_contact:
            raise ValueError("The diagnostic mask did not exclude the link")
        difference = compare_torques(before, after)
        rows.append(
            dict(demo=demo, first_contact=contact, first_difference=difference, standard=before, masked=after)
        )
    return dict(task=TASK, geometry=LINK, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Directory containing libero_goal")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = main(args.source)
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(report, out, indent=2)
        out.write("\n")
