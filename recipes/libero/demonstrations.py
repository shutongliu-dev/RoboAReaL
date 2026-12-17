"""Read public LIBERO demonstrations for paired physics and restore checks."""


def load_demo(root, task, index):
    import h5py

    with h5py.File(root / (task + "_demo.hdf5"), mode="r") as data:
        demo = data[f"data/demo_{index}"]
        return demo["states"][0].tolist(), demo["actions"][:].tolist()


def read_demo(root, task, index):
    initial, controls = load_demo(root, task, index)
    # Cut during the grasp, not at the final success label. The benchmark
    # checks *actual* finger contact in our simulator separately.
    closed = [i for i, control in enumerate(controls) if control[-1] > 0]
    if not closed:
        raise ValueError("No close-gripper control in this demonstration")
    cut = (closed[0] + closed[-1]) // 2
    if cut == 0:
        raise ValueError("Expected a nonempty prefix before the grasp comparison")
    return initial, controls[:cut], controls[cut:]
