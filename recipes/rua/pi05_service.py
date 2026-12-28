"""One or more resident OpenPI replicas behind the batched resource gateway."""

from pathlib import Path
from tempfile import TemporaryDirectory

from roboareal.backends.worker import WorkerClient, worker_command


def connect(python, gpu, source, checkpoint, rgb_dir, log):
    cmd = worker_command(
        python,
        Path(__file__).resolve().parents[2],
        "recipes.rua.pi05",
        gpu=gpu,
        arguments=["--source", source, "--checkpoint", checkpoint, "--rgb-dir", rgb_dir],
    )
    return WorkerClient(cmd, log, 480)


def replicas(owner, output, options):
    """Start and own a fixed set of policy replicas, one per provisioned slot."""
    gpus = [int(x) for x in options["gpus"]]
    size = options.get("max_batch", 1)
    padded = options.get("fixed_shape", False)
    if not gpus or len(set(gpus)) != len(gpus) or len(gpus) != owner.scheduler.capacity.get("vla"):
        raise ValueError("Provide one distinct device per vla resource slot")
    if type(size) is not int or not 1 <= size <= 32 or type(padded) is not bool:
        raise ValueError("OpenPI accepts 1..32 samples")
    space = TemporaryDirectory(dir=options.get("scratch"), prefix="camera-")
    owner.on_close(space.cleanup)
    directory = Path(space.name)
    clients = []
    for i, gpu in enumerate(gpus):
        client = connect(
            options["python"],
            int(gpu),
            options["source"],
            options["checkpoint"],
            directory,
            output / f"pi05-{i}.log",
        )
        owner.on_close(client.close)
        if client.exchange(dict(op="ping")).get("backend") != "gpu":
            raise RuntimeError("The native OpenPI replica did not initialize a GPU")
        clients.append(client)

    def run(replica, items):
        client = clients[replica]
        if not 1 <= len(items) <= size:
            raise ValueError("Request exceeds the configured batch capacity")
        count = len(items)
        # Use the same compiled shape regardless of concurrent arrivals.
        # Duplicate rows have no simulator side effects or additional RNG draws.
        if padded:
            items = [*items, *([items[-1]] * (size - count))]
        if len(items) == 1:
            return [client.exchange(dict(op="infer", **items[0]))]
        return client.exchange(dict(op="batch", items=items))["chunks"][:count]

    return directory, run


def provision(owner, output, options):
    """Return the shared frame directory and a synchronous, scheduled VLA call."""
    directory, run = replicas(owner, output, options)
    handle = owner.batch_service(
        "openpi",
        "vla",
        run,
        max_batch=options.get("max_batch", 1),
        window_s=options.get("window_ms", 4) / 1000,
    )
    return directory, handle
