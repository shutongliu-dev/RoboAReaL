"""Start independent local model services concurrently with a readiness barrier."""

from concurrent.futures import Future, ThreadPoolExecutor, wait, FIRST_EXCEPTION
from contextlib import contextmanager
from threading import Event


@contextmanager
def start_together(contexts):
    if not contexts:
        raise ValueError("Empty service set")
    release = Event()

    def own(context, ready):
        # Linux parent-death signals follow the creating thread. Keep it alive
        # until shutdown and exit each context in the same thread that entered it.
        try:
            with context:
                ready.set_result(None)
                release.wait()
        except BaseException as exc:
            if not ready.done():
                ready.set_exception(exc)
            raise

    ready = [Future() for _ in contexts]
    with ThreadPoolExecutor(max_workers=len(contexts), thread_name_prefix="policy-owner") as threads:
        jobs = []
        try:
            for ctx, barrier in zip(contexts, ready, strict=True):
                jobs.append(threads.submit(own, ctx, barrier))
            done, _ = wait(ready, return_when=FIRST_EXCEPTION)
            for f in done:
                f.result()
            yield
        finally:
            release.set()
            for job in jobs:
                job.result()
