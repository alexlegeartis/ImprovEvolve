"""Candidate programs that misbehave on purpose.

They live in their own module because the sandbox transports a candidate the way
GigaEvo does — the CLASS is pickled by value into a fresh interpreter — and a
class defined inside a test function cannot be pickled by reference at all. The
test module registers this module for by-value pickling, so the worker rebuilds
these classes without importing anything from the test tree.

Between them they sleep, fork, allocate, print, crash the interpreter, refuse to
be constructed, and return objects that cannot cross a process boundary. Each
must cost the run one proposal and nothing more.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import os
import signal
import sys
import threading
import time

CONFIG = {"points": [1, 2, 3]}


class Wellbehaved:
    def propose(self):
        return CONFIG


class Sleeper:
    def propose(self):
        time.sleep(30)


class SleepsWhenAsked:
    """One hostile proposal followed by a well-behaved one, so a test can show the
    killed worker was replaced rather than the candidate being written off."""

    def propose(self, intensity):
        if intensity > 0:
            time.sleep(30)
        return CONFIG


class ForksAWorker:
    def __init__(self, beacon):
        self.beacon = beacon

    def propose(self):
        if os.fork() == 0:
            try:
                while True:
                    with open(self.beacon, "a", encoding="utf-8", newline="") as handle:
                        handle.write("x")
                    time.sleep(0.01)
            finally:
                os._exit(0)
        time.sleep(30)


class ForksAndReportsCores:
    def __init__(self, report):
        self.report = report

    def propose(self):
        if os.fork() == 0:
            try:
                with open(self.report, "w", encoding="utf-8", newline="") as handle:
                    handle.write(str(len(os.sched_getaffinity(0))))
            finally:
                os._exit(0)
        os.wait()
        return CONFIG


class ReportsItsCage:
    def propose(self):
        return {
            "cores": len(os.sched_getaffinity(0)),
            "omp_threads": os.environ.get("OMP_NUM_THREADS"),
            "cuda_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        }


class ReportsItsProcess:
    def __init__(self):
        self.built_in = os.getpid()

    def propose(self):
        return {"built_in": self.built_in, "ran_in": os.getpid()}


class MemoryHog:
    def propose(self):
        blocks = []
        while True:
            blocks.append(bytearray(32 * 1024**2))  # zeroed, so it is resident


class ModestAllocator:
    def propose(self):
        return {"size": len(bytearray(64 * 1024**2))}


class Raiser:
    def propose(self):
        raise ValueError("candidate exploded")


class Unbuildable:
    def __init__(self):
        raise RuntimeError("this candidate cannot be constructed")

    def propose(self):
        return CONFIG


class ReturnsNone:
    def propose(self):
        return None


class ReturnsUnserializable:
    def propose(self):
        return threading.Lock()


class ReturnsNaN:
    def propose(self):
        return {"points": [float("nan")]}


class Vandal:
    def propose(self, config):
        config["points"].append(666)
        return {"points": [9]}


class HardExit:
    def propose(self):
        os._exit(3)


class SelfKiller:
    def propose(self):
        os.kill(os.getpid(), signal.SIGKILL)


class Chatty:
    def propose(self):
        print("hello stdout")
        print("hello stderr", file=sys.stderr)
        return CONFIG


class Flooder:
    def propose(self):
        print("A" * 100_000)
        print("TAIL")
        return CONFIG


class Counter:
    def __init__(self):
        self.calls = 0

    def propose(self):
        self.calls += 1
        return {"calls": self.calls}


class Threaded:
    """A candidate with a multithreaded runtime — the shape that breaks a forking
    sandbox. JAX starts ~440 threads on import; this starts four, which is enough
    to deadlock a fork and takes milliseconds instead of seconds."""

    def __init__(self):
        self.pool = ThreadPoolExecutor(max_workers=4)
        list(self.pool.map(lambda index: index, range(4)))

    def propose(self):
        return {"points": list(self.pool.map(lambda index: index * 2, range(4)))}
