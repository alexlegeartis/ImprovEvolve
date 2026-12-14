"""Task 03 acceptance: the sandbox survives everything a candidate can do to it.

The candidates are the hostile classes in hostile_programs.py, transported into
the worker by value exactly as GigaEvo transports an evolved program. Each of
their crimes must cost the run one proposal and nothing more.

Two of these tests are about the cage itself rather than about hostility, and are
the reason the cage is spawn-based: a candidate must be BUILT in the worker (or a
JAX candidate's ~440 threads land in the grading process and deadlock its next
fork), and the worker must STAY WARM between proposals (or a JIT-compiling
candidate pays its compilation on all ~175 calls and the numpy arms win on
harness rather than on method).
"""

from __future__ import annotations

import math
import os
import signal
import time

import cloudpickle
import pytest

from study.common.budget import WallClockBudget
from study.common.contracts import ProposalStatus
from study.common.errors import ProtocolError
from study.common.events import EventLogger, Provenance, read_events
from study.common.sandbox import (
    CandidateWorker,
    RemoteProgram,
    SandboxLimits,
    SandboxSupervisor,
    require_cpu_only_grading_process,
)
from tests.study import hostile_programs
from tests.study.hostile_programs import (
    Chatty,
    Counter,
    Flooder,
    ForksAndReportsCores,
    ForksAWorker,
    HardExit,
    MemoryHog,
    ModestAllocator,
    Raiser,
    ReportsItsCage,
    ReportsItsProcess,
    ReturnsNaN,
    ReturnsNone,
    ReturnsUnserializable,
    SelfKiller,
    Sleeper,
    SleepsWhenAsked,
    Threaded,
    Unbuildable,
    Vandal,
    Wellbehaved,
)

# The worker must rebuild these classes without importing the test tree, which is
# how a program evolved by GigaEvo reaches it too.
cloudpickle.register_pickle_by_value(hostile_programs)

PROVENANCE = Provenance(
    git_commit="86d9390c", protocol_lock_sha256="a" * 64, code_sha256="b" * 64
)


def limits(**overrides) -> SandboxLimits:
    return SandboxLimits(**{"wall_timeout_s": 10.0, "cpu_cores": 1, **overrides})


def caged(program_class, kwargs=None, budget=None, logger=None, **limit_overrides):
    worker = CandidateWorker(program_class, kwargs or {}, limits(**limit_overrides))
    return worker, SandboxSupervisor(worker, budget=budget, logger=logger)


def run(program_class, *args, kwargs=None, **limit_overrides):
    """One supervised proposal against a fresh candidate."""
    worker, supervise = caged(program_class, kwargs, **limit_overrides)
    program = RemoteProgram(worker)
    try:
        return supervise(lambda: program.propose(*args), "transition")
    finally:
        worker.close()


def test_successful_candidate_returns_its_config():
    result = run(Wellbehaved)

    assert result.status is ProposalStatus.SUCCESS
    assert result.config == {"points": [1, 2, 3]}
    assert result.elapsed_s > 0


def test_the_candidate_is_built_in_the_worker_not_in_the_grading_process():
    """The whole point of spawning. If the program were constructed here, a JAX
    candidate would import JAX into the grading process — where the next fork
    deadlocks — and no amount of downstream isolation would undo it."""
    result = run(ReportsItsProcess)

    assert result.ok
    assert result.config["built_in"] == result.config["ran_in"] != os.getpid()


def test_the_worker_stays_warm_across_proposals():
    """A candidate that compiles on its first call must not be charged for the
    compilation on every call: that is how it ran when its published numbers were
    produced, and re-spawning per proposal would hand a systematic advantage to
    the arms whose programs do not compile."""
    worker, supervise = caged(Counter)
    program = RemoteProgram(worker)
    try:
        calls = [
            supervise(program.propose, "transition").config["calls"] for _ in range(3)
        ]
    finally:
        worker.close()

    assert calls == [1, 2, 3]


def test_a_candidate_with_a_multithreaded_runtime_keeps_answering():
    """The regression: a program holding a thread pool — JAX's shape, in
    miniature — answered once and then hung forever under a forking sandbox."""
    worker, supervise = caged(Threaded)
    program = RemoteProgram(worker)
    try:
        results = [supervise(program.propose, "transition") for _ in range(3)]
    finally:
        worker.close()

    assert all(result.config == {"points": [0, 2, 4, 6]} for result in results)


def test_sleeping_candidate_times_out():
    result = run(Sleeper, wall_timeout_s=0.3)

    assert result.status is ProposalStatus.TIMEOUT
    assert result.error_type == "WallTimeout"
    assert result.elapsed_s < 5


def test_a_killed_worker_is_replaced_for_the_next_proposal():
    """A timeout costs the candidate one proposal, not the rest of its budget.

    The timeout has to stay well clear of interpreter startup: the recovering call
    pays for a fresh worker out of its own deadline, so a timeout the size of a spawn
    would fail on a loaded box and prove nothing. The run's real timeout is 300s.
    """
    worker, supervise = caged(SleepsWhenAsked, wall_timeout_s=2.0)
    program = RemoteProgram(worker)
    try:
        timed_out = supervise(lambda: program.propose(1.0), "transition")
        recovered = supervise(lambda: program.propose(0.0), "transition")
    finally:
        worker.close()

    assert timed_out.status is ProposalStatus.TIMEOUT
    assert recovered.ok
    assert recovered.config == {"points": [1, 2, 3]}


def test_timeout_terminates_the_candidates_own_child(tmp_path):
    """Acceptance: a timed-out process AND its child are terminated. A candidate
    that forks a worker must not leave it running against the next proposal."""
    beacon = tmp_path / "beacon"

    result = run(ForksAWorker, kwargs={"beacon": str(beacon)}, wall_timeout_s=0.5)
    assert result.status is ProposalStatus.TIMEOUT

    time.sleep(0.2)
    settled = beacon.stat().st_size
    assert settled > 0, "the worker never started; the test proves nothing"

    time.sleep(0.3)
    assert beacon.stat().st_size == settled


def test_memory_hog_is_capped():
    result = run(MemoryHog, resident_bytes=256 * 1024**2)

    assert result.status is ProposalStatus.EXCEPTION
    assert result.error_type == "MemoryCap"


def test_the_memory_limit_is_headroom_the_candidate_can_actually_use():
    """The cap that kills an unbounded allocation must still permit a modest one,
    or it is not a limit — it is a cap that fails every candidate at import. This
    is where an RLIMIT_AS cap failed: a JAX candidate maps tens of GiB of address
    space while staying under a GiB resident, so it died here on VIRTUAL memory it
    never touched."""
    result = run(ModestAllocator, resident_bytes=1024**3)

    assert result.ok
    assert result.config["size"] == 64 * 1024**2


def test_cpu_cores_are_capped():
    """Equal wall time is only equal COMPUTE if every candidate gets the same
    number of cores; a multi-threaded BLAS candidate would otherwise win on
    hardware rather than on method."""
    result = run(ReportsItsCage, cpu_cores=1)

    assert result.ok
    assert result.config["cores"] == 1
    assert result.config["omp_threads"] == "1"


def test_the_gpu_is_hidden_from_the_candidate():
    """Same argument, larger factor. A candidate that reached the GPU would also
    make its own score depend on another tenant's device memory."""
    result = run(ReportsItsCage)

    assert result.ok
    assert result.config["cuda_devices"] == ""


def test_a_grading_process_that_can_see_a_gpu_refuses_to_grade(monkeypatch):
    """Caging the candidate does not cage the grading process: GigaEvo unpickles a
    JAX class there, which initializes CUDA before any code of ours runs. Only the
    launcher can prevent that, so a run that forgot must fail loudly rather than
    grade against a GPU the protocol says nobody has."""
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")

    with pytest.raises(ProtocolError, match="CPU-only"):
        require_cpu_only_grading_process(limits())

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    require_cpu_only_grading_process(limits())

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    with pytest.raises(ProtocolError):  # unset means every GPU is visible
        require_cpu_only_grading_process(limits())


def test_the_core_cap_is_inherited_by_anything_the_candidate_forks(tmp_path):
    """A candidate that forks workers must not escape its compute allowance."""
    report = tmp_path / "worker_cores"

    assert run(ForksAndReportsCores, kwargs={"report": str(report)}, cpu_cores=1).ok
    assert report.read_text(encoding="utf-8") == "1"


def test_raising_candidate_becomes_a_structured_failure():
    result = run(Raiser)

    assert result.status is ProposalStatus.EXCEPTION
    assert result.error_type == "ValueError"
    assert "candidate exploded" in result.error_message


def test_a_candidate_that_cannot_be_constructed_fails_every_proposal():
    worker, supervise = caged(Unbuildable)
    program = RemoteProgram(worker)
    try:
        results = [supervise(program.propose, "transition") for _ in range(2)]
    finally:
        worker.close()

    for result in results:
        assert result.status is ProposalStatus.EXCEPTION
        assert result.error_type == "RuntimeError"
        assert "cannot be constructed" in result.error_message


def test_none_return_is_invalid_not_success():
    result = run(ReturnsNone)

    assert result.status is ProposalStatus.INVALID_RETURN
    assert not result.ok


def test_unserializable_return_is_invalid_not_a_crash():
    result = run(ReturnsUnserializable)

    assert result.status is ProposalStatus.INVALID_RETURN
    assert "not serializable" in result.error_message


def test_nan_is_transported_faithfully_and_left_for_the_validator():
    """The sandbox decides whether a proposal RAN, not whether it is feasible.
    Rejecting NaN here would move a benchmark decision into the shared layer."""
    result = run(ReturnsNaN)

    assert result.status is ProposalStatus.SUCCESS
    assert math.isnan(result.config["points"][0])


def test_candidate_cannot_mutate_the_callers_state():
    incumbent = {"points": [1, 2, 3]}

    result = run(Vandal, incumbent)

    assert result.ok
    assert incumbent == {"points": [1, 2, 3]}


def test_hard_exit_without_a_result_is_a_failure_not_a_hang():
    result = run(HardExit)

    assert result.status is ProposalStatus.EXCEPTION
    assert result.error_type == "NoResult"
    assert "exited with 3" in result.error_message


def test_self_signalled_death_is_reported_by_signal_name():
    result = run(SelfKiller)

    assert result.status is ProposalStatus.EXCEPTION
    assert result.error_type == signal.Signals.SIGKILL.name


def test_stdout_and_stderr_are_captured():
    result = run(Chatty)

    assert result.ok
    assert "hello stdout" in result.stdout
    assert "hello stderr" in result.stderr


def test_captured_output_is_bounded_and_keeps_the_tail():
    result = run(Flooder, capture_bytes=1024)

    assert len(result.stdout) <= 1024
    assert "TAIL" in result.stdout


def test_budget_never_goes_negative():
    now = [0.0]
    budget = WallClockBudget(total_s=10.0, clock=lambda: now[0])

    now[0] = 25.0

    assert budget.remaining_s == 0.0
    assert budget.exhausted()


def test_supervisor_clamps_the_timeout_to_the_remaining_budget():
    now = [0.0]
    budget = WallClockBudget(total_s=100.0, clock=lambda: now[0])
    worker, supervise = caged(Sleeper, budget=budget, wall_timeout_s=30.0)
    program = RemoteProgram(worker)

    now[0] = 99.7
    try:
        result = supervise(program.propose, "transition")
    finally:
        worker.close()

    assert result.status is ProposalStatus.TIMEOUT
    assert result.elapsed_s < 5


def test_supervisor_refuses_to_launch_with_no_budget_left():
    now = [0.0]
    budget = WallClockBudget(total_s=1.0, clock=lambda: now[0])
    worker, supervise = caged(Wellbehaved, budget=budget)
    program = RemoteProgram(worker)

    now[0] = 2.0
    try:
        result = supervise(program.propose, "transition")
    finally:
        worker.close()

    assert result.status is ProposalStatus.TIMEOUT
    assert result.error_type == "NoBudget"
    assert result.elapsed_s == 0.0


@pytest.mark.parametrize(
    "program_class",
    [Wellbehaved, ReturnsNone, Raiser, HardExit, Sleeper],
    ids=["success", "invalid_return", "exception", "hard_exit", "timeout"],
)
def test_every_outcome_produces_exactly_one_terminal_event(tmp_path, program_class):
    log = tmp_path / "events.jsonl"
    with EventLogger(log, PROVENANCE) as logger:
        worker, supervise = caged(program_class, logger=logger, wall_timeout_s=0.6)
        program = RemoteProgram(worker)
        try:
            result = supervise(program.propose, "transition")
        finally:
            worker.close()

    events = list(read_events(log))

    assert len(events) == 1
    assert events[0]["event_type"] == "proposal"
    assert events[0]["status"] == str(result.status)


def test_every_event_carries_git_config_and_code_provenance(tmp_path):
    log = tmp_path / "events.jsonl"
    with EventLogger(log, PROVENANCE) as logger:
        logger.emit("run_start", representation="modular")
        worker, supervise = caged(Wellbehaved, logger=logger)
        try:
            supervise(RemoteProgram(worker).propose, "initialize")
        finally:
            worker.close()

    for event in read_events(log):
        assert event["git_commit"] == "86d9390c"
        assert event["protocol_lock_sha256"] == "a" * 64
        assert event["code_sha256"] == "b" * 64


def test_log_survives_a_kill_mid_write(tmp_path):
    """Acceptance: JSONL can be parsed after abrupt process failure. A run killed
    part-way through a line must still yield every event completed before it."""
    log = tmp_path / "events.jsonl"
    with EventLogger(log, PROVENANCE) as logger:
        for index in range(3):
            logger.emit("proposal", round=index)

    with open(log, "a", encoding="utf-8", newline="") as handle:
        handle.write('{"event_type": "proposal", "rou')

    events = list(read_events(log))

    assert len(events) == 3
    assert [event["round"] for event in events] == [0, 1, 2]
