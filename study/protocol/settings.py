"""The frozen protocol, read from the manifest rather than re-declared in code.

Every arm's validator builds its controller and its budget from here. If the
controller settings were literals in three validate.py files, one of them could
drift and the three-way comparison would quietly become a comparison of
controllers — which is the one confound this whole apparatus exists to remove.
"""

from __future__ import annotations

import csv
from functools import cache
from pathlib import Path

import yaml

from study.common.controller import ControllerConfig
from study.common.sandbox import SandboxLimits
from study.prompts.render import REPO

MANIFEST = REPO / "study/protocol/experiment_manifest.yaml"

_UNITS = {"KiB": 2**10, "MiB": 2**20, "GiB": 2**30}


@cache
def manifest() -> dict:
    return yaml.safe_load(MANIFEST.read_text(encoding="utf-8"))


@cache
def controller_config(benchmark: str) -> ControllerConfig:
    """Keyed by benchmark, shared by every ARM of it.

    The ladder's units are the benchmark's: hex sigma is a displacement, spherical
    intensity is a fraction in [0, 1]. What the study requires is that the three arms
    of one benchmark run the identical controller, and they do — there is one entry
    per benchmark here, never one per arm.
    """
    block = manifest()["controller"][benchmark]
    return ControllerConfig(
        stage_a_proposals=block["stage_a_seeds"],
        sigma_schedule=tuple(float(sigma) for sigma in block["sigma_schedule"]),
    )


def grading_seed() -> int:
    return int(manifest()["controller"]["grading_seed"])


def catalogue_snapshot() -> Path:
    return REPO / manifest()["benchmarks"]["spherical"]["catalogue_snapshot"]


@cache
def evolution_split(benchmark: str) -> tuple[tuple[int, int], ...]:
    """The (dimension, count) configurations every arm evolves on.

    Spherical's analogue of `evolution_instance`, and plural where that one is
    singular: the whole reason for moving off hex is that one instance cannot carry a
    generalisation claim. Same guarantee though — it is read from the manifest, so the
    three arms cannot end up evolving on different sets.
    """
    path = REPO / manifest()["benchmarks"][benchmark]["development_split"]
    rows = csv.DictReader(path.read_text(encoding="utf-8").splitlines())
    return tuple((int(row["dimension"]), int(row["count"])) for row in rows)


def evolution_instance(benchmark: str) -> int:
    """The one instance every arm evolves on.

    Singular on purpose. The problem packages, the prompts, the seed pool and the
    grader all key off this, so if the manifest ever declared two the three arms could
    silently end up evolving on different ones — which is not a slower experiment, it
    is a different experiment.
    """
    instances = manifest()["benchmarks"][benchmark]["evolution_instances"]
    if len(instances) != 1:
        raise ValueError(
            f"{benchmark} declares {len(instances)} evolution instances, expected 1: "
            f"{instances}. Every arm evolves on the same single instance."
        )
    return int(instances[0])


def best_known(benchmark: str, instance: int) -> float:
    """The reference the arms are measured against, from the manifest and nowhere else."""
    return float(manifest()["benchmarks"][benchmark]["best_known"][instance])


@cache
def initializer() -> dict:
    """The proposer that wrote LLM-authored seed pools. Retired 2026-07-17: the
    manifest's seed_protocol is now trivial_identical (one deterministic seed per
    arm), so there is no initializer block to read."""
    block = manifest()["llm"].get("initializer")
    if block is None:
        raise RuntimeError(
            "llm.initializer was retired 2026-07-17 in favor of llm.seed_protocol "
            "(trivial identical seeds); study.seeds.generate no longer applies."
        )
    return block


def candidate_seconds(benchmark: str) -> float:
    return float(manifest()["budgets"][benchmark]["candidate_evaluation_seconds"])


def config_seconds(benchmark: str) -> float:
    """Spherical's budget unit: seconds per (d, N) configuration, not per candidate.

    Distinct from `candidate_seconds` on purpose. The 14 configs are graded
    concurrently, so a candidate's wall clock is one config's budget — reusing the
    per-candidate key here would silently mean a 14x different thing.
    """
    return float(manifest()["budgets"][benchmark]["config_evaluation_seconds"])


def startup_seconds(benchmark: str) -> float:
    """How long the harness gives itself to get a candidate ready to be CALLED.

    A separate key from the search budget because it is a separate thing, paid by the
    harness: spawning the worker and importing what the candidate imports is not search,
    and on a busy box it dwarfed it. Billed to the search it made a candidate's score
    depend on how many rivals happened to be starting alongside it.
    """
    return float(manifest()["budgets"][benchmark]["candidate_startup_seconds"])


def direct_minimum_launch_seconds(benchmark: str) -> float:
    return float(manifest()["budgets"][benchmark]["direct_minimum_launch_seconds"])


def _bytes(allowance: str) -> int:
    number, unit = allowance[:-3], allowance[-3:]
    return int(float(number) * _UNITS[unit])


def sandbox_limits(wall_timeout_s: float) -> SandboxLimits:
    """The same cage for every arm. An unequal sandbox is a confound: a candidate
    given more cores, or a GPU, turns equal wall time into unequal compute."""
    block = manifest()["security"]
    return SandboxLimits(
        wall_timeout_s=wall_timeout_s,
        resident_bytes=_bytes(block["candidate_resident_limit"]),
        cpu_cores=block["cpu_limit"],
        gpu_visible=block["gpu_visible"],
    )
