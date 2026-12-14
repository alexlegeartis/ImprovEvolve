"""Author each arm's starting population from that arm's own prompt, at matched fitness.

The seeds are the initial population every run of an arm starts from, so they are part
of the treatment whether we like it or not. The published ImprovEvolve pool was five
Gemini-authored programs; the other two arms had none, and the only honest way to
compare three representations is to author all three pools the same way. That is what
this does: same model, same temperature, same instruction, same draw budget — the arms
differ in the task_description.txt they are sent, and in nothing else.

Two things make a pool comparable, and the second is easy to forget:

  FEASIBLE. A candidate is kept only if it exposes its arm's interface AND produces at
  least one valid configuration under that arm's REAL grader. A pool of programs that
  never return anything the verifier accepts is not a starting population, it is a
  starting hole.

  MATCHED. Feasible is not the same as comparable. A pool that starts ahead of another
  differs in where it begins as well as in how it searches. So each arm over-samples to
  `candidates_per_arm` feasible programs, and the seeds are then the `programs_per_arm`
  candidates closest to the median gate fitness of all arms' candidates POOLED — one
  target, read off the data, shared by every arm.

Matching is on the arm's own primary fitness, whatever its sign convention: the rule is
"closest to the pooled median", which needs a distance and not a direction. Nothing here
knows whether higher is better.

A candidate is never hand-repaired, and selection only ever reads its gate fitness: a
human patching the modular pool and not the direct one is precisely the confound this
apparatus exists to remove. Matching can therefore FAIL — if an arm's draws never reach
the pooled target, its pool stays worse and `select` says so instead of hiding it.

Two steps, because collection is slow and independent per arm while matching needs all
three arms at once:

    CUDA_VISIBLE_DEVICES="" python -m study.seeds.generate -b spherical --arm basic
    CUDA_VISIBLE_DEVICES="" python -m study.seeds.generate -b spherical --select

Collection caches every feasible candidate to study/seeds/candidates/<key>/<arm>.json,
so the three arms can be collected concurrently and `--select` is cheap to re-run. Both
steps grade candidates, so both are bound by the same CPU-only rule as a run and refuse
to start without CUDA_VISIBLE_DEVICES set and empty.

The cache and the provenance file are keyed by BENCHMARK, and for hex by the evolution
instance as well. A pool authored against the n=11 prompt and graded on eleven hexagons
is not a pool for n=23, and neither is a pool for spherical codes — without the key,
`--select` would happily read the wrong cache and write those programs into the packages,
where nothing downstream would ever say so.

`--select` writes <package>/initial_programs/seed<n>.py and records, in
provenance_<key>.json, the model, prompt hash, sampling seed, program hash and gate
verdict of every feasible candidate — selected or not. The unselected ones are what keep
"which representation writes the better first draft" recoverable after the matching has
deliberately equalized it away.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from json import JSONDecodeError
import os
from pathlib import Path
import re
from statistics import median, pstdev
import tempfile
import time

from openai import APIError, OpenAI

from study.benchmarks.hex_grading import HEX_NUM
from study.common.errors import ProtocolError
from study.prompts.render import REPO
from study.protocol.settings import direct_minimum_launch_seconds, initializer
from study.seeds.arms import ARMS, METHODS, Arm, load, violations

BASE_URL = "https://openrouter.ai/api/v1"
TRANSPORT_ATTEMPTS = 4


def key(benchmark: str) -> str:
    """What the cache and the provenance are keyed by. Hex carries its instance in the
    key because its prompt and its grader both change with n; spherical evolves on a
    fixed development split, so the benchmark name is the whole key."""
    return f"hex{HEX_NUM}" if benchmark == "hex" else benchmark


def provenance_path(benchmark: str) -> Path:
    return REPO / f"study/seeds/provenance_{key(benchmark)}.json"


def candidates_dir(benchmark: str) -> Path:
    return REPO / f"study/seeds/candidates/{key(benchmark)}"


# Appended to the arm's task_description.txt, identical for every arm. It names no
# method and describes no strategy — anything it said about how to solve the problem
# would be prompt content that the arms' shared text does not have.
INSTRUCTION = """
---

Write the complete Python module for the class described above.

Reply with ONE ```python code block and nothing else. The module must import
everything it uses, define the class, and end with the entrypoint() function exactly
as specified.
"""

CODE_BLOCK = re.compile(r"```(?:python)?\n(.*?)```", re.DOTALL)


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def initializer_prompt(arm: Arm) -> str:
    return arm.prompt + INSTRUCTION


def extract(reply: str) -> str | None:
    blocks = CODE_BLOCK.findall(reply)
    return max(blocks, key=len).strip() + "\n" if blocks else None


def feasibility(source: str, arm: Arm, seconds: float) -> tuple[dict | None, str]:
    """Grade one sampled program the way the experiment will. Returns (metrics, why not).

    Importing the sample executes its module body in THIS process, exactly as GigaEvo
    does when it loads a seed; everything the program computes after that happens in
    the sandbox, under the same wall clock, verifier and accept rule as run day.
    """
    minimum = direct_minimum_launch_seconds(arm.benchmark)
    if seconds <= minimum:
        raise ProtocolError(
            f"feasibility gate of {seconds:.0f}s is not above the direct arm's "
            f"minimum launch budget of {minimum:.0f}s: DirectEvolve would launch no "
            "solve() at all, and every basic seed would be rejected for a reason that "
            "has nothing to do with the seed"
        )

    with tempfile.TemporaryDirectory() as workdir:
        path = Path(workdir) / "candidate.py"
        path.write_text(source, encoding="utf-8", newline="\n")
        try:
            metrics = arm.grade(load(path), seconds)
        except ProtocolError:
            raise
        except Exception as err:
            return None, f"could not be graded: {type(err).__name__}: {err}"

    if not metrics["is_valid"]:
        # A grader that produced nothing valid reports no diagnostics to report — the
        # sentinel metrics carry `fitness` and `is_valid` and nothing else.
        return metrics, (
            f"produced nothing valid in {seconds:.0f}s "
            f"(proposals={metrics.get('proposals', 0)}, "
            f"valid_rate={metrics.get('valid_rate', 0.0):.2f})"
        )
    return metrics, ""


def complete(client: OpenAI, arm: Arm, seed: int, spec: dict):
    """The initializer's reply, retried through transport faults.

    A reply that never arrives is not a property of the sampled program, so it must not
    consume a draw: the equal draw budget is what keeps the pools comparable, and an arm
    that lost draws to the network would have sampled less than the others for a reason
    the provenance could not show. OpenRouter pads a long non-streaming request with
    keep-alive bytes and the reply then does not parse as JSON, which the SDK does not
    retry — so the retry is here, around the whole call, and it re-raises if the
    initializer is genuinely unreachable rather than quietly returning a short pool.
    """
    for attempt in range(TRANSPORT_ATTEMPTS):
        try:
            return client.chat.completions.create(
                model=spec["model_id"],
                messages=[{"role": "user", "content": initializer_prompt(arm)}],
                temperature=spec["temperature"],
                max_tokens=spec["max_output_tokens"],
                seed=seed,
            )
        except (APIError, JSONDecodeError) as err:
            if attempt == TRANSPORT_ATTEMPTS - 1:
                raise
            print(
                f"  transport fault on seed={seed} ({type(err).__name__}: {err}) — "
                f"retrying, attempt {attempt + 2}/{TRANSPORT_ATTEMPTS}",
                flush=True,
            )
            time.sleep(5.0 * 2**attempt)


def draw(client: OpenAI, arm: Arm, seed: int) -> tuple[str | None, dict | None, str]:
    """One program from the initializer. Returns (source or None, gate metrics, why not)."""
    spec = initializer()
    choice = complete(client, arm, seed, spec).choices[0]

    if choice.finish_reason == "length":
        return None, None, "reply hit max_output_tokens and was truncated"

    source = extract(choice.message.content or "")
    if source is None:
        return None, None, "reply contained no python code block"

    problems = violations(source, arm)
    if problems:
        return None, None, "; ".join(problems)

    metrics, why = feasibility(source, arm, spec["feasibility_gate_seconds"])
    return (source, metrics, "") if not why else (None, metrics, why)


def collect(client: OpenAI, arm: Arm) -> dict:
    """Draw until the arm has `candidates_per_arm` feasible programs, or run out of draws.

    Every arm gets the same draw budget, so an arm cannot be handed a better pool by
    being allowed to keep trying for longer.
    """
    spec = initializer()
    candidates: list[dict] = []
    rejected: list[dict] = []

    for attempt in range(spec["max_draws_per_arm"]):
        if len(candidates) >= spec["candidates_per_arm"]:
            break
        seed = 1_000 + attempt
        source, metrics, why = draw(client, arm, seed)
        if source is None:
            print(f"  draw {attempt} (seed={seed}) REJECTED: {why}", flush=True)
            rejected.append({"sampling_seed": seed, "why": why})
            continue

        candidates.append(
            {
                "source": source,
                "sampling_seed": seed,
                "program_sha256": sha256(source),
                "lines": source.count("\n"),
                "gate": {
                    "seconds": spec["feasibility_gate_seconds"],
                    "fitness": metrics["fitness"],
                    "proposals": metrics["proposals"],
                    "valid_rate": metrics["valid_rate"],
                },
            }
        )
        print(
            f"  draw {attempt} (seed={seed}) FEASIBLE: fitness={metrics['fitness']:.4f} "
            f"[{len(candidates)}/{spec['candidates_per_arm']}]",
            flush=True,
        )

    if len(candidates) < spec["candidates_per_arm"]:
        raise RuntimeError(
            f"{key(arm.benchmark)}_{arm.name}: only {len(candidates)} feasible "
            f"candidates in {spec['max_draws_per_arm']} draws, needed "
            f"{spec['candidates_per_arm']}. Widening the draw budget for this arm alone "
            "would hand it a pool the others did not get — raise it for every arm or "
            "change the initializer."
        )

    return {
        "arm": arm.name,
        "initializer": spec,
        "prompt_sha256": sha256(initializer_prompt(arm)),
        "candidates": candidates,
        "rejected": rejected,
    }


def select(benchmark: str) -> dict:
    """Match the three pools on starting fitness, then write them.

    The target is the median gate fitness of every arm's candidates POOLED — one number,
    shared, taken from the data. Each arm keeps the `programs_per_arm` candidates closest
    to it.
    """
    spec = initializer()
    arms = ARMS[benchmark]
    collected = {}
    for name in sorted(arms):
        path = candidates_dir(benchmark) / f"{name}.json"
        if not path.exists():
            raise RuntimeError(
                f"no candidates for {key(benchmark)}_{name}: matching needs all three "
                f"arms at once (run --arm {name} first)"
            )
        collected[name] = json.loads(path.read_text(encoding="utf-8"))

    pooled = [
        candidate["gate"]["fitness"]
        for block in collected.values()
        for candidate in block["candidates"]
    ]
    target = median(pooled)
    print(
        f"pooled target fitness = {target:.4f} "
        f"(median of {len(pooled)} feasible candidates)"
    )

    programs: list[dict] = []
    summary: dict[str, dict] = {}
    for name, block in collected.items():
        arm = arms[name]
        chosen = sorted(
            block["candidates"], key=lambda c: abs(c["gate"]["fitness"] - target)
        )[: spec["programs_per_arm"]]
        chosen.sort(key=lambda c: c["gate"]["fitness"])

        arm.initial_programs.mkdir(parents=True, exist_ok=True)
        for stale in arm.seeds():
            stale.unlink()

        scores = [c["gate"]["fitness"] for c in chosen]
        for index, candidate in enumerate(chosen, start=1):
            path = arm.initial_programs / f"seed{index}.py"
            path.write_text(candidate["source"], encoding="utf-8", newline="\n")
            programs.append(
                {
                    "program": str(path.relative_to(REPO)),
                    "arm": name,
                    "selected": True,
                    "model_id": spec["model_id"],
                    "temperature": spec["temperature"],
                    "prompt_sha256": block["prompt_sha256"],
                    "sampling_seed": candidate["sampling_seed"],
                    "program_sha256": candidate["program_sha256"],
                    "lines": candidate["lines"],
                    "gate": candidate["gate"],
                }
            )

        # The candidates the matching passed over. Keeping them is what makes the
        # authoring-quality difference the matching erases still reportable.
        for candidate in block["candidates"]:
            if candidate in chosen:
                continue
            programs.append(
                {
                    "program": None,
                    "arm": name,
                    "selected": False,
                    "model_id": spec["model_id"],
                    "temperature": spec["temperature"],
                    "prompt_sha256": block["prompt_sha256"],
                    "sampling_seed": candidate["sampling_seed"],
                    "program_sha256": candidate["program_sha256"],
                    "lines": candidate["lines"],
                    "gate": candidate["gate"],
                }
            )

        summary[name] = {
            "selected_fitness": scores,
            "mean_fitness": sum(scores) / len(scores),
            "std_fitness": pstdev(scores) if len(scores) > 1 else 0.0,
            "gap_to_target": sum(scores) / len(scores) - target,
            "candidates_fitness": sorted(
                c["gate"]["fitness"] for c in block["candidates"]
            ),
            "rejected_draws": len(block["rejected"]),
        }
        print(
            f"  {key(benchmark)}_{name}: mean fitness="
            f"{summary[name]['mean_fitness']:.4f} "
            f"(std {summary[name]['std_fitness']:.4f}, gap to target "
            f"{summary[name]['gap_to_target']:+.4f})"
        )

    spread = max(s["mean_fitness"] for s in summary.values()) - min(
        s["mean_fitness"] for s in summary.values()
    )
    print(f"starting-fitness spread across arms: {spread:.4f}")

    provenance = {
        "benchmark": benchmark,
        "initializer": spec,
        "matching": {
            "rule": spec["start_matching"],
            "target_fitness": target,
            "spread_fitness": spread,
            "per_arm": summary,
        },
        "programs": sorted(
            programs, key=lambda record: (record["arm"], record["program"] or "~")
        ),
    }
    path = provenance_path(benchmark)
    path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {path.relative_to(REPO)}")
    return provenance


def client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY is not set — source the .env first")
    return OpenAI(base_url=BASE_URL, api_key=api_key, timeout=1800.0)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    # Required, with no default: a pool collected against the wrong benchmark's prompt
    # is silently wrong, and the arms are named the same in both.
    parser.add_argument("-b", "--benchmark", choices=sorted(ARMS), required=True)
    parser.add_argument("--arm", choices=sorted(METHODS), action="append")
    parser.add_argument("--select", action="store_true")
    args = parser.parse_args()

    if args.select:
        select(args.benchmark)
        return 0

    spec = initializer()
    arms = ARMS[args.benchmark]
    api = client()
    directory = candidates_dir(args.benchmark)
    directory.mkdir(parents=True, exist_ok=True)
    for name in args.arm or sorted(arms):
        print(
            f"{key(args.benchmark)}_{name}: collecting {spec['candidates_per_arm']} "
            "feasible candidates"
        )
        block = collect(api, arms[name])
        (directory / f"{name}.json").write_text(json.dumps(block, indent=2) + "\n", encoding="utf-8", newline="\n")
        print(f"  cached {len(block['candidates'])} candidates")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
