# D1 — expA_aci per-candidate budget calibration (PRE-REGISTERED 2026-07-26)

Calibrates the **PROVISIONAL** `budgets.aci.candidate_evaluation_seconds: 600` in
`study/protocol/experiment_manifest.yaml` before the freeze (D3). 600s was "lifted
from hex for parity; PROVISIONAL — recalibrate in smoke before the freeze if a shorter
budget resolves the arms as well." This file commits the grid, the metrics, and the
decision rule **before** any number is read, so the budget choice cannot be post-hoc.

## What is being calibrated
The **per-candidate wall-clock budget** — the seconds one evolved program is given by
`grade_direct` / `grade_controller` (`study/benchmarks/aci_grading.py`) to search at
the fixed grid **N=50000**. NOT the outer MAP-Elites horizon (`max_mutants`), which is a
separate, already-fixed knob.

## Harness
`calibrate_budget.py` grades ONE `(arm, seconds)` cell per process (so
`getrusage(RUSAGE_CHILDREN).ru_maxrss` isolates the spawned worker's peak resident set —
the exact quantity the 8 GiB cap is enforced on). It reuses the FROZEN grading path
verbatim (`_caged` + `run`/`run_direct`); the only addition is an optional `EventLogger`
for per-call timing on the strong cells. **No LLM, no network** — grading is local
candidate execution + FFT scoring. Cells run **sequentially** on an unloaded box (per-call
FFT time is load-sensitive; concurrent cells would contaminate the timing).

## Grid (pre-declared)
| Cell | arm | seed program | seconds | per-call events? |
|---|---|---|---|---|
| 1 | basic   | `aci_basic/seed1` (cold ones→C=2/3)        | 600 | no |
| 2 | improve | `aci_improve/seed1` (cold ones→C=2/3)      | 600 | no |
| 3 | mixed   | `aci_mixed/seed1` (cold ones→C=2/3)         | 600 | no |
| 4 | strong  | `aci_improve_warm/warm_gemini5` (L-BFGS)    | 120 | yes |
| 5 | strong  | `aci_improve_warm/warm_gemini5` (L-BFGS)    | 300 | yes |
| 6 | strong  | `aci_improve_warm/warm_gemini5` (L-BFGS)    | 600 | yes |

**Why this grid.** All three cold seeds are deterministic and pinned to the 2/3 floor —
`solve`/`improve`/`perturb`/`propose` return `ones()` or identity (verified from source),
so a cold arm does NO search: its `best_c` is flat at 2/3 and its throughput is linear in
the budget. One point (the frozen 600s) therefore fully characterises each cold arm's
proposals-in-budget, `valid_rate`, worker stability and RSS; sweeping 120/300 would add no
signal. The **strong** cell is the only one whose `best_valid_c` depends on the budget (a
real L-BFGS candidate), so it carries the full 120/300/600 sweep — the informative axis.

## Metrics recorded per cell (machine-readable JSONL)
`wall_elapsed_s`, `proposals`(=calls for basic), `accepted`, `valid_rate`, `best_c`,
`best_valid_c`, `peak_rss_bytes`/`_gib`; strong cells add `percall_p50_s`/`p95`/`max`/`n`.

## Decision rule (COMMITTED before reading any output)
Keep **600s** unless ALL hold, in which case recalibrate down to the smallest
`B ∈ {300, 120}` that satisfies them:
1. **Plateau:** strong `best_valid_c` at `B` equals its 600s value within `1e-3` (an
   expensive real candidate has stopped improving by `B` — no search progress is lost).
2. **Not crippled:** every cold arm gets `proposals ≥ 100` at 600s with `valid_rate == 1.0`
   (the DirectEvolve-not-limited-to-one-call property holds; a proposals floor).
3. **Stable:** peak RSS at the 600s cells stays under **4 GiB** (≥2× margin below the 8 GiB
   cap) with no crash/timeout — a budget-independent safety gate that must pass regardless.

Otherwise **KEEP 600s** (hex parity, conservative). The burden is on the data to justify
shortening; the likely outcome is that the L-BFGS candidate is still climbing at 600s.

## No-peek statement
No ablation winners are consulted — nothing has been launched, so the evolved programs do
not exist. The cold arms sit at the 2/3 floor by construction; the strong candidate's
fitness (`warm_gemini5 ≈ 0.882 @ N=50000`) is ALREADY recorded (project memory) and
reveals nothing new. The budget decision is purely infrastructural.

## Outcome (run_20260726_002130 — all 6 cells exit 0)
Raw: `calibration/run_20260726_002130/results.jsonl`. Wall per cell matched the request
(cold ~590–600s; strong 121/301/601s), so the harness is honouring the budget clock.

| cell | proposals | valid_rate | best_valid_c | peak RSS |
|---|---|---|---|---|
| basic @600   | 77144 | 1.0    | 0.6666666666666665 | 0.034 GiB |
| improve @600 | 67992 | 1.0    | 0.6666666666666665 | 0.035 GiB |
| mixed @600   | 72700 | 1.0    | 0.6666666666666665 | 0.034 GiB |
| strong @120  | 121   | 0.9917 | 0.8817984124573197 | 0.134 GiB |
| strong @300  | 326   | 0.9969 | 0.8817984124573197 | 0.138 GiB |
| strong @600  | 660   | 0.9985 | 0.8817984124573197 | 0.137 GiB |

**Gates:** (2) not-crippled ✅ (cold arms ≫100 proposals, valid_rate 1.0), (3) stable ✅
(RSS ≪4 GiB, no crash/timeout), (1) plateau ✅ — but see the caveat. **Literal rule output:
shorten to the smallest B = 120s.**

**Caveat that qualifies the plateau (recorded before any budget is frozen).** strong
`best_valid_c` is byte-identical (0.8817984124573197) at 120/300/600s. This is not
"converged within 120s" — it is **budget-invariant**: `warm_gemini5`'s native L-BFGS reaches
its fixed optimum in the first Stage-A `improve` and strict-better acceptance never exceeds
it, so extra proposals (121→326→660) buy nothing. The plateau therefore reflects a WARM seed
with a fixed optimum reached immediately, NOT evidence that 120s is a sufficient SEARCH budget
for a COLD evolved candidate climbing from the 2/3 floor. The cold cells here are identity
floors (zero search), so this sweep cannot measure a real cold candidate's time-to-best. The
prereg's own premise for condition 1 ("an expensive real candidate has stopped improving by
B") is not genuinely met. **Final budget deferred to the owner (load-bearing frozen
parameter): 600s (matched-study parity + conservative) vs the literal-rule 120s (5× faster
campaign) vs 300s (compromise).**

**DECISION (owner, 2026-07-26): KEEP 600s.** Rationale: identical budget across all three
Exp-A benchmarks (hex / spherical / ACI) is a matched-study virtue and the conservative
choice; the confounded plateau (warm seed's fixed optimum, budget-invariant) is not
trustworthy evidence that the cold arms converge by 120s, and the only cost of 600s is
wall-clock. This is a documented deviation from the literal pre-registered output (120s),
made because the plateau proxy is warm-converged and cannot vouch for cold candidates
searching from the 2/3 floor. `manifest budgets.aci.candidate_evaluation_seconds: 600`
comment updated to "CALIBRATED + KEPT 2026-07-26"; no numeric change.
