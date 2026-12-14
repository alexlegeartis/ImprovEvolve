# Experiment A — reviewer-proof statistical results

> Every numerical table below is generated from results/stats_full.json. The analysis is deterministic: bootstrap RNG seed 20260715, 10,000 resamples.

## Design & preregistration

Experiment A compares DirectEvolve (basic), UnifiedEvolve (mixed), and ImprovEvolve (improve), with five complete replicas per arm on the same 14-configuration spherical-codes panel. Everything except the LLM interface was matched. The sole preregistered primary response is final_fitness, the champion fitness selected by search. Every other axis is explicitly secondary, exploratory, descriptive, or a confound control.

The primary inference is unblocked (Kruskal–Wallis and unpaired Mann–Whitney) because LLM sampling at temperature 0.6 and the unseeded evolution RNG are independent across all 15 runs. Replica labels match launch windows only. Friedman, average within-replica ranks, Wilcoxon, and the slope plot are corroborative blocked views, not evidence of true RNG pairing. Nothing was seeded.

With n=5 per arm, effect sizes lead. The smallest possible two-sided Mann–Whitney p is 2/C(10,5) = 2/252 = 0.0079: perfect separation only barely clears 0.05 before correction. Large effects with non-significant p-values are the expected signature of a possible real but underpowered effect—not proof, and not evidence of no difference.

## Data handling

The script imports discover, load_run, Run, Program, SLUGS, DISP, and N_REPLICAS from the validated eval_experiment_a.py layer. It never parses storage JSON. Programs are ordered and trajectories aligned only by canonical iteration, never created_at or atomic_counter. Ungraded programs are excluded only when metrics.fitness is absent. Validated discover retains the latest five directories per arm and drops pre-experiment leftovers.

Validated discovery reported no pre-experiment leftover.

All stored per-run scalars—final, seed, delta, gain, champion diagnostics, health metrics, counts, and n_graded—matched the independent per_run.json field-for-field before any output was written.

| arm | graded programs, replicas 1–5 |
|---|---:|
| DirectEvolve | 497, 494, 494, 494, 497 |
| UnifiedEvolve | 494, 494, 495, 496, 495 |
| ImprovEvolve | 496, 493, 495, 493, 495 |

## Results, primary axis (final_fitness)

| arm | n | mean | SD | median | IQR | bootstrap 95% CI of mean | average replica rank (1=best) |
|---|---:|---:|---:|---:|---:|---:|---:|
| DirectEvolve | 5 | 0.041 | 0.031 | 0.052 | 0.052 | [0.017, 0.065] | 2.40 |
| UnifiedEvolve | 5 | 0.029 | 0.033 | 0.020 | 0.005 | [0.008, 0.059] | 2.60 |
| ImprovEvolve | 5 | 0.120 | 0.064 | 0.117 | 0.057 | [0.069, 0.166] | 1.00 |

The primary omnibus test is significant: Kruskal–Wallis H=6.740, p=0.0344. Blocked corroboration: Friedman chi-square=7.600, p=0.0224. The secondary parametric robustness check is Welch ANOVA F=3.819, p=0.0713. Shapiro–Wilk is fully reported in the JSON but has very little diagnostic power at n=5.

| pair (first minus second) | MW U | raw p | Holm p | Cliff delta (magnitude) | rank-biserial | Wilcoxon Holm p | Welch-t p |
|---|---:|---:|---:|---:|---:|---:|---:|
| DirectEvolve minus UnifiedEvolve | 14.0 | 0.8413 | 0.8413 | +0.12 (negligible) | +0.12 | 0.8125 | 0.5626 |
| DirectEvolve minus ImprovEvolve | 3.0 | 0.0556 | 0.1111 | -0.76 (large) | -0.76 | 0.1875 | 0.0475 |
| UnifiedEvolve minus ImprovEvolve | 1.0 | 0.0159 | 0.0476 | -0.92 (large) | -0.92 | 0.1875 | 0.0288 |

**Honest verdict.** ImprovEvolve has the best observed end-to-end mean (0.120 versus 0.029 UnifiedEvolve and 0.041 DirectEvolve) and best average rank. The effect is large against DirectEvolve (the table direction Direct-minus-Improv gives Cliff delta=-0.76) and UnifiedEvolve (Unified-minus-Improv delta=-0.92). The omnibus is significant (KW p=0.0344); the ImprovEvolve-vs-UnifiedEvolve pair survives Holm correction (Holm p=0.0476), while ImprovEvolve-vs-DirectEvolve is a large effect that does not clear Holm at n=5 (Holm p=0.1111). The evidence supports ImprovEvolve being best; at n=5 it is not yet conclusively separated from DirectEvolve.

![Final fitness and delta](results/exp_a_final_and_delta.png)

## Seed confound eliminated by construction

In v1 the three interfaces shipped different warm-start seeds (DirectEvolve ≈0.057 vs UnifiedEvolve/ImprovEvolve ≈0.15), confounding the interface effect with seed quality. v2 replaces all three with one trivial identity seed that returns the Cohn warm start unchanged, so every seed scores fitness 0.000 exactly on every configuration (smoke-verified to full float64 precision). Final fitness is therefore the pure search contribution, and delta = final minus seed is degenerate by design (delta ≡ final); the table below is a consistency check, not a separate analysis.

| arm | mean best seed | mean final | mean delta | delta bootstrap 95% CI | delta average rank |
|---|---:|---:|---:|---:|---:|
| DirectEvolve | 0.000 | 0.041 | 0.041 | [0.017, 0.065] | 2.40 |
| UnifiedEvolve | 0.000 | 0.029 | 0.029 | [0.008, 0.059] | 2.60 |
| ImprovEvolve | 0.000 | 0.120 | 0.120 | [0.070, 0.166] | 1.00 |

Every arm's mean seed is 0.000, so the delta column reproduces the final-fitness column exactly and the delta omnibus (KW p=0.0344) equals the primary. There is no seed head-start to subtract: ImprovEvolve's end-to-end lead is entirely a search-quality difference. The seed-versus-final panel below shows all fifteen runs departing from the same zero start.

![Seed versus final](results/exp_a_seed_vs_final.png)

![Blocked slope view](results/exp_a_paired_slope.png)

![Effect-size forest](results/exp_a_effect_sizes.png)

## Trajectory analysis

AUC holds Run.best_so_far as a step function on integer iteration, truncates every run to the common maximum 492, integrates, and divides by that maximum. Because every seed is 0.000, the delta trajectory coincides with the raw trajectory; the two AUC columns below are identical.

| arm | raw normalized AUC mean | raw KW p | delta-AUC mean | delta-AUC KW p |
|---|---:|---:|---:|---:|
| DirectEvolve | 0.016 | 0.1023 | 0.016 | 0.1023 |
| UnifiedEvolve | 0.006 | 0.1023 | 0.006 | 0.1023 |
| ImprovEvolve | 0.058 | 0.1023 | 0.058 | 0.1023 |

Iterations to threshold are reached-run median (reached/5). Unreached runs remain censored/NA and are never imputed:

| arm | threshold 0.15 | threshold 0.20 | threshold 0.25 |
|---|---:|---:|---:|
| DirectEvolve | NA (0/5) | NA (0/5) | NA (0/5) |
| UnifiedEvolve | NA (0/5) | NA (0/5) | NA (0/5) |
| ImprovEvolve | 381 (2/5) | NA (0/5) | NA (0/5) |

With zero seeds the raw and delta trajectories are one and the same curve; ImprovEvolve is the only arm any of whose runs reach the 0.15 threshold (2 of 5). The trajectory view is not promoted over final fitness.

![Raw and delta trajectories](results/exp_a_trajectory.png)

## Secondary axes

This is an exploratory family. Complete nonparametric, blocked, parametric, normality, Holm-adjusted pairwise, and effect-size results remain in stats_full.json; no favorable secondary p-value is promoted.

| axis (arm means) | DirectEvolve | UnifiedEvolve | ImprovEvolve |
|---|---:|---:|---:|
| gain_floored | 0.041 | 0.029 | 0.121 |
| champion mean_mu | 0.481231 | 0.481288 | 0.480857 |
| proposed mean_mu | 0.481231 | 0.481288 | 0.480858 |
| invalid fraction | 0.122 | 0.082 | 0.280 |
| mean valid rate | 0.577 | 0.634 | 0.447 |
| configs improved | 7.0 | 5.2 | 10.6 |
| configs dead | 0.0 | 0.0 | 0.0 |
| champion proposals | 73.4 | 74.2 | 76.8 |
| champion accepted | 49.4 | 15.2 | 24.4 |

Accepted-incumbent and best-proposal mean_mu converge near 0.480 in every arm. The interface affects search efficiency and candidate validity, not the physical-coherence ceiling reached.

Validity is the one secondary axis that separates significantly (invalid fraction KW p=0.0025): ImprovEvolve is the *highest*-invalid arm (0.280 vs 0.122 DirectEvolve and 0.082 UnifiedEvolve). Its perturb/basin-hopping loop explores harder and emits more degenerate candidate configurations — an interface-intrinsic explore-cost that co-occurs with, and does not prevent, its higher final fitness. (This reverses v1, where ImprovEvolve was the lowest-invalid arm; under equal zero seeds the exploration cost surfaces.)

Proposal and acceptance counts are descriptive only and non-zero for every arm. Even DirectEvolve champions made 73.4 proposals on average: the evolved programs run internal optimization loops, so describing the DirectEvolve arm as one-shot would be false at program level.

At n=5, a mean bootstrap has at most 5^5 = 3,125 distinct ordered resamples. Its intervals are indicative descriptive bands, not exact small-sample guarantees.

## Reviewer anticipation

| likely attack | honest response or concession |
|---|---|
| **n=5 is underpowered.** | Agreed. Exact MW resolution is coarse; the omnibus is significant and ImprovEvolve-vs-UnifiedEvolve clears Holm, but separating ImprovEvolve from DirectEvolve needs more replicas. |
| **Arms start from unequal seeds.** | Not in v2. All three arms use one trivial identity seed scoring 0.000 exactly, so the v1 seed-start confound is eliminated by construction and final fitness is the pure search contribution. |
| **Wall-clock grading moves with machine load.** | The grader and budget were identical, reducing systematic bias, but uncontrolled shared-machine load can add noise or interact with launch timing. No load telemetry removes this limit. |
| **Many axes invite cherry-picking.** | Final fitness is the sole primary. Holm covers three pairs within every axis; all others remain exploratory. |
| **Bootstrap CIs are fragile at n=5.** | Agreed. The 3,125-support caveat is explicit; raw points, SD, median, IQR, range, ranks, and effects remain visible. |
| **This is one benchmark.** | Agreed. Fourteen configurations broaden within-task coverage but are already aggregated; they do not show cross-domain generality. |

## Limitations

The study has five independent runs per arm, no controlled RNG pairing, one task family, and possible wall-clock/load noise. Exact tests have low resolution, Shapiro checks are weak, Welch checks are unstable, and bootstrap intervals have small discrete support. Hard thresholds also censor runs; censoring is shown, never imputed. A definitive claim requires more independent replicas, controlled-load grading, and additional benchmark families.

## Honest conclusion

From an identical zero start, ImprovEvolve delivers the best final fitness (mean 0.120 vs 0.041 DirectEvolve and 0.029 UnifiedEvolve) and the best rank in every replica. Because all seeds score 0.000, this lead is purely a search-quality difference. The omnibus is significant (KW p=0.0344) and ImprovEvolve beats UnifiedEvolve after Holm correction (p=0.0476); the ImprovEvolve-vs-DirectEvolve gap is a large effect (Cliff delta -0.76) that does not clear Holm at n=5. Physical coherence converges near mean_mu 0.480 for all arms, so the interface changes search yield, not the coherence ceiling. With the v1 seed confound removed, the v2 result is stronger than v1's: the paper's ImprovEvolve interface is significantly best on the primary omnibus, with the one within-family caveat that its edge over DirectEvolve is not yet resolved at this sample size.
