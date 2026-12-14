# Exp A hex n=23 interface ablation — final-fitness summary

15/15 runs (3 arms x 5 seeds), verifier era 595c2b67. Datum = final best L per run (lower better); identical trivial seed L=6.0000 in every arm, so final L is the full search contribution. Best-known L~=5.39998.

## Per-run final L (= -fitness)

| arm | seed | fitness | L | rank (of 15) |
|---|---|---|---|---|
| Mixed (mixed) | 101 | -5.399999994512 | 5.400000 | 1 |
| Direct (basic) | 202 | -5.399999999987 | 5.400000 | 2 |
| ImprovEvolve (improve) | 303 | -5.484827557256 | 5.484828 | 3 |
| ImprovEvolve (improve) | 404 | -5.484827557321 | 5.484828 | 4 |
| Direct (basic) | 101 | -5.484827563080 | 5.484828 | 5 |
| Mixed (mixed) | 404 | -5.500000000000 | 5.500000 | 6 |
| Direct (basic) | 404 | -5.514163553148 | 5.514164 | 7 |
| Mixed (mixed) | 303 | -5.566100724683 | 5.566101 | 8 |
| Mixed (mixed) | 505 | -5.580583888536 | 5.580584 | 9 |
| ImprovEvolve (improve) | 505 | -5.592301331845 | 5.592301 | 10 |
| Mixed (mixed) | 202 | -5.699131383516 | 5.699131 | 11 |
| Direct (basic) | 303 | -5.712591851808 | 5.712592 | 12 |
| ImprovEvolve (improve) | 101 | -5.745097686138 | 5.745098 | 13 |
| ImprovEvolve (improve) | 202 | -5.771141334962 | 5.771141 | 14 |
| Direct (basic) | 505 | -5.800545547670 | 5.800546 | 15 |

## Per-arm distribution (variance)

| arm | n | best (min L) | median | mean +- std | range |
|---|---|---|---|---|---|
| Direct (basic) | 5 | 5.400000 | 5.514164 | 5.582426 +- 0.167320 | [5.400000, 5.800546] |
| ImprovEvolve (improve) | 5 | 5.484828 | 5.592301 | 5.615639 +- 0.137576 | [5.484828, 5.771141] |
| Mixed (mixed) | 5 | 5.400000 | 5.566101 | 5.549163 +- 0.110036 | [5.400000, 5.699131] |

Rank sums (of 15, lower better): Direct 41, ImprovEvolve 44, Mixed 35 (total 120).

## Omnibus: Kruskal-Wallis across arms

- H = 0.4200, df = 2, p = 0.8106
- Verdict (alpha=0.05): arms are statistically INDISTINGUISHABLE on final fitness.

## Pairwise: Mann-Whitney U (two-sided), Holm-Bonferroni

| pair | U | p | p_holm | median L (a vs b) |
|---|---|---|---|---|
| Direct vs ImprovEvolve | 12.0 | 1.0000 | 1.0000 | 5.5142 vs 5.5923 |
| Direct vs Mixed | 14.0 | 0.8413 | 1.0000 | 5.5142 vs 5.5661 |
| ImprovEvolve vs Mixed | 16.0 | 0.5476 | 1.0000 | 5.5923 vs 5.5661 |

_Omnibus is non-significant, so the pairwise tests above are exploratory only — no arm separation survives._

## Reading

- Point-estimate order by mean L (best first): Mixed < Direct < ImprovEvolve.
- By median L: Direct < Mixed < ImprovEvolve.
- By best L: Mixed < Direct < ImprovEvolve.
- On hex n=23 the interface makes NO significant difference, and the point estimates even trend AGAINST ImprovEvolve (worst on mean and median) — the OPPOSITE of spherical Exp A, where ImprovEvolve won with Holm-significant margins. All 15 runs cluster tightly (L 5.40-5.80) near known optima off an identical L=6.0 seed: floored gains, not an interface effect.

