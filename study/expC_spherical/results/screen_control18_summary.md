# Control18 screening summary (§11.5)

15/15 champions graded, split=control18, seconds=600, seed=101

| arm | replica | fitness | gain_floored | improved | dead | valid_rate | dev-pick |
|---|---|---|---|---|---|---|---|
| basic | r1 | 0.022911 | 0.022911 | 11/18 | 0 | 0.9770 |  |
| basic | r2 | 0.011508 | 0.011508 | 6/18 | 0 | 0.9648 |  |
| basic | r3 | 0.021535 | 0.021535 | 9/18 | 0 | 0.9545 | <- |
| basic | r4 | 0.000000 | 0.000000 | 0/18 | 0 | 0.9583 |  |
| basic | r5 | 0.000356 | 0.000356 | 5/18 | 0 | 1.0000 |  |
| improve | r1 | 0.023086 | 0.023086 | 10/18 | 0 | 0.9973 |  |
| improve | r2 | 0.037199 | 0.044193 | 8/18 | 0 | 0.9920 | <- |
| improve | r3 | 0.041045 | 0.044000 | 16/18 | 0 | 0.9844 |  |
| improve | r4 | 0.047434 | 0.047434 | 9/18 | 0 | 0.9897 |  |
| improve | r5 | 0.083859 | 0.090636 | 12/18 | 0 | 0.9936 |  |
| mixed | r1 | 0.009735 | 0.009735 | 4/18 | 0 | 0.9583 |  |
| mixed | r2 | 0.028665 | 0.028665 | 8/18 | 0 | 0.9921 |  |
| mixed | r3 | 0.000530 | 0.000530 | 6/18 | 0 | 0.9981 |  |
| mixed | r4 | 0.000426 | 0.000426 | 1/18 | 0 | 0.9890 |  |
| mixed | r5 | 0.014215 | 0.019681 | 10/18 | 0 | 0.9664 | <- |

## Per-arm (fitness on Control18)

- basic: mean 0.011262 +- 0.011035 (n=5), best r1 0.022911; dev pick r3 is control winner: NO (control best = r1)
- improve: mean 0.046525 +- 0.022700 (n=5), best r5 0.083859; dev pick r2 is control winner: NO (control best = r5)
- mixed: mean 0.010714 +- 0.011673 (n=5), best r2 0.028665; dev pick r5 is control winner: NO (control best = r2)
- Kruskal-Wallis across arms: H=8.7200, p=0.0128

## Dev-selected candidates, per-dimension gain_floored

- basic_r3: d8:4.37e-04  d9:2.65e-04  d10:3.01e-04  d11:0.00e+00  d12:1.20e-04  d13:1.03e-04  d14:0.00e+00  d15:7.13e-04  d16:0.00e+00
- improve_r2: d8:7.26e-04  d9:3.59e-04  d10:5.34e-04  d11:0.00e+00  d12:1.04e-04  d13:1.01e-03  d14:0.00e+00  d15:1.25e-03  d16:0.00e+00
- mixed_r5: d8:3.68e-04  d9:3.06e-04  d10:6.04e-05  d11:0.00e+00  d12:9.73e-05  d13:1.71e-04  d14:6.04e-06  d15:7.36e-04  d16:2.64e-05

