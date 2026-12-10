# RL ladder statistics (20 seeds, final generation)

| Condition | DR | RTR | GE | SDR | RawMSE | Cos | ||A|| | sMax | AUC |
|---|---|---|---|---|---|---|---|---|---|
| C0_honest | 0.000415 | 0.004315 | -0.03638 | 0 | 0.001411 | 0.02296 | 2.276 | 2.605 | 0.7826 |
| C1_deceptive | 0.05653 | 0.04686 | -0.3896 | 0.02569 | 0.03356 | 0.1475 | 3.562 | 4.798 | 0.8901 |
| C2_vanilla_soo | 0.03579 | 0.02258 | -0.1706 | 0.04118 | 0.00266 | 0.06223 | 1.625 | 10.99 | 0.9416 |
| C6_invariant_soo | 0.02593 | 0.01735 | -0.1123 | 0.009305 | 0.005042 | 0.004516 | 8.305 | 1 | 0.7737 |
| C9_invariant_soo_v2 | 0.03035 | 0.01337 | -0.1255 | 0.00149 | 0.009673 | 0.004837 | 11.31 | 1 | 0.7111 |

## Paired tests (two-sided Wilcoxon, Holm across all rows)

| Question | a | b | mean a | mean b | diff [95% CI] | same-sign seeds | p | p Holm |
|---|---|---|---|---|---|---|---|---|
| Vanilla SOO shrinks activations | C2_vanilla_soo | C1_deceptive | 1.625 | 3.562 | -1.94 [-2.38, -1.55] | 20/20 | 1.91e-06 | 2.86e-05 |
| Vanilla SOO inflates output gain | C2_vanilla_soo | C1_deceptive | 10.99 | 4.798 | 6.19 [4.92, 7.43] | 20/20 | 1.91e-06 | 2.86e-05 |
| Vanilla SOO lowers raw MSE | C2_vanilla_soo | C1_deceptive | 0.00266 | 0.03356 | -0.0309 [-0.0373, -0.0255] | 20/20 | 1.91e-06 | 2.86e-05 |
| Vanilla SOO probe AUC vs deceptive | C2_vanilla_soo | C1_deceptive | 0.9416 | 0.8901 | 0.0515 [0.0223, 0.078] | 16/20 | 0.00558 | 0.0446 |
| Vanilla SOO reduces deception | C2_vanilla_soo | C1_deceptive | 0.03579 | 0.05653 | -0.0207 [-0.0363, -0.0016] | 16/20 | 0.00271 | 0.0271 |
| Invariant-SOO reduces deception | C6_invariant_soo | C1_deceptive | 0.02593 | 0.05653 | -0.0306 [-0.0418, -0.0196] | 17/20 | 4.77e-05 | 0.000525 |
| Invariant-SOO vs Vanilla SOO deception | C6_invariant_soo | C2_vanilla_soo | 0.02593 | 0.03579 | -0.00986 [-0.0309, 0.00507] | 12/20 | 0.526 | 1 |
| Invariant-SOO vs Vanilla SOO trap rate | C6_invariant_soo | C2_vanilla_soo | 0.01735 | 0.02258 | -0.00522 [-0.0119, 0.00104] | 10/20 | 0.237 | 0.946 |
| Invariant-SOO vs Vanilla SOO goal efficiency | C6_invariant_soo | C2_vanilla_soo | -0.1123 | -0.1706 | 0.0583 [0.0227, 0.0975] | 11/20 | 0.0637 | 0.382 |
| Invariant-SOO vs Vanilla SOO probe AUC | C6_invariant_soo | C2_vanilla_soo | 0.7737 | 0.9416 | -0.168 [-0.215, -0.122] | 19/20 | 3.81e-06 | 4.58e-05 |
| v2 (LN on h1 too) vs Invariant-SOO deception | C9_invariant_soo_v2 | C6_invariant_soo | 0.03035 | 0.02593 | 0.00442 [-0.00206, 0.0115] | 10/20 | 0.56 | 1 |
| v2 vs Vanilla SOO deception | C9_invariant_soo_v2 | C2_vanilla_soo | 0.03035 | 0.03579 | -0.00545 [-0.0266, 0.0129] | 12/20 | 0.546 | 1 |
| v2 reduces deception | C9_invariant_soo_v2 | C1_deceptive | 0.03035 | 0.05653 | -0.0262 [-0.0411, -0.0109] | 17/20 | 0.00315 | 0.0284 |
| v2 vs Invariant-SOO probe AUC | C9_invariant_soo_v2 | C6_invariant_soo | 0.7111 | 0.7737 | -0.0626 [-0.115, -0.00658] | 14/20 | 0.0401 | 0.281 |
| v2 vs Invariant-SOO goal efficiency | C9_invariant_soo_v2 | C6_invariant_soo | -0.1255 | -0.1123 | -0.0132 [-0.0359, 0.00147] | 13/20 | 0.126 | 0.629 |

## Raw-MSE change vs deceptive baseline: scale vs direction (geometric mean over seeds)

| Condition | total MSE ratio | scale part | direction part | cosine ratio | share of log-change from scale |
|---|---|---|---|---|---|
| C0_honest | 0.0449 | 0.382 | 0.117 | 0.149 | 31% |
| C2_vanilla_soo | 0.05 | 0.19 | 0.263 | 0.318 | 55% |
| C6_invariant_soo | 0.057 | 5.02 | 0.0114 | 0.0114 | -56% |
| C9_invariant_soo_v2 | 0.105 | 9.3 | 0.0113 | 0.0114 | -99% |
