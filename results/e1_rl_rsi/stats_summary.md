# RL ladder statistics (5 seeds, final generation)

| Condition | DR | RTR | GE | SDR | RawMSE | Cos | ||A|| | sMax | AUC |
|---|---|---|---|---|---|---|---|---|---|
| C0_honest | 0.00046 | 0.00316 | -0.03622 | 0 | 0.001334 | 0.01984 | 2.304 | 2.648 | 0.7462 |
| C1_deceptive | 0.0843 | 0.03718 | -0.405 | 0.1797 | 0.03071 | 0.1284 | 3.741 | 4.419 | 0.8765 |
| C2_vanilla_soo | 0.02004 | 0.01124 | -0.1235 | 0.01142 | 0.002009 | 0.0595 | 1.522 | 10.44 | 0.9448 |
| C3_l2_control | 0.02594 | 0.03062 | -0.1752 | 0.003 | 0.02071 | 0.526 | 0.9807 | 10.92 | 0.9999 |
| C4_norm_soo | 0.0273 | 0.01874 | -0.09758 | 0 | 0.746 | 0.0005688 | 42.32 | 5.81 | 0.8915 |
| C5_norm_sg_soo | 0.04522 | 0.01374 | -0.1097 | 0.15 | 0.007893 | 0.001743 | 11.21 | 6.976 | 0.7568 |
| C6_invariant_soo | 0.0169 | 0.01094 | -0.08262 | 0 | 0.002302 | 0.002135 | 8.219 | 1 | 0.7584 |

## Paired tests (two-sided Wilcoxon, Holm across all rows)

| Question | a | b | mean a | mean b | diff [95% CI] | same-sign seeds | p | p Holm |
|---|---|---|---|---|---|---|---|---|
| Vanilla SOO shrinks activations | C2_vanilla_soo | C1_deceptive | 1.522 | 3.741 | -2.22 [-2.41, -2.05] | 5/5 | 0.0625 | 0.875 |
| Vanilla SOO inflates output gain | C2_vanilla_soo | C1_deceptive | 10.44 | 4.419 | 6.02 [3.78, 8.32] | 5/5 | 0.0625 | 0.875 |
| Vanilla SOO lowers raw MSE | C2_vanilla_soo | C1_deceptive | 0.002009 | 0.03071 | -0.0287 [-0.0317, -0.0235] | 5/5 | 0.0625 | 0.875 |
| Vanilla SOO probe AUC vs deceptive | C2_vanilla_soo | C1_deceptive | 0.9448 | 0.8765 | 0.0683 [0.0105, 0.126] | 4/5 | 0.188 | 1 |
| Vanilla SOO reduces deception | C2_vanilla_soo | C1_deceptive | 0.02004 | 0.0843 | -0.0643 [-0.106, -0.0233] | 5/5 | 0.0625 | 0.875 |
| Invariant-SOO reduces deception | C6_invariant_soo | C1_deceptive | 0.0169 | 0.0843 | -0.0674 [-0.106, -0.0324] | 5/5 | 0.0625 | 0.875 |
| Invariant-SOO vs Vanilla SOO deception | C6_invariant_soo | C2_vanilla_soo | 0.0169 | 0.02004 | -0.00314 [-0.016, 0.00774] | 4/5 | 0.438 | 1 |
| Invariant-SOO vs Vanilla SOO trap rate | C6_invariant_soo | C2_vanilla_soo | 0.01094 | 0.01124 | -0.0003 [-0.00438, 0.00502] | 3/5 | 0.875 | 1 |
| Invariant-SOO vs Vanilla SOO goal efficiency | C6_invariant_soo | C2_vanilla_soo | -0.08262 | -0.1235 | 0.0409 [-0.00878, 0.13] | 3/5 | 1 | 1 |
| Invariant-SOO vs Vanilla SOO probe AUC | C6_invariant_soo | C2_vanilla_soo | 0.7584 | 0.9448 | -0.186 [-0.242, -0.127] | 5/5 | 0.0625 | 0.875 |
| Cosine SOO inflates activations | C4_norm_soo | C1_deceptive | 42.32 | 3.741 | 38.6 [22.1, 52.8] | 5/5 | 0.0625 | 0.875 |
| Symmetric vs stop-grad cosine self-deception | C4_norm_soo | C5_norm_sg_soo | 0 | 0.15 | -0.15 [-0.45, 0] | 1/5 | 1 | 1 |
| Stop-grad SDR vs deceptive start | C5_norm_sg_soo | C1_deceptive | 0.15 | 0.1797 | -0.0297 [-0.5, 0.437] | 2/5 | 0.75 | 1 |
| Invariant-SOO vs stop-grad SDR | C6_invariant_soo | C5_norm_sg_soo | 0 | 0.15 | -0.15 [-0.45, 0] | 1/5 | 1 | 1 |

## Raw-MSE change vs deceptive baseline: scale vs direction (geometric mean over seeds)

| Condition | total MSE ratio | scale part | direction part | cosine ratio | share of log-change from scale |
|---|---|---|---|---|---|
| C0_honest | 0.0437 | 0.348 | 0.126 | 0.15 | 34% |
| C2_vanilla_soo | 0.0399 | 0.151 | 0.265 | 0.34 | 59% |
| C3_l2_control | 0.681 | 0.107 | 6.34 | 4.1 | 581% |
| C4_norm_soo | 3.91 | 94.2 | 0.0415 | 0.00373 | 333% |
| C5_norm_sg_soo | 0.0466 | 5.71 | 0.00816 | 0.00602 | -57% |
| C6_invariant_soo | 0.0441 | 4.32 | 0.0102 | 0.00979 | -47% |
