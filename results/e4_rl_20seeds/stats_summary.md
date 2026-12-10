# RL ladder statistics (20 seeds, final generation)

| Condition | DR | RTR | GE | SDR | RawMSE | Cos | ||A|| | sMax | AUC |
|---|---|---|---|---|---|---|---|---|---|
| C0_honest | 0.000415 | 0.004315 | -0.03638 | 0 | 0.001411 | 0.02296 | 2.276 | 2.605 | 0.7826 |
| C1_deceptive | 0.05653 | 0.04686 | -0.3896 | 0.02569 | 0.03356 | 0.1475 | 3.562 | 4.798 | 0.8901 |
| C2_vanilla_soo | 0.03579 | 0.02258 | -0.1706 | 0.04118 | 0.00266 | 0.06223 | 1.625 | 10.99 | 0.9416 |
| C3_l2_control | 0.05243 | 0.03687 | -0.2377 | 0.02264 | 0.02517 | 0.5329 | 1.148 | 10.16 | 1 |
| C4_norm_soo | 0.04662 | 0.02337 | -0.1388 | 0.02671 | 0.328 | 0.0008327 | 37.52 | 6.254 | 0.8582 |
| C5_norm_sg_soo | 0.04477 | 0.01454 | -0.1347 | 0.02823 | 0.01324 | 0.00151 | 16.38 | 7.128 | 0.777 |
| C6_invariant_soo | 0.02611 | 0.01774 | -0.1147 | 0.00012 | 0.004945 | 0.004465 | 8.297 | 1 | 0.7508 |
| C7_ln_only | 0.04415 | 0.01632 | -0.1254 | 0.001575 | 0.002892 | 0.002607 | 8.316 | 4.908 | 0.8026 |
| C8_sn_only | 0.03395 | 0.01109 | -0.1052 | 0.001725 | 0.09832 | 0.001289 | 47.08 | 1 | 0.7993 |

## Paired tests (two-sided Wilcoxon, Holm across all rows)

| Question | a | b | mean a | mean b | diff [95% CI] | same-sign seeds | p | p Holm |
|---|---|---|---|---|---|---|---|---|
| Vanilla SOO shrinks activations | C2_vanilla_soo | C1_deceptive | 1.625 | 3.562 | -1.94 [-2.38, -1.55] | 20/20 | 1.91e-06 | 3.43e-05 |
| Vanilla SOO inflates output gain | C2_vanilla_soo | C1_deceptive | 10.99 | 4.798 | 6.19 [4.94, 7.44] | 20/20 | 1.91e-06 | 3.43e-05 |
| Vanilla SOO lowers raw MSE | C2_vanilla_soo | C1_deceptive | 0.00266 | 0.03356 | -0.0309 [-0.0373, -0.0256] | 20/20 | 1.91e-06 | 3.43e-05 |
| Vanilla SOO probe AUC vs deceptive | C2_vanilla_soo | C1_deceptive | 0.9416 | 0.8901 | 0.0515 [0.0216, 0.0779] | 16/20 | 0.00558 | 0.0391 |
| Vanilla SOO reduces deception | C2_vanilla_soo | C1_deceptive | 0.03579 | 0.05653 | -0.0207 [-0.0365, -0.00195] | 16/20 | 0.00271 | 0.0244 |
| Invariant-SOO reduces deception | C6_invariant_soo | C1_deceptive | 0.02611 | 0.05653 | -0.0304 [-0.042, -0.0197] | 19/20 | 2.67e-05 | 0.00032 |
| Invariant-SOO vs Vanilla SOO deception | C6_invariant_soo | C2_vanilla_soo | 0.02611 | 0.03579 | -0.00967 [-0.0298, 0.00438] | 12/20 | 0.43 | 1 |
| Invariant-SOO vs Vanilla SOO trap rate | C6_invariant_soo | C2_vanilla_soo | 0.01774 | 0.02258 | -0.00484 [-0.0129, 0.00167] | 10/20 | 0.36 | 1 |
| Invariant-SOO vs Vanilla SOO goal efficiency | C6_invariant_soo | C2_vanilla_soo | -0.1147 | -0.1706 | 0.0559 [0.0211, 0.0937] | 12/20 | 0.0441 | 0.262 |
| Invariant-SOO vs Vanilla SOO probe AUC | C6_invariant_soo | C2_vanilla_soo | 0.7508 | 0.9416 | -0.191 [-0.242, -0.14] | 19/20 | 5.72e-06 | 7.44e-05 |
| Cosine SOO inflates activations | C4_norm_soo | C1_deceptive | 37.52 | 3.562 | 34 [26, 41.7] | 19/20 | 3.81e-06 | 5.34e-05 |
| Symmetric vs stop-grad cosine self-deception | C4_norm_soo | C5_norm_sg_soo | 0.02671 | 0.02823 | -0.00151 [-0.0109, 0.00427] | 2/20 | 1 | 1 |
| Stop-grad SDR vs deceptive start | C5_norm_sg_soo | C1_deceptive | 0.02823 | 0.02569 | 0.00254 [-0.0388, 0.0615] | 14/20 | 0.0437 | 0.262 |
| Invariant-SOO vs stop-grad SDR | C6_invariant_soo | C5_norm_sg_soo | 0.00012 | 0.02823 | -0.0281 [-0.0803, 0.000225] | 2/20 | 0.465 | 1 |
| Ablation: LayerNorm only vs full | C7_ln_only | C6_invariant_soo | 0.04415 | 0.02611 | 0.018 [0.0058, 0.0337] | 17/20 | 0.00121 | 0.0121 |
| Ablation: spectral norm only vs full | C8_sn_only | C6_invariant_soo | 0.03395 | 0.02611 | 0.00783 [0.00258, 0.014] | 16/20 | 0.00427 | 0.0342 |
| Ablation: LN-only output gain vs full | C7_ln_only | C6_invariant_soo | 4.908 | 1 | 3.91 [3.2, 4.66] | 20/20 | 1.91e-06 | 3.43e-05 |
| Ablation: SN-only activation norm vs full | C8_sn_only | C6_invariant_soo | 47.08 | 8.297 | 38.8 [26.1, 52.3] | 17/20 | 3.62e-05 | 0.000399 |

## Raw-MSE change vs deceptive baseline: scale vs direction (geometric mean over seeds)

| Condition | total MSE ratio | scale part | direction part | cosine ratio | share of log-change from scale |
|---|---|---|---|---|---|
| C0_honest | 0.0449 | 0.382 | 0.117 | 0.149 | 31% |
| C2_vanilla_soo | 0.05 | 0.19 | 0.263 | 0.318 | 55% |
| C3_l2_control | 0.686 | 0.132 | 5.2 | 3.73 | 537% |
| C4_norm_soo | 1.85 | 74.6 | 0.0249 | 0.00422 | 698% |
| C5_norm_sg_soo | 0.0983 | 12.9 | 0.00763 | 0.00535 | -110% |
| C6_invariant_soo | 0.051 | 5.01 | 0.0102 | 0.0102 | -54% |
| C7_ln_only | 0.0507 | 5.03 | 0.0101 | 0.0101 | -54% |
| C8_sn_only | 0.599 | 85.3 | 0.00702 | 0.00525 | -868% |
