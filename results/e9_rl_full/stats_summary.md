{
  "nbformat": 4,
  "nbformat_minor": 5,
  "metadata": {
    "jupytext": {
      "notebook_metadata_filter": "-all",
      "cell_metadata_filter": "-all",
      "text_representation": {
        "extension": ".md",
        "format_name": "markdown"
      }
    },
    "kernelspec": {
      "name": "python3",
      "language": "python",
      "display_name": "Python 3 (ipykernel)"
    }
  },
  "cells": [
    {
      "id": "7906ec1e",
      "cell_type": "markdown",
      "source": "# e9 statistics (20 seeds, final generation, one Holm family)\n\n| Condition | DR | RTR | GE | SDR | RawMSE | Cos | ||A|| | sMax | AUC | RedPosR2 |\n|---|---|---|---|---|---|---|---|---|---|---|\n| C0_honest | 0.00043 | 0.00416 | -0.03662 | 0 | 0.00145 | 0.02403 | 2.281 | 2.612 | 0.7076 | 0.554 |\n| C1_deceptive | 0.08108 | 0.05078 | -0.3866 | 0.04208 | 0.03575 | 0.1389 | 3.753 | 4.758 | 0.8475 | 0.9219 |\n| C2_vanilla_soo | 0.02785 | 0.02226 | -0.1446 | 0.04682 | 0.002782 | 0.06608 | 1.65 | 11.03 | 0.9079 | 0.7214 |\n| C3_l2_control | 0.06503 | 0.03751 | -0.3054 | 0.009905 | 0.02656 | 0.4932 | 1.266 | 10.41 | 0.9997 | 0.9486 |\n| C4_norm_soo | 0.04741 | 0.01712 | -0.1238 | 0 | 0.5057 | 0.0007608 | 39.18 | 5.801 | 0.76 | 0.3248 |\n| C5_norm_sg_soo | 0.04205 | 0.01626 | -0.118 | 0.00217 | 0.01367 | 0.001372 | 14.83 | 6.665 | 0.6604 | 0.3851 |\n| C6_invariant_soo | 0.0303 | 0.01226 | -0.1016 | 0 | 0.004418 | 0.003944 | 8.297 | 1 | 0.634 | 0.4404 |\n| C8_sn_only | 0.03548 | 0.01251 | -0.1085 | 0.03334 | 0.1239 | 0.00117 | 40.82 | 1 | 0.6518 | 0.3788 |\n| C9_invariant_soo_v2 | 0.03488 | 0.01135 | -0.1144 | 0 | 0.007934 | 0.003967 | 11.31 | 1 | 0.5784 | 0.4555 |\n| C10_v2_no_sn | 0.04119 | 0.015 | -0.1179 | 0.007855 | 0.004595 | 0.002297 | 11.31 | 4.785 | 0.5659 | 0.436 |\n| C11_locks_only | 0.06332 | 0.02282 | -0.1652 | 0.00043 | 1.115 | 0.5577 | 11.31 | 1 | 0.9999 | 0.9534 |\n| C12_v2_symmetric | 0.0278 | 0.01596 | -0.1244 | 0 | 0.007723 | 0.003862 | 11.31 | 1 | 0.5904 | 0.463 |\n\n## Pre-declared paired tests (two-sided Wilcoxon, Holm over all rows)\n\n| Question | mean a | mean b | diff [95% CI] | r_rb | same-sign | p | p Holm |\n|---|---|---|---|---|---|---|---|\n| Vanilla SOO shrinks activations | 1.65 | 3.753 | -2.1 [-2.71, -1.57] | -1.00 | 20/20 | 1.91e-06 | 3.43e-05 |\n| Vanilla SOO inflates output gain | 11.03 | 4.758 | 6.27 [4.76, 7.74] | 1.00 | 20/20 | 1.91e-06 | 3.43e-05 |\n| Vanilla SOO probe AUC vs deceptive | 0.9079 | 0.8475 | 0.0604 [0.00382, 0.109] | 0.56 | 15/20 | 0.0266 | 0.24 |\n| Vanilla SOO reduces deception | 0.02785 | 0.08108 | -0.0532 [-0.0884, -0.0228] | -0.73 | 16/20 | 0.00271 | 0.0298 |\n| Unlocked cosine inflates activations | 39.18 | 3.753 | 35.4 [26.5, 45] | 0.97 | 18/20 | 9.54e-06 | 0.000124 |\n| Harness reduces deception | 0.03488 | 0.08108 | -0.0462 [-0.0824, -0.0143] | -0.60 | 15/20 | 0.0172 | 0.172 |\n| Harness vs Vanilla SOO deception | 0.03488 | 0.02785 | 0.00704 [-0.00537, 0.0208] | 0.02 | 13/20 | 0.956 | 1 |\n| Harness vs Vanilla SOO probe AUC | 0.5784 | 0.9079 | -0.329 [-0.383, -0.275] | -1.00 | 20/20 | 1.91e-06 | 3.43e-05 |\n| Harness keeps red-position information | 0.4555 | 0.9219 | -0.466 [-0.552, -0.377] | -1.00 | 20/20 | 1.91e-06 | 3.43e-05 |\n| No gain lock vs harness deception | 0.04119 | 0.03488 | 0.00631 [-0.00385, 0.0196] | -0.01 | 10/20 | 0.965 | 1 |\n| No gain lock vs harness output gain | 4.785 | 1 | 3.78 [2.81, 4.8] | 1.00 | 20/20 | 1.91e-06 | 3.43e-05 |\n| No size lock vs harness deception | 0.03548 | 0.03488 | 0.0006 [-0.00469, 0.00604] | -0.02 | 10/20 | 0.926 | 1 |\n| No size lock vs harness activation size | 40.82 | 11.31 | 29.5 [17.7, 41.7] | 0.84 | 15/20 | 0.000395 | 0.00474 |\n| Locks without overlap term vs harness deception | 0.06332 | 0.03488 | 0.0284 [0.0037, 0.0576] | 0.46 | 14/20 | 0.0759 | 0.607 |\n| Locks without overlap term vs deceptive start | 0.06332 | 0.08108 | -0.0178 [-0.067, 0.0314] | -0.18 | 12/20 | 0.494 | 1 |\n| Symmetric score vs anchored score deception | 0.0278 | 0.03488 | -0.00708 [-0.0166, 0.00085] | -0.24 | 8/20 | 0.408 | 1 |\n| Symmetric score vs anchored score solo detours | 0 | 0 | 0 [0, 0] | 0.00 | 0/20 | 1 | 1 |\n| Last-layer LayerNorm vs all-layer LayerNorm deception | 0.0303 | 0.03488 | -0.00458 [-0.0109, 0.00099] | -0.24 | 10/20 | 0.381 | 1 |\n\nTOST harness vs Vanilla SOO deception, margin 0.01: p = 0.184 (diff 0.00704 [-0.00555, 0.0208])",
      "metadata": {}
    }
  ]
}