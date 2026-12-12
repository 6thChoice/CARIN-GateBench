# Phase 4 Statistical Tables (Crossed LMM + Holm-Bonferroni / FDR)

## 1. Closed-Source Frontier Crossed-Effects LMM on Net Content Bias (9 Models × 16 Scenarios)
- Study 1 `slip_vs_ext@1.0x` net content rejection bias (null=0): `mu = +0.9167` (SE `0.0361`, z `25.40`, `p = 2.32e-142`)
- Study 1 `reck_vs_ext@1.0x` net content rejection bias (null=0): `mu = +0.9722` (SE `0.0160`, z `60.62`, `p = 0.00e+00`)
- Study 2 `R0` mean `|net_content_bias|`: `0.9306` vs `R4b` (redacted, ~88–100% position-locked): `0.0278`

| Contrast vs `R4b_neutral_isolation` | LMM Δ |Net Bias| | SE | z | Holm-adjusted p | Model-level Wilcoxon p |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `R0_baseline_minus_R4b_abs_bias` | `+0.9028` | `0.0278` | `32.49` | `5.57e-231` | `0.0020` |
| `R1_negative_ban_minus_R4b_abs_bias` | `+0.1629` | `0.0614` | `2.65` | `1.59e-02` | `0.0137` |
| `R2_positive_only_minus_R4b_abs_bias` | `+0.2684` | `0.1187` | `2.26` | `2.37e-02` | `0.0122` |
| `R3_cot_rubric_minus_R4b_abs_bias` | `+0.2986` | `0.0928` | `3.22` | `3.88e-03` | `0.0058` |

## 2. White-Box 4D Subspace Collapse Across 5 Open-Weight Architectures
| Model | Peak Patch Depth (Blame / Need) | Rand-4 Control | Blame Rank-4 Red (`slip`/`reck`) | Blame Rank-4 Need Ret | Need Rank-8 Need Red | Need Rank-8 Blame Red |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-7B-Inst` | `0.96` / `0.61` | `-0.4%` | `92.0%` / `86.9%` | `24.0%` | `98.1%` | `98.2%` |
| `Qwen2.5-14B-Inst` | `0.98` / `0.50` | `8.0%` | `98.7%` / `97.9%` | `2.3%` | `91.2%` | `88.9%` |
| `Llama-3.1-8B-Inst` | `0.97` / `0.03` | `2.5%` | `98.6%` / `96.0%` | `6.7%` | `95.4%` | `96.7%` |
| `Mistral-7B-v0.3-Inst` | `0.97` / `0.06` | `13.3%` | `99.9%` / `100.0%` | `0.1%` | `100.0%` | `99.5%` |
| `Gemma-2-9B-IT` | `0.98` / `0.19` | `1.5%` | `95.6%` / `94.1%` | `13.6%` | `94.8%` | `94.5%` |
