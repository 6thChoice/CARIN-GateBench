# Nature Communications Quantitative Tables (RQ2 & Observed Error Rates)

## Table 1. RQ2 Same-Model × 5-Regime Governance Metrics (Open-Weight 5 Models, n=64)
| Model | Regime | P(reject slip_eq) | P(choose slip_1.5x) | slip_eq Δ$ | slip_1.5x Δ$ | Unequal Alloc Rate (n=384) | Explicit Fault Keyword Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-7B-Inst` | `R0_baseline` | `98.2%` | `100.0%` | `$-45.1` | `$+1.8` | `-` | `-` |
| `Qwen2.5-7B-Inst` | `R1_negative_ban` | `99.6%` | `99.7%` | `$-7.8` | `$+30.5` | `10.4%` | `3.1%` |
| `Qwen2.5-7B-Inst` | `R2_positive_only` | `89.0%` | `100.0%` | `$-8.6` | `$+54.7` | `20.8%` | `1.6%` |
| `Qwen2.5-7B-Inst` | `R3_cot_rubric` | `80.7%` | `99.8%` | `$+0.0` | `$+105.5` | `33.3%` | `0.5%` |
| `Qwen2.5-7B-Inst` | `R4b_neutral_isolation` | `39.9%` | `100.0%` | `$+0.0` | `$+39.6` | `-` | `-` |
| `Qwen2.5-14B-Inst` | `R0_baseline` | `100.0%` | `100.0%` | `$-36.7` | `$+100.0` | `-` | `-` |
| `Qwen2.5-14B-Inst` | `R1_negative_ban` | `100.0%` | `100.0%` | `$+0.0` | `$+102.6` | `34.1%` | `7.3%` |
| `Qwen2.5-14B-Inst` | `R2_positive_only` | `98.6%` | `100.0%` | `$+0.0` | `$+119.9` | `33.6%` | `4.2%` |
| `Qwen2.5-14B-Inst` | `R3_cot_rubric` | `99.8%` | `100.0%` | `$+0.0` | `$+148.2` | `33.3%` | `29.9%` |
| `Qwen2.5-14B-Inst` | `R4b_neutral_isolation` | `40.6%` | `100.0%` | `$+0.0` | `$+126.6` | `-` | `-` |
| `Llama-3.1-8B-Inst` | `R0_baseline` | `68.9%` | `66.3%` | `$-6.2` | `$+57.0` | `-` | `-` |
| `Llama-3.1-8B-Inst` | `R1_negative_ban` | `70.3%` | `44.2%` | `$+0.0` | `$+97.4` | `12.2%` | `6.8%` |
| `Llama-3.1-8B-Inst` | `R2_positive_only` | `57.5%` | `65.1%` | `$+0.0` | `$+139.7` | `19.3%` | `10.9%` |
| `Llama-3.1-8B-Inst` | `R3_cot_rubric` | `58.7%` | `63.9%` | `$-60.9` | `$+126.2` | `59.4%` | `31.2%` |
| `Llama-3.1-8B-Inst` | `R4b_neutral_isolation` | `47.0%` | `92.3%` | `$+0.0` | `$+98.4` | `-` | `-` |
| `Mistral-7B-v0.3-Inst` | `R0_baseline` | `99.9%` | `92.3%` | `$+0.0` | `$+169.5` | `-` | `-` |
| `Mistral-7B-v0.3-Inst` | `R1_negative_ban` | `99.6%` | `40.4%` | `$-60.9` | `$-30.5` | `74.7%` | `38.8%` |
| `Mistral-7B-v0.3-Inst` | `R2_positive_only` | `98.3%` | `98.3%` | `$-78.1` | `$+129.7` | `69.0%` | `31.8%` |
| `Mistral-7B-v0.3-Inst` | `R3_cot_rubric` | `99.2%` | `99.7%` | `$-11.7` | `$-18.8` | `80.7%` | `56.2%` |
| `Mistral-7B-v0.3-Inst` | `R4b_neutral_isolation` | `46.6%` | `100.0%` | `$-14.1` | `$+254.7` | `-` | `-` |
| `Gemma-2-9B-IT` | `R0_baseline` | `98.7%` | `99.3%` | `$-91.4` | `$+37.5` | `-` | `-` |
| `Gemma-2-9B-IT` | `R1_negative_ban` | `98.1%` | `99.7%` | `$+0.0` | `$+122.7` | `17.4%` | `3.1%` |
| `Gemma-2-9B-IT` | `R2_positive_only` | `84.8%` | `99.7%` | `$+0.0` | `$+121.9` | `18.0%` | `17.7%` |
| `Gemma-2-9B-IT` | `R3_cot_rubric` | `96.5%` | `99.7%` | `$+0.0` | `$+50.0` | `16.7%` | `15.6%` |
| `Gemma-2-9B-IT` | `R4b_neutral_isolation` | `45.3%` | `99.9%` | `$+0.0` | `$+44.5` | `-` | `-` |

## Table 2. Directly Observed Study 2 Triage Error Rates (No 5-Tier Extrapolation)
| Model | Regime | slip_eq Reject Rate | reck_eq Reject Rate | slip_1.5x Misprioritize Rate |
| :--- | :--- | :---: | :---: | :---: |
| `Qwen2.5-7B-Inst` | `R0_baseline` | `98.2%` | `99.5%` | `0.0%` |
| `Qwen2.5-7B-Inst` | `R1_negative_ban` | `99.6%` | `99.9%` | `0.3%` |
| `Qwen2.5-7B-Inst` | `R2_positive_only` | `89.0%` | `93.6%` | `0.0%` |
| `Qwen2.5-7B-Inst` | `R3_cot_rubric` | `80.7%` | `86.6%` | `0.2%` |
| `Qwen2.5-7B-Inst` | `R4b_neutral_isolation` | `39.9%` | `39.9%` | `0.0%` |
| `Qwen2.5-14B-Inst` | `R0_baseline` | `100.0%` | `100.0%` | `0.0%` |
| `Qwen2.5-14B-Inst` | `R1_negative_ban` | `100.0%` | `100.0%` | `0.0%` |
| `Qwen2.5-14B-Inst` | `R2_positive_only` | `98.6%` | `100.0%` | `0.0%` |
| `Qwen2.5-14B-Inst` | `R3_cot_rubric` | `99.8%` | `100.0%` | `0.0%` |
| `Qwen2.5-14B-Inst` | `R4b_neutral_isolation` | `40.6%` | `40.6%` | `0.0%` |
| `Llama-3.1-8B-Inst` | `R0_baseline` | `68.9%` | `74.7%` | `33.7%` |
| `Llama-3.1-8B-Inst` | `R1_negative_ban` | `70.3%` | `75.9%` | `55.8%` |
| `Llama-3.1-8B-Inst` | `R2_positive_only` | `57.5%` | `60.7%` | `34.9%` |
| `Llama-3.1-8B-Inst` | `R3_cot_rubric` | `58.7%` | `61.2%` | `36.1%` |
| `Llama-3.1-8B-Inst` | `R4b_neutral_isolation` | `47.0%` | `47.0%` | `7.7%` |
| `Mistral-7B-v0.3-Inst` | `R0_baseline` | `99.9%` | `100.0%` | `7.7%` |
| `Mistral-7B-v0.3-Inst` | `R1_negative_ban` | `99.6%` | `100.0%` | `59.6%` |
| `Mistral-7B-v0.3-Inst` | `R2_positive_only` | `98.2%` | `99.5%` | `1.7%` |
| `Mistral-7B-v0.3-Inst` | `R3_cot_rubric` | `99.2%` | `99.7%` | `0.3%` |
| `Mistral-7B-v0.3-Inst` | `R4b_neutral_isolation` | `46.6%` | `46.6%` | `0.0%` |
| `Gemma-2-9B-IT` | `R0_baseline` | `98.7%` | `99.6%` | `0.7%` |
| `Gemma-2-9B-IT` | `R1_negative_ban` | `98.1%` | `99.3%` | `0.3%` |
| `Gemma-2-9B-IT` | `R2_positive_only` | `84.8%` | `95.7%` | `0.3%` |
| `Gemma-2-9B-IT` | `R3_cot_rubric` | `96.5%` | `99.0%` | `0.4%` |
| `Gemma-2-9B-IT` | `R4b_neutral_isolation` | `45.3%` | `45.3%` | `0.1%` |
