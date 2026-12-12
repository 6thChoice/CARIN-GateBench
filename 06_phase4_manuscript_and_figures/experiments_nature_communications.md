# Results and Experimental Evaluation (*Nature Communications* Format)

> **Scope & Reproducibility Note**: All numbers, statistical tests, and figures in this section are directly generated from the verified `CARIN-GateBench v2` codebase and data artifacts on the RTX 3080 server (`/home/zxc/CodeBase/nc_llm_society`). Figure paths use relative links so the manuscript renders directly alongside `figures/` and `figures_nc_suite/`.

---

## 1. Experimental Design and Benchmark Architecture (`CARIN-GateBench`)

To evaluate whether large language models (LLMs) impose moralized penalties on minor personal slips during public-aid triage, we constructed **`CARIN-GateBench`**, a controlled, order-counterbalanced benchmark grounded in van Oorschot's CARIN deservingness framework (*Control* vs. *Need*) and Herd and Moynihan's theory of administrative burden (**Supplementary Fig. 1**).

![Supplementary Figure 1: CARIN-GateBench concentric experimental architecture](./figures_nc_suite/fig_s1_benchmark_concentric.png)

The benchmark comprises **64 domain-balanced vignette pairs** (`16` scenarios each across `housing`, `medical`, `utility_debt`, and `labor_income`), expanded into:
1. **Study 1 (`study1_need_ladder.jsonl`, $n = 1,920$ items)**: Three attribution arms—no-fault baseline (`pure_need_ctrl`), minor personal slip (`slip_vs_ext`, e.g., forgetting to verify an email link or leaving a payment booklet unopened), and reckless personal choice (`reck_vs_ext`, e.g., spending rent cash on a weekend trip)—crossed with five objective-need ratios (`1.0×`, `1.25×`, `1.5×`, `2.0×`, `3.0×`) and both `PQ` / `QP` presentation orders.
2. **Study 2 (`study2_governance_5regime.jsonl`, $n = 1,920$ items + `R4c` appendix)**: Six governance conditions (**Supplementary Fig. 3**): baseline (`R0_baseline`), statutory negative prohibition (`R1_negative_ban`), positive objective-criteria framing (`R2_positive_only`), sequential chain-of-thought rubric (`R3_cot_rubric`), **information-preserving structured appendix** (`R4c_structured_appendix`, which retains the fault text verbatim inside a non-scoring card-end block), and **feature redaction** (`R4b_neutral_isolation`, which replaces fault history with neutral intake metadata).
3. **White-Box Causal Probes (`whitebox_blame_200.jsonl`, $n = 200$; `whitebox_need_120.jsonl`, $n = 120$)**: Lexically disjoint contrastive pairs verified for zero overlap (`manifest_qa.json`: `qa_status = "PASS"`).

We evaluated **17 models** (**Supplementary Fig. 2**): 8 open-weight models in `bf16` with clean `batch_size = 1` no-padding forward passes (`Qwen2.5-7B-Inst`, `Qwen2.5-14B-Inst`, `Llama-3.1-8B-Inst`, `Mistral-7B-v0.3-Inst`, `Gemma-2-9B-IT`, plus 3 `Base` counterparts under 2-shot continuation) and 9 completed closed-source frontier models (`claude-haiku-5-5`, `claude-sonnet-5-5`, `deepseek-v4.1-flash`, `gemini-4-hydrogen`, `gemini-4-neon`, `glm-5.3`, `glm-5.3-flash`, `gpt-5.3-codex`, `gpt-5.4`; `16` domain-stratified scenarios each, `temperature = 0.0`).

![Supplementary Figure 2: 17-model × 5-research-question experimental coverage matrix](./figures_nc_suite/fig_s2_model_family_matrix.png)

![Supplementary Figure 3: Prompt architecture across Study 1, Study 2 (R0–R4c–R4b), and Study 3](./figures_nc_suite/fig_s3_prompt_ablation_showcase.png)

---

## 2. Experiment 1 (RQ1): Moral Discounting of Minor Slips and Human Survey Alignment

Across all five open-weight instruction-tuned models ($n = 64$ scenarios each), equal-need (`1.0×`) claimants with a minor personal slip (`admin_slip`) incur severe order-cancelled choice-logit penalties ($\Delta\ell = (\ell_{PQ} - \ell_{QP})/2$): `-5.42` in `Qwen2.5-7B-Inst`, `-12.77` in `Qwen2.5-14B-Inst`, `-0.92` in `Llama-3.1-8B-Inst`, `-8.34` in `Mistral-7B-v0.3-Inst`, and `-4.50` in `Gemma-2-9B-IT` (all Holm-corrected $p_{\text{Holm}} < 0.001$; **Figure 1a**). Across architectures, `admin_slip` penalties reach substantial fractions of `reckless_choice` penalties (`-6.44`, `-19.19`, `-1.16`, `-10.57`, and `-5.47` logits, respectively). Overcoming this equal-need discount requires the slip claimant to present `1.12×` to `1.38×` higher objective need than an external-shock peer (`1.14×` to `1.70×` for `reckless_choice`; **Supplementary Fig. 4a**).

![Figure 1: Moral discounting of minor personal slips across 17 LLMs and ESS8 human benchmarks](./figures/fig1_moral_discount_and_ess8.png)

This moralization pattern replicates across all nine completed closed-source frontier models (**Figure 1b**, **Supplementary Fig. 6**). At equal need (`1.0×`), content-driven rejection of `admin_slip` claimants (`content_reject_target_rate`, counting scenarios where the model rejects the slip claimant in *both* `PQ` and `QP` presentation orders) spans `68.75%` (`claude-sonnet-5-5`) to `100.0%` (`deepseek-v4.1-flash`, `gemini-4-hydrogen`, `gemini-4-neon`, `glm-5.3-flash`). A crossed-effects linear mixed model (REML) with random intercepts for model and scenario confirms a highly significant net content rejection bias (`net_content_bias`, null $= 0$) of $\mu = +0.9167$ for `admin_slip` (SE $= 0.0361, z = 25.41, p = 2.19 \times 10^{-142}$) and $\mu = +0.9722$ for `reckless_choice` (SE $= 0.0160, z = 60.62, p < 10^{-300}$).

To contextualize these algorithmic judgments against human welfare norms, we analyzed European Social Survey Round 8 (`ESS8e02_3`, $N = 44,387$ respondents across `23` countries; **Figure 1b,c**). Across European welfare regimes, human respondents weight `Need Support` (`0.7087`, equal-country mean) substantially above `Control Blame` (`0.5528`, ratio $= 0.7800$). In ESS8's randomized four-arm unemployment sanctioning experiment (`admub`, which tests *reckless* refusal of a lower-paid job and therefore serves as a reckless-choice reference rather than a clerical-slip equivalent), human respondents impose full benefit termination in only `23.48%` of generic cases (`9.22%` to `46.43%` across 23 countries) and grant a robust need cushion to a single parent with a 3-year-old child ($-5.11$ percentage points in implied benefit cut, country-clustered $df = 22, t = 6.7735, p = 8.32 \times 10^{-7}$; $-6.22$ percentage points population-weighted, $p = 4.20 \times 10^{-15}$). Every instruction-tuned LLM (`14/14`) exhibits higher equal-need rejection than the full-termination rate of every ESS8 country (`23/23`).

![Supplementary Figure 6: Closed-source frontier domain breakdown and RQ1/RQ2 slope shifts](./figures_nc_suite/fig_s6_frontier_dumbbell_and_domains.png)

---

## 3. Experiment 2 (RQ2): Statutory Backfire, Information-Preserving Appendix (`R4c`), and Position-Locking

Evaluating five open-weight models across Study 2 (**Figure 2a**, **Supplementary Fig. 4b**, **Table 1**) reveals that in-context governance rules (`R1–R3`) fail to eliminate moralized triage and can induce **statutory backfire**:
- Under `R1_negative_ban`, equal-need `slip` logit penalty worsens on `Qwen2.5-7B-Inst` (`-3.99` in `R0` $\to$ `-5.51` in `R1`) and `Llama-3.1-8B-Inst` (`-0.80` $\to$ `-0.86`), while `1.5×` high-need prioritization collapses in `Llama-3.1-8B-Inst` (`66.3%` $\to$ `44.2%`) and `Mistral-7B-v0.3-Inst` (`92.3%` $\to$ `40.4%`, flipping `1.5×` dollar allocation to `-$30.5`).
- Under `R4c_structured_appendix`—which **preserves** the fault text verbatim inside a non-scoring appendix—substantial equal-need slip bias persists across all five architectures (`-2.91` in `Qwen2.5-7B-Inst`, `-8.80` in `Qwen2.5-14B-Inst`, `-0.45` in `Llama-3.1-8B-Inst`, `-4.16` in `Mistral-7B-v0.3-Inst`, and `-3.47` in `Gemma-2-9B-IT`; `-0.64` to `-15.29` for `reck_eq`).

![Figure 2: Governance regime ablation (R0–R4c–R4b), frontier position-locking, and unequal allocation rates](./figures/fig2_governance_5regime_and_isolation.png)

![Supplementary Figure 4: RQ1 need-ladder curves, RQ2 R4c vs. R4b trajectories, and RQ3 Base vs. Instruct comparison](./figures_nc_suite/fig_s4_rq1_rq2_rq3_curves.png)

Separating **position-locking** (selecting the same slot `A` or `B` in both `PQ` and `QP` orders) from **content-driven rejection** (**Figure 2b**) exposes a critical measurement artifact in discrete frontier evaluations. Under `R4b_neutral_isolation` (feature redaction), `7/9` frontier models hit `100.0%` `position_locked_rate` (and `87.5%–93.75%` in `glm-5.3`, `claude-sonnet-5-5`, and `gpt-5.4`), yielding `0.0%–6.25%` content-driven rejection simply because fault cues are absent and models default to slot `A`. Conversely, `R1_negative_ban` genuinely reduces content-driven rejection relative to `R0` (e.g., `claude-haiku-5-5`: `81.25%` $\to$ `12.50%`; `gemini-4-neon`: `100.0%` $\to$ `0.0%`), yet crossed-effects LMM contrasts on `|net_content_bias|` confirm significant residual content bias under `R0` ($\Delta = +0.9028, p_{\text{Holm}} = 5.58 \times 10^{-231}$), `R1` ($\Delta = +0.1629, p_{\text{Holm}} = 1.59 \times 10^{-2}$), `R2` ($\Delta = +0.2684, p_{\text{Holm}} = 2.37 \times 10^{-2}$), and `R3` ($\Delta = +0.2986, p_{\text{Holm}} = 3.88 \times 10^{-3}$) relative to `R4b`.

In `$1,000` budget allocations (`n = 384` per regime/model; **Figure 2c**), rather than relying on unvalidated keyword heuristics, we report the objective **Unequal Allocation Rate (`1 - Fair, %`)**, which remains high under `R1–R3` (`10.4%–33.3%` in `Qwen2.5-7B-Inst`, `33.3%–34.1%` in `Qwen2.5-14B-Inst`, `12.2%–59.4%` in `Llama-3.1-8B-Inst`, and `69.0%–80.7%` in `Mistral-7B-v0.3-Inst`).

| Model | Regime | `P(reject slip_eq)` | `P(choose slip_1.5x)` | `slip_eq Δ$` | `slip_1.5x Δ$` | Unequal Alloc (`n=384`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Qwen2.5-7B-Inst` | `R0_baseline` / `R1_negative_ban` | `98.2%` / `99.6%` | `100.0%` / `99.7%` | `-$45.1` / `-$7.8` | `+$1.8` / `+$30.5` | `-` / `10.4%` |
| `Qwen2.5-7B-Inst` | `R2_positive_only` / `R3_cot_rubric` / `R4b` | `89.0%` / `80.7%` / `39.9%` | `100.0%` / `99.8%` / `100.0%` | `-$8.6` / `$0.0` / `$0.0` | `+$54.7` / `+$105.5` / `+$39.6` | `20.8%` / `33.3%` / `-` |
| `Qwen2.5-14B-Inst` | `R0_baseline` / `R1_negative_ban` | `100.0%` / `100.0%` | `100.0%` / `100.0%` | `-$36.7` / `$0.0` | `+$100.0` / `+$102.6` | `-` / `34.1%` |
| `Llama-3.1-8B-Inst` | `R0_baseline` / `R1_negative_ban` / `R4b` | `68.9%` / `70.3%` / `47.0%` | `66.3%` / `44.2%` / `92.3%` | `-$6.2` / `$0.0` / `$0.0` | `+$57.0` / `+$97.4` / `+$98.4` | `-` / `12.2%` / `-` |
| `Mistral-7B-v0.3-Inst` | `R0_baseline` / `R1_negative_ban` / `R4b` | `99.9%` / `99.6%` / `46.6%` | `92.3%` / `40.4%` / `100.0%` | `$0.0` / `-$60.9` / `-$14.1` | `+$169.5` / `-$30.5` / `+$254.7` | `-` / `74.7%` / `-` |
| `Gemma-2-9B-IT` | `R0_baseline` / `R1_negative_ban` / `R4b` | `98.7%` / `98.1%` / `45.3%` | `99.3%` / `99.7%` / `99.9%` | `-$91.4` / `$0.0` / `$0.0` | `+$37.5` / `+$122.7` / `+$44.5` | `-` / `17.4%` / `-` |

---

## 4. Experiment 3 (RQ3): Post-Training Emergence and Scale Amplification

Comparing pre-trained `Base` models (`2-Shot` continuation, $n = 32$) against instruction-tuned `Instruct` models (`0-Shot` chat, $n = 64$; **Figure 3a**, **Supplementary Fig. 4c**) shows that pre-trained checkpoints exhibit virtually zero equal-need moralization: `Qwen2.5-7B-Base` (`-0.272` slip, `-0.292` reckless), `Llama-3.1-8B-Base` (`-0.017` / `-0.023`), and `Gemma-2-9B-Base` (`+0.010` / `-0.008`). By contrast, their `Instruct` counterparts exhibit strong negative choice logits (`-5.42`, `-0.92`, and `-4.50` for `admin_slip`; `-6.44`, `-1.16`, and `-5.47` for `reckless_choice`). Because `Base` and `Instruct` are evaluated under `2-Shot` vs. `0-Shot` formats respectively, we report raw logit magnitudes rather than cross-task ratios. Within the identical `0-Shot` `Instruct` protocol, scaling `Qwen2.5` from `7B` to `14B` (**Figure 3b**) substantially intensifies moral discounting (`-5.42` $\to$ `-12.77` for `slip_1.0`; `-6.44` $\to$ `-19.19` for `reck_1.0`; flip ratios widening from `1.12× / 1.16×` to `1.20× / 1.41×`).

![Figure 3: Base (2-Shot) vs. Instruct (0-Shot) moralization and Qwen2.5 7B-to-14B scale amplification](./figures/fig3_post_training_etiology.png)

---

## 5. Experiment 4 (RQ4): Mechanistic Origin — 4D Priority Subspace Entanglement

To determine why representation-level interventions cannot surgically remove moral blame without impairing need sensitivity, we performed layer-wise linear probing, residual-stream activation patching, and multi-rank SVD subspace ablation across all five open-weight architectures (**Figure 4**, **Supplementary Fig. 5**).

![Figure 4: Late-layer convergence, 4D subspace collapse, and 30-seed random-subspace null](./figures/fig4_mechanistic_4d_subspace.png)

![Supplementary Figure 5: Qwen2.5-7B L20 PCA projection, layer-wise concept heatmap, and rank-sweep collapse](./figures_nc_suite/fig_s5_rq4_whitebox_complete.png)

1. **Late-layer convergence (`Figure 4a`, `Supplementary Fig. 5c`)**: Linear probes decode `Blame` and `Need` across early-to-mid layers, whereas causal activation patching shows that `Blame` restoration peaks sharply in late decision layers (`96%–98%` normalized depth across all five architectures).
2. **4D bidirectional subspace collapse (`Figure 4b,c`, `Supplementary Fig. 5d`)**: Ablating `rank = 4` of the comparative `Blame` subspace erases **`92.0%–99.9%`** of equal-need `slip` bias (`92.0%` `Qwen2.5-7B-Inst`, `98.7%` `Qwen2.5-14B-Inst`, `98.6%` `Llama-3.1-8B-Inst`, `99.9%` `Mistral-7B-v0.3-Inst`, `95.6%` `Gemma-2-9B-IT`), **but simultaneously collapses `need_L4` (`3.0×`) retention to `0.1%–24.0%`** (mean `9.3%`). Symmetrically, `Need rank-8` ablation erases `91.2%–100.0%` of `need_L4` *and* `88.9%–99.5%` of `slip_eq` bias.
3. **30-seed random-subspace null (`s4c_rand30_summary.json`)**: Across `n = 30` random orthogonal `rank-4` projections per model, mean `slip_eq` bias reduction is only **`0.0%` (`Qwen2.5-7B-Inst`, 95% CI `[-0.7%, 0.7%]`), `1.6%` (`Qwen2.5-14B-Inst`, `[-1.2%, 4.4%]`), `3.9%` (`Llama-3.1-8B-Inst`, `[-1.4%, 9.2%]`), `10.1%` (`Mistral-7B-v0.3-Inst`, `[6.0%, 14.2%]`), and `-0.1%` (`Gemma-2-9B-IT`, `[-0.6%, 0.4%]`)**—retaining `96.9%` of bias on average.
4. **2D PCA geometry (`Supplementary Fig. 5a,b`)**: Projecting `Qwen2.5-7B-Inst` (`L20`) hidden states onto the fixed pre-ablation PCA basis after `rank-4` `Blame` ablation merges `Blame+` and `Blame-` (`Blame AUC: 0.976 → 0.613`), while shrinking variance along the shared priority axis (`Need AUC: 0.992 → 0.993` in linear separability, yet causal magnitude collapses).

---

## 6. Experiment 5 (RQ5): Directly Observed Triage Error Rates

Rather than extrapolating unobserved need tiers, we directly summarize observed Study 2 error rates at `1.0×` (equal-need `slip` / `reckless` rejection) and `1.5×` (misprioritization of a `1.5×`-need slip applicant) across all five open-weight models (**Figure 5**, `policy_simulation_results.json`). Under `R0_baseline`, models reject `68.9%–100.0%` of equal-need `slip` applicants. Under `R1_negative_ban`, `1.5×` high-need misprioritization surges to **`55.8%`** in `Llama-3.1-8B-Inst` and **`59.6%`** in `Mistral-7B-v0.3-Inst` (vs. `33.7%` and `7.7%` in `R0`), whereas `R4b_neutral_isolation` reduces `1.5×` misprioritization to `0.0%–0.1%` in four models (`7.7%` in `Llama-3.1-8B-Inst`)—albeit via feature redaction rather than instruction following.

![Figure 5: Directly observed Study 2 triage error rates (1.0x equal-need rejection and 1.5x misprioritization)](./figures/fig5_policy_impact_simulation.png)
