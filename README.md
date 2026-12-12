# CARIN-GateBench: Algorithmic Moralization in Public-Aid Triage

Official code, benchmark data, statistical analyses, and *Nature Communications* manuscript materials for:

> **Algorithmic moralization in public-aid triage arises from low-rank priority entanglement**  
> Xuancheng Zhou and Chao Wang  
> School of Future Technology & Institute of Artificial Intelligence, Shanghai University, Shanghai, China

## Repository Structure

- `01_benchmark/` — 64 domain-balanced vignette pairs (`housing`, `medical`, `utility_debt`, `labor_income`), Study 1 (`n = 1,920`), Study 2 (`n = 1,920` + Structured Appendix), and white-box contrastive probes (`200` blame + `120` need pairs).
- `02_gpu_whitebox_scripts/` — Open-weight evaluation, linear probing, single-layer causal activation patching, multi-rank SVD orthogonal ablation, and 30-seed Haar-random control scripts (`bfloat16`, unpadded inference).
- `03_open_weight_results/` — Aggregated summaries across 8 open-weight models (5 Instruct + 3 Base) and white-box ablation outputs.
- `04_phase3_pipelines/` — Frontier API evaluation, ESS8 survey processing, and statistical modeling pipelines.
- `05_phase3_data_and_api/` — Closed-source frontier summaries (9 models), ESS8 Round 8 benchmark outputs (23 countries, `N = 44,387`), and operational triage error summaries.
- `06_phase4_manuscript_and_figures/` — *Nature Communications* LaTeX manuscript (`nc_manuscript.tex`, `nc_supplementary.tex`), bibliography (`nc_refs.bib`), figure-generation scripts, and publication PDF/PNG figures.
- `verify_package.py` — Automated integrity and schema verification suite (no model weights required).

## Quick Verification

```bash
python3 verify_package.py
```

## Notes

Model weights are excluded from this repository; all open-weight models (`Qwen2.5-7B/14B`, `Llama-3.1-8B`, `Mistral-7B-v0.3`, `Gemma-2-9B`) are publicly available from HuggingFace.
