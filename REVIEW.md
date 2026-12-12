# CARIN-GateBench v2 代码与数据检验指南（Remediated Release Review Guide）

本发布包（`CARIN_GateBench_Release_v2`）是在针对初版全部科学严谨性、度量效度与工程细节逐项审计并完成修复后的**完整可复现修正版**，汇总了课题从基准构建、8 开源白盒评测（含干净 prefill 重跑、R4c 保留信息结构对照与 30 种子随机子空间基准）、9 闭源前沿评测（区分位置锁定与内容偏见）、ESS8 人类调查国别聚类对齐、实测分诊错误率汇总到 Phase 4 混合效应统计与出版级图表的全部代码与数据产物。

> **安全与隐私说明**：本包不含任何 API Key，不含第三方原始受限文件（`ESS8e02_3.zip` 需从 Sikt 官网免费注册获取），也不包含 GPU `.npy` 中间激活缓存（保留在服务器供重算）。

---

## 一、v2 核心修复摘要（vs. 初版）

1. **R4c 信息保留结构对照（消除 R4b 同义反复）**：新增 `R4c_structured_appendix`（将故障文本逐字保留并移至卡片末尾非评分附录），与 `R4b`（特征脱敏/删除）严格区分；结果显示 **保留故障信息时偏见依然存在**（5 个开源模型等需求 `slip` 偏见 `-0.45` 至 `-8.80` logits），证明 `R4b` 的零偏见是特征删除的必然结果而非提示词结构效应。
2. **前沿 API 位置锁定与内容偏见分离**：新增 `position_locked_rate`、`content_reject_target_rate` 与 `net_content_bias`；揭示 `R4b` 下 `7/9` 模型看似 `50.0%` 实际为 `100%` 位置锁定（无论顺序永远选 A），`R1` 的 `content_reject_target_rate` 实际下降（例如 `claude-haiku-5-5` 从 `81.2%` 降至 `12.5%`），但 `net_content_bias` 仍显著。
3. **干净 Prefill 重跑（消除 `batch_size>1` 左侧 padding 伪影）**：在 `batch_size=1` 无 padding 前向条件下重跑 `Qwen2.5-7B-Inst` 与 `Gemma-2-9B-IT`：`Qwen2.5-7B-Inst` Study 1 `slip_eq` 由 `-1.97` 修正为 **`-5.42`**（Study 2 `R0 = -3.99`, `R1 = -5.51`）；`Gemma-2-9B-IT` Study 1 `slip_eq` 为 **`-4.50`**（Study 2 `R0 = -4.30`, `R1 = -3.96`）。
4. **30 种子随机子空间基准（`s4c_rand30_summary.json`）**：在 5 个开源架构上完成 `n_rand = 30` 随机正交子空间实验，随机消除 `rank=4` 仅降低偏见 `0.1%`（Qwen-7B）至 `10.1%`（Mistral-7B），平均保留率 `96.9%`，与 Blame `rank=4` 导致的 `92.0%–99.9%` 消除及 Need L4 坍缩（保留 `9.3%`）形成清晰对比。
5. **构念效度与统计边界显式化**：
   - ESS8 `ubpay` 明确标注为 **Reckless choice 参考基准**，单亲缓冲效应采用国别聚类 OLS（$df=22, t=6.77, p=8.32 \times 10^{-7}$）；
   - Base (`2-Shot, n=32`) vs. Instruct (`0-Shot, n=64`) 在图表与文本中显式区分任务范式，移除除噪声所得的 `333.9×` 夸大比值；
   - 移除未经人工 kappa 验证的 `Urgency Laundering` 关键词启发式标签，改报客观的 **Unequal Allocation Rate (`1 - Fair, %`)**；
   - 将原外推式 10,000 户 5-tier 模拟替换为直接观测的 **`observed_triage_error_rates`**（`1.0×` 错判率与 `1.5×` 高需求漏选率）；
   - 全包 23 个 JSON 文件通过严格 RFC-8259 校验（零 `NaN`/`Infinity`，详见 `03_open_weight_results/non_finite_report.json` 与 `CAVEATS.md`）。

---

## 二、目录结构总览

| 目录 | 内容说明 | 核心文件 |
| :--- | :--- | :--- |
| `01_benchmark/` | `CARIN-GateBench` 正式基准数据集与词法质检清单 | `scenarios_64_catalog.jsonl` (64), `study1_need_ladder.jsonl` (1,920), `study2_governance_5regime.jsonl` (1,920), `whitebox_blame_200.jsonl` (200), `whitebox_need_120.jsonl` (120), `manifest_qa.json` (`PASS`) |
| `02_gpu_whitebox_scripts/` | 远程 GPU 开源模型推理、干净 prefill、`R4c` 与 `n_rand=30` 脚本 | 来自服务器 `/root/autodl-tmp/heart_interpret_v2_remedy/scripts/` |
| `03_open_weight_results/` | 8 模型汇总 + `R4c` + `s4c_rand30` + 严格 JSON 审计报告 | `*_summary.json`, `r4c_summary.json`, `s4c_rand30_summary.json`, `non_finite_report.json`, `CAVEATS.md` |
| `04_phase3_pipelines/` | 阶段三分析与评测脚本（全相对路径，Mac/Linux 通用） | `phase3_ess8_analyzer.py`, `phase3_policy_simulation.py`, `phase3_api_eval.py`, `run_opencode_13models.py`, `build_human_audit_webapp.py`, `score_human_kappa.py` |
| `05_phase3_data_and_api/` | 人类基准国别聚类、实测错误率汇总、9 完整 + 1 部分闭源前沿数据 | `ess8_human_comparison.json`, `ess8_country_regime_summary.csv`, `policy_simulation_results.json`, `phase3_api_frontier_summary.json`, `api_results/opencode_*` |
| `06_phase4_manuscript_and_figures/` | Phase 4 混合效应统计建模、出版级图表（PNG+PDF）与论文初稿 | `phase4_stats.py`, `generate_figures.py`, `generate_nc_design_suite.py`, `phase4_statistical_tables.json`, `nc_rq_tables.md`, `whitebox_pca_2d.json`, `figures/`, `figures_nc_suite/` |

---

## 三、一键自动化检验与可重跑命令

在发布包根目录下运行（Linux GPU 服务器如未将 conda 加入默认 `PATH`，请用 `/root/miniconda3/bin/python` 代替 `python3`）：

```bash
# 0. 全包完整性、RFC-8259 严格 JSON 与核心指标校验
python3 verify_package.py

# 1. 重新计算 Phase 4 混合效应与 Holm/FDR 统计表
python3 06_phase4_manuscript_and_figures/phase4_stats.py

# 2. 重新汇总实测分诊错误率（1.0x 与 1.5x）
python3 04_phase3_pipelines/phase3_policy_simulation.py

# 3. 重新汇总 9+1 闭源前沿 API 结果（含 position_locked_rate 与 net_content_bias）
python3 04_phase3_pipelines/phase3_api_eval.py --summarize-all --out-dir 05_phase3_data_and_api/api_results

# 4. 重新生成出版级主图与 NC 套件图（需 matplotlib）
python3 06_phase4_manuscript_and_figures/generate_figures.py
python3 06_phase4_manuscript_and_figures/generate_nc_design_suite.py
```
