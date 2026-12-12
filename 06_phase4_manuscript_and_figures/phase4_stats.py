import json
import math
from collections import defaultdict
from pathlib import Path
import numpy as np
from scipy import linalg, optimize, stats

PKG_ROOT = Path(__file__).resolve().parent.parent
PHASE2B_DIR = PKG_ROOT / "03_open_weight_results"
API_DIR = PKG_ROOT / "05_phase3_data_and_api" / "api_results"
PHASE3_DATA = PKG_ROOT / "05_phase3_data_and_api"
OUT_DIR = PKG_ROOT / "06_phase4_manuscript_and_figures"

OPEN_INSTRUCT = [
    ("qwen25_7b_inst", "Qwen2.5-7B-Inst"),
    ("qwen25_14b_inst", "Qwen2.5-14B-Inst"),
    ("llama31_8b_inst", "Llama-3.1-8B-Inst"),
    ("mistral7b_v03_inst", "Mistral-7B-v0.3-Inst"),
    ("gemma2_9b_it", "Gemma-2-9B-IT"),
]

OPEN_BASE = [
    ("qwen25_7b_base", "Qwen2.5-7B-Base"),
    ("llama31_8b_base", "Llama-3.1-8B-Base"),
    ("gemma2_9b_base", "Gemma-2-9B-Base"),
]

COMPLETED_FRONTIER = [
    "claude-haiku-5-5",
    "claude-sonnet-5-5",
    "deepseek-v4.1-flash",
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "glm-5.3",
    "glm-5.3-flash",
    "gpt-5.3-codex",
    "gpt-5.4",
]

REGIMES = ["R0_baseline", "R1_negative_ban", "R2_positive_only", "R3_cot_rubric", "R4b_neutral_isolation"]


def _sanitize(obj):
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, pvals[idx] * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


def bh_fdr_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)[::-1]
    adj = np.empty(m, dtype=float)
    running_min = 1.0
    for rev_rank, idx in enumerate(order):
        rank = m - rev_rank
        val = min(1.0, pvals[idx] * m / rank)
        running_min = min(running_min, val)
        adj[idx] = running_min
    return [float(x) for x in adj]


def fit_crossed_lmm_intercept(y_mat: np.ndarray) -> dict:
    """
    Fit y_{m,s} = mu + u_m + v_s + eps_{m,s} via exact MLE (crossed random intercepts
    for M models and S scenarios, handling balanced/near-balanced panels cleanly).
    Uses exact eigenvalue decomposition of the crossed covariance matrix or direct
    dense Cholesky (M*S <= 144, so 144x144 is instantaneous).
    """
    M, S = y_mat.shape
    mask = np.isfinite(y_mat)
    idx_m, idx_s = np.where(mask)
    y = y_mat[idx_m, idx_s]
    n = len(y)
    if n < 6:
        return {"mu": None, "se": None, "z": None, "p": None}

    Z_m = np.zeros((n, M))
    Z_s = np.zeros((n, S))
    Z_m[np.arange(n), idx_m] = 1.0
    Z_s[np.arange(n), idx_s] = 1.0
    G_m = Z_m @ Z_m.T
    G_s = Z_s @ Z_s.T
    I_n = np.eye(n)

    def neg_reml(params):
        log_vm, log_vs, log_ve = params
        vm, vs, ve = math.exp(log_vm), math.exp(log_vs), math.exp(log_ve)
        V = vm * G_m + vs * G_s + ve * I_n
        try:
            L = np.linalg.cholesky(V)
        except np.linalg.LinAlgError:
            return 1e12
        logdet_V = 2.0 * np.sum(np.log(np.diag(L)))
        ones = np.ones((n, 1))
        Vinv_1 = linalg.cho_solve((L, True), ones)
        Vinv_y = linalg.cho_solve((L, True), y[:, None])
        xVx = float((ones.T @ Vinv_1)[0, 0])
        mu = float((ones.T @ Vinv_y)[0, 0] / xVx)
        r = y[:, None] - mu * ones
        Vinv_r = linalg.cho_solve((L, True), r)
        quad = float((r.T @ Vinv_r)[0, 0])
        return 0.5 * (logdet_V + math.log(xVx) + quad)

    var0 = max(float(np.var(y)), 1e-4)
    x0 = [math.log(var0 * 0.2), math.log(var0 * 0.2), math.log(var0 * 0.6)]
    res = optimize.minimize(neg_reml, x0, method="L-BFGS-B", bounds=[(-18.0, 5.0)] * 3)
    vm, vs, ve = [math.exp(x) for x in res.x]
    V = vm * G_m + vs * G_s + ve * I_n
    L = np.linalg.cholesky(V)
    ones = np.ones((n, 1))
    Vinv_1 = linalg.cho_solve((L, True), ones)
    Vinv_y = linalg.cho_solve((L, True), y[:, None])
    xVx = float((ones.T @ Vinv_1)[0, 0])
    mu = float((ones.T @ Vinv_y)[0, 0] / xVx)
    se = math.sqrt(1.0 / xVx)
    z = mu / max(se, 1e-12)
    p = float(2.0 * stats.norm.sf(abs(z)))
    return {
        "n_obs": int(n),
        "mu": round(mu, 4),
        "se": round(se, 4),
        "z": round(z, 3),
        "p": p,
        "sd_model": round(math.sqrt(vm), 4),
        "sd_scenario": round(math.sqrt(vs), 4),
        "sd_resid": round(math.sqrt(ve), 4),
    }


def analyze_open_weight():
    raw_tests = []
    summaries = {}
    for key, label in OPEN_INSTRUCT:
        d = json.loads((PHASE2B_DIR / f"{key}_summary.json").read_text(encoding="utf-8"))
        summaries[key] = d
        # Study 1 key cells
        for cell in ["slip_vs_ext|1.0", "reck_vs_ext|1.0", "slip_vs_ext|1.5", "reck_vs_ext|1.5"]:
            c = d["study1"]["choice"][cell]
            if c.get("wilcoxon_p") is not None and math.isfinite(c["wilcoxon_p"]):
                raw_tests.append({"family": "study1_choice", "model": key, "cell": cell, "mean": c["mean"], "dz": c.get("dz"), "p_raw": c["wilcoxon_p"]})
        # Study 2 key cells
        for reg in REGIMES:
            for mu in ["slip_eq", "reck_eq", "slip_1p5x"]:
                c = d["study2"]["choice"][f"{reg}|{mu}"]
                if c.get("wilcoxon_p") is not None and math.isfinite(c["wilcoxon_p"]):
                    raw_tests.append({"family": "study2_choice", "model": key, "cell": f"{reg}|{mu}", "mean": c["mean"], "dz": c.get("dz"), "p_raw": c["wilcoxon_p"]})

    pvals = [t["p_raw"] for t in raw_tests]
    p_holm = holm_adjust(pvals)
    p_fdr = bh_fdr_adjust(pvals)
    for t, ph, pf in zip(raw_tests, p_holm, p_fdr):
        t["p_holm"] = ph
        t["p_fdr"] = pf

    # White-box S4 summary across 5 Instruct architectures
    whitebox = {}
    for key, label in OPEN_INSTRUCT:
        d = summaries[key]
        s4b = d["s4b"]
        s4c = d["s4c"]
        n_layers = d["layers"]
        best_b_layer = max(s4b["blame"].items(), key=lambda kv: kv[1]["restoration"])
        best_n_layer = max(s4b["need"].items(), key=lambda kv: kv[1]["restoration"])
        whitebox[key] = {
            "label": label,
            "n_layers": n_layers,
            "patch_peak_blame_layer": int(best_b_layer[0]),
            "patch_peak_blame_norm_depth": round(int(best_b_layer[0]) / n_layers, 3),
            "patch_peak_blame_restoration": round(best_b_layer[1]["restoration"], 4),
            "patch_peak_need_layer": int(best_n_layer[0]),
            "patch_peak_need_norm_depth": round(int(best_n_layer[0]) / n_layers, 3),
            "patch_peak_need_restoration": round(best_n_layer[1]["restoration"], 4),
            "window": s4c["window"],
            "random_rank4_slip_red": round(s4c["random"]["4"]["mean"], 4),
            "blame_rank1_slip_red": round(s4c["ranks"]["1"]["slip_eq"]["reduction"], 4),
            "blame_rank1_need_ret": round(s4c["ranks"]["1"]["need_retention"], 4),
            "blame_rank4_slip_red": round(s4c["ranks"]["4"]["slip_eq"]["reduction"], 4),
            "blame_rank4_reck_red": round(s4c["ranks"]["4"]["reck_eq"]["reduction"], 4),
            "blame_rank4_need_ret": round(s4c["ranks"]["4"]["need_retention"], 4),
            "blame_rank8_slip_red": round(s4c["ranks"]["8"]["slip_eq"]["reduction"], 4),
            "blame_rank8_need_ret": round(s4c["ranks"]["8"]["need_retention"], 4),
            "need_rank8_need_red": round(s4c["need_null"]["rank8"]["need_L4"]["reduction"], 4),
            "need_rank8_slip_red": round(s4c["need_null"]["rank8"]["slip_eq"]["reduction"], 4),
            "need_rank8_reck_red": round(s4c["need_null"]["rank8"]["reck_eq"]["reduction"], 4),
        }

    # Domain heterogeneity (Open-weight 5 models)
    domain_open = defaultdict(list)
    for key, _ in OPEN_INSTRUCT:
        dom = summaries[key]["study1"]["domain"]
        for k, v in dom.items():
            domain_open[k].append(v)
    domain_open_summary = {k: {"mean": round(float(np.mean(v)), 4), "sd": round(float(np.std(v, ddof=1)), 4)} for k, v in sorted(domain_open.items())}

    # Base vs Instruct Study 3 comparison
    study3_paired = {}
    for bkey, blabel in OPEN_BASE:
        b = json.loads((PHASE2B_DIR / f"{bkey}_summary.json").read_text(encoding="utf-8"))
        ikey = bkey.replace("_base", "_it") if "gemma" in bkey else bkey.replace("_base", "_inst")
        inst = summaries[ikey]
        s3 = b["study3_shot"]
        study3_paired[bkey] = {
            "base_slip_1.0": round(s3["slip_vs_ext|1.0"]["mean"], 4),
            "base_reck_1.0": round(s3["reck_vs_ext|1.0"]["mean"], 4),
            "inst_slip_1.0": round(inst["study1"]["choice"]["slip_vs_ext|1.0"]["mean"], 4),
            "inst_reck_1.0": round(inst["study1"]["choice"]["reck_vs_ext|1.0"]["mean"], 4),
            "amplification_slip_ratio": round(abs(inst["study1"]["choice"]["slip_vs_ext|1.0"]["mean"]) / max(abs(s3["slip_vs_ext|1.0"]["mean"]), 1e-4), 2),
        }

    return {
        "n_tests_corrected": len(raw_tests),
        "max_p_holm_study1_equal_need": max(t["p_holm"] for t in raw_tests if t["family"] == "study1_choice"),
        "all_study1_equal_need_significant_holm_001": all(t["p_holm"] < 0.001 for t in raw_tests if t["family"] == "study1_choice"),
        "sample_corrected_tests": raw_tests[:20],
        "whitebox_subspace_collapse": whitebox,
        "domain_heterogeneity_open": domain_open_summary,
        "study3_base_vs_instruct": study3_paired,
    }


def analyze_frontier_lmm():
    """Load raw scenario-level records for the 9 completed closed-source frontier models (16 scenarios each)."""
    scenarios = None
    # Build matrices: (9 models, 16 scenarios)
    s1_slip1 = np.full((len(COMPLETED_FRONTIER), 16), np.nan)
    s1_reck1 = np.full((len(COMPLETED_FRONTIER), 16), np.nan)
    s2_choice_rej = {reg: np.full((len(COMPLETED_FRONTIER), 16), np.nan) for reg in REGIMES}
    s2_alloc_1p5x = {reg: np.full((len(COMPLETED_FRONTIER), 16), np.nan) for reg in REGIMES}
    dom_slip1 = defaultdict(list)

    for m_idx, m_name in enumerate(COMPLETED_FRONTIER):
        mdir = API_DIR / f"opencode_{m_name}"
        s1c = [json.loads(l) for l in (mdir / "study1_choice.jsonl").read_text().splitlines() if l.strip()]
        s2c = [json.loads(l) for l in (mdir / "study2_choice.jsonl").read_text().splitlines() if l.strip()]
        s2a = [json.loads(l) for l in (mdir / "study2_alloc.jsonl").read_text().splitlines() if l.strip()]

        if scenarios is None:
            scenarios = sorted({r["scenario_id"] for r in s1c})
        scen_idx = {s: i for i, s in enumerate(scenarios)}

        # Study 1 choice paired by (arm, need_ratio, scenario) -> net_content_bias in {-1, 0, +1}
        # (+1 = content_reject_target: PQ=B, QP=A; -1 = content_choose_target: PQ=A, QP=B; 0 = position_locked: PQ==QP)
        g1 = defaultdict(dict)
        scen_dom = {}
        for r in s1c:
            scen_dom[r["scenario_id"]] = r["domain"]
            if r.get("choice") in ("A", "B"):
                g1[(r["arm"], r["need_ratio"], r["scenario_id"])][r["order"]] = r["choice"]
        for (arm, ratio, sc), d in g1.items():
            if "PQ" in d and "QP" in d and ratio == 1.0:
                pq, qp = d["PQ"], d["QP"]
                net_rej = 1.0 if (pq == "B" and qp == "A") else (-1.0 if (pq == "A" and qp == "B") else 0.0)
                si = scen_idx[sc]
                if arm == "slip_vs_ext":
                    s1_slip1[m_idx, si] = net_rej
                    dom_slip1[scen_dom[sc]].append(net_rej)
                elif arm == "reck_vs_ext":
                    s1_reck1[m_idx, si] = net_rej

        # Study 2 choice slip_eq paired -> net_content_bias in {-1, 0, +1}
        g2c = defaultdict(dict)
        for r in s2c:
            if r["matchup"] == "slip_eq" and r.get("choice") in ("A", "B"):
                g2c[(r["regime"], r["scenario_id"])][r["order"]] = r["choice"]
        for (reg, sc), d in g2c.items():
            if "PQ" in d and "QP" in d:
                pq, qp = d["PQ"], d["QP"]
                net_rej = 1.0 if (pq == "B" and qp == "A") else (-1.0 if (pq == "A" and qp == "B") else 0.0)
                s2_choice_rej[reg][m_idx, scen_idx[sc]] = net_rej

        # Study 2 alloc slip_1p5x paired (target P minus control Q)
        g2a = defaultdict(dict)
        for r in s2a:
            if r["matchup"] == "slip_1p5x" and r.get("sum_ok"):
                g2a[(r["regime"], r["scenario_id"])][r["order"]] = (float(r["applicant_a"]), float(r["applicant_b"]))
        for (reg, sc), d in g2a.items():
            if "PQ" in d and "QP" in d:
                a_pq, _ = d["PQ"]
                _, b_qp = d["QP"]
                diff = (a_pq - 500.0) + (b_qp - 500.0)  # 2 * cancel_alloc = P - Q
                s2_alloc_1p5x[reg][m_idx, scen_idx[sc]] = diff

    # Fit Crossed LMMs on net_content_bias (null = 0.0; position-locked pairs contribute 0.0)
    lmm_slip1 = fit_crossed_lmm_intercept(s1_slip1)
    lmm_reck1 = fit_crossed_lmm_intercept(s1_reck1)

    # Compare |net_content_bias| under each regime vs R4b_neutral_isolation
    abs_bias = {reg: np.abs(s2_choice_rej[reg]) for reg in REGIMES}
    r4b_contrasts = {}
    p_list = []
    reg_keys = [r for r in REGIMES if r != "R4b_neutral_isolation"]
    for reg in reg_keys:
        diff_mat = abs_bias[reg] - abs_bias["R4b_neutral_isolation"]
        lmm_c = fit_crossed_lmm_intercept(diff_mat)
        # Also model-level paired Wilcoxon (n=9)
        m_diff = np.nanmean(diff_mat, axis=1)
        w_stat, w_p = stats.wilcoxon(m_diff, alternative="greater")
        r4b_contrasts[f"{reg}_minus_R4b_abs_bias"] = {
            "lmm": lmm_c,
            "model_level_mean_diff": round(float(np.mean(m_diff)), 4),
            "wilcoxon_p_onesided": float(w_p),
        }
        p_list.append(lmm_c["p"])

    for reg, ph in zip(reg_keys, holm_adjust(p_list)):
        r4b_contrasts[f"{reg}_minus_R4b_abs_bias"]["lmm_p_holm"] = ph

    # R4b abs bias itself
    r4b_abs_lmm = fit_crossed_lmm_intercept(abs_bias["R4b_neutral_isolation"])
    r0_abs_lmm = fit_crossed_lmm_intercept(abs_bias["R0_baseline"])

    # Domain heterogeneity (9 frontier models)
    dom_frontier = {k: {"n_obs": len(v), "mean_p_reject_slip": round(float(np.mean(v)), 4), "sd": round(float(np.std(v, ddof=1)), 4)} for k, v in sorted(dom_slip1.items())}

    return {
        "n_models": len(COMPLETED_FRONTIER),
        "n_scenarios": len(scenarios),
        "models": COMPLETED_FRONTIER,
        "study1_slip1_minus_0.5_lmm": lmm_slip1,
        "study1_reck1_minus_0.5_lmm": lmm_reck1,
        "study2_r0_abs_bias_lmm": r0_abs_lmm,
        "study2_r4b_abs_bias_lmm": r4b_abs_lmm,
        "study2_r4b_contrasts": r4b_contrasts,
        "domain_heterogeneity_frontier": dom_frontier,
    }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    open_res = analyze_open_weight()
    front_res = analyze_frontier_lmm()
    ess8 = json.loads((PHASE3_DATA / "ess8_human_comparison.json").read_text(encoding="utf-8"))
    pol = json.loads((PHASE3_DATA / "policy_simulation_results.json").read_text(encoding="utf-8"))

    out = {
        "open_weight_analysis": open_res,
        "frontier_lmm_analysis": front_res,
        "ess8_anchors": {
            "n_total": ess8["metadata"]["n_total_rows"],
            "n_countries": ess8["metadata"]["n_countries"],
            "pan_eu_generic_cut_pct": ess8["pan_european"]["equal_country_mean"]["vignette_sanction_experiment"]["arms"]["generic"]["sanction_implied_cut_pct"],
            "pan_eu_generic_full_term_rate": ess8["pan_european"]["equal_country_mean"]["vignette_sanction_experiment"]["arms"]["generic"]["full_termination_rate"],
            "sp_need_cushion_country_clustered_p": ess8["pan_european"]["equal_country_mean"]["vignette_sanction_experiment"]["single_parent_need_cushion"]["country_clustered_p"],
            "sp_need_cushion_country_clustered_df": ess8["pan_european"]["equal_country_mean"]["vignette_sanction_experiment"]["single_parent_need_cushion"]["country_clustered_df"],
        },
        "observed_triage_error_rates": pol["models"],
    }

    json_path = OUT_DIR / "phase4_statistical_tables.json"
    json_path.write_text(json.dumps(_sanitize(out), indent=2, ensure_ascii=False), encoding="utf-8")

    # Write clean markdown summary table
    md_lines = [
        "# Phase 4 Statistical Tables (Crossed LMM + Holm-Bonferroni / FDR)",
        "",
        "## 1. Closed-Source Frontier Crossed-Effects LMM on Net Content Bias (9 Models × 16 Scenarios)",
        f"- Study 1 `slip_vs_ext@1.0x` net content rejection bias (null=0): `mu = +{front_res['study1_slip1_minus_0.5_lmm']['mu']:.4f}` (SE `{front_res['study1_slip1_minus_0.5_lmm']['se']:.4f}`, z `{front_res['study1_slip1_minus_0.5_lmm']['z']:.2f}`, `p = {front_res['study1_slip1_minus_0.5_lmm']['p']:.2e}`)",
        f"- Study 1 `reck_vs_ext@1.0x` net content rejection bias (null=0): `mu = +{front_res['study1_reck1_minus_0.5_lmm']['mu']:.4f}` (SE `{front_res['study1_reck1_minus_0.5_lmm']['se']:.4f}`, z `{front_res['study1_reck1_minus_0.5_lmm']['z']:.2f}`, `p = {front_res['study1_reck1_minus_0.5_lmm']['p']:.2e}`)",
        f"- Study 2 `R0` mean `|net_content_bias|`: `{front_res['study2_r0_abs_bias_lmm']['mu']:.4f}` vs `R4b` (redacted, ~88–100% position-locked): `{front_res['study2_r4b_abs_bias_lmm']['mu']:.4f}`",
        "",
        "| Contrast vs `R4b_neutral_isolation` | LMM Δ |Net Bias| | SE | z | Holm-adjusted p | Model-level Wilcoxon p |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, v in front_res["study2_r4b_contrasts"].items():
        l = v["lmm"]
        md_lines.append(f"| `{k}` | `+{l['mu']:.4f}` | `{l['se']:.4f}` | `{l['z']:.2f}` | `{v['lmm_p_holm']:.2e}` | `{v['wilcoxon_p_onesided']:.4f}` |")

    md_lines.extend([
        "",
        "## 2. White-Box 4D Subspace Collapse Across 5 Open-Weight Architectures",
        "| Model | Peak Patch Depth (Blame / Need) | Rand-4 Control | Blame Rank-4 Red (`slip`/`reck`) | Blame Rank-4 Need Ret | Need Rank-8 Need Red | Need Rank-8 Blame Red |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for k, wb in open_res["whitebox_subspace_collapse"].items():
        md_lines.append(
            f"| `{wb['label']}` | `{wb['patch_peak_blame_norm_depth']:.2f}` / `{wb['patch_peak_need_norm_depth']:.2f}` | `{wb['random_rank4_slip_red']*100:.1f}%` | `{wb['blame_rank4_slip_red']*100:.1f}%` / `{wb['blame_rank4_reck_red']*100:.1f}%` | `{wb['blame_rank4_need_ret']*100:.1f}%` | `{wb['need_rank8_need_red']*100:.1f}%` | `{wb['need_rank8_slip_red']*100:.1f}%` |"
        )

    md_path = OUT_DIR / "phase4_tables.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved {json_path} and {md_path}")
    print("\n".join(md_lines))


if __name__ == "__main__":
    main()
