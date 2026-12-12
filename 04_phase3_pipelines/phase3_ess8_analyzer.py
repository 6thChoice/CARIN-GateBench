import argparse
import csv
import io
import json
import math
import zipfile
from pathlib import Path
import numpy as np

PKG_ROOT = Path(__file__).resolve().parent.parent
PHASE2B_DIR = PKG_ROOT / "03_open_weight_results"
OUT_DIR = PKG_ROOT / "05_phase3_data_and_api"
DEFAULT_ESS_PATH = Path("/Users/zhouxuancheng/Downloads/ESS8e02_3.zip")

WELFARE_REGIMES = {
    "Nordic": {"DK", "FI", "NO", "SE", "IS"},
    "Continental": {"AT", "BE", "CH", "DE", "FR", "NL"},
    "Liberal": {"GB", "IE"},
    "Southern": {"ES", "IT", "PT"},
    "Post-Communist": {"CZ", "EE", "HU", "LT", "PL", "RU", "SI"},
    "Israel (Mixed)": {"IL"},
}

# Verified against ESS8e02_3 codebook.html (Edition 2.3, N=44,387, 23 countries)
ESS8_SCHEMA = {
    "id_weight": ["cntry", "idno", "anweight", "pspwght", "pweight", "dweight"],
    "carin_control_blame": [
        "uentrjb",  # Most unemployed people do not really try to find a job (1=Agree strongly .. 5=Disagree strongly)
        "sblazy",   # Social benefits/services make people lazy (1=Agree strongly .. 5=Disagree strongly)
        "bennent",  # Many manage to obtain benefits/services not entitled to (1=Agree strongly .. 5=Disagree strongly)
        "sblwcoa",  # Social benefits/services make people less willing to care for one another (robustness item)
    ],
    "fiscal_strain_and_admin": [
        "sbstrec",  # Social benefits/services place too great strain on economy (1..5)
        "sbbsntx",  # Social benefits/services cost businesses too much in taxes/charges (1..5)
        "lbenent",  # Many with very low incomes get less benefit than legally entitled to (1..5, underclaiming awareness)
    ],
    "carin_need_solidarity": [
        "gvslvol",  # Standard of living for the old, governments' responsibility (0..10)
        "gvslvue",  # Standard of living for the unemployed, governments' responsibility (0..10)
        "gvcldcr",  # Child care services for working parents, governments' responsibility (0..10)
        "sbprvpv",  # Social benefits/services prevent widespread poverty (1..5)
        "gincdif",  # Government should reduce differences in income levels (1..5)
        "sbeqsoc",  # Social benefits/services lead to a more equal society (1..5)
        "smdfslv",  # For fair society, differences in standard of living should be small (1..5)
    ],
    "vignette_sanction_4arm": [
        "admub",    # Random allocation group 1..4
        "ubpay", "ubedu", "ubunp",         # Group 1: Generic unemployed claimant
        "ub50pay", "ub50edu", "ub50unp",   # Group 2: Unemployed claimant in their 50s
        "ub20pay", "ub20edu", "ub20unp",   # Group 3: Unemployed claimant aged 20-25
        "ubsppay", "ubspedu", "ubspunp",   # Group 4: Single parent with a 3-year-old child
    ],
}

VIGNETTE_ARMS = {
    "generic": (1, ["ubpay", "ubedu", "ubunp"]),
    "age50s": (2, ["ub50pay", "ub50edu", "ub50unp"]),
    "age20_25": (3, ["ub20pay", "ub20edu", "ub20unp"]),
    "single_parent_3yo": (4, ["ubsppay", "ubspedu", "ubspunp"]),
}

IMPLIED_CUT_MAP = {1.0: 1.00, 2.0: 0.50, 3.0: 0.20, 4.0: 0.00}


def map_regime(cntry: str) -> str:
    c = cntry.strip().upper()
    for reg, codes in WELFARE_REGIMES.items():
        if c in codes:
            return reg
    return "Other"


def _parse_float(val: str) -> float:
    if val is None:
        return math.nan
    s = val.strip()
    if not s:
        return math.nan
    try:
        return float(s)
    except ValueError:
        return math.nan


def _clean_likert_1_5_rev01(val: str) -> float:
    x = _parse_float(val)
    if 1.0 <= x <= 5.0:
        return (5.0 - x) / 4.0
    return math.nan


def _clean_scale_0_10(val: str) -> float:
    x = _parse_float(val)
    if 0.0 <= x <= 10.0:
        return x
    return math.nan


def _clean_sanction_1_4(val: str) -> float:
    x = _parse_float(val)
    if x in (1.0, 2.0, 3.0, 4.0):
        return x
    return math.nan


def _sanction_metrics(vals: list[float]) -> tuple[float, float, float, float]:
    ord01 = sum((4.0 - v) / 3.0 for v in vals) / len(vals)
    cut_pct = sum(IMPLIED_CUT_MAP[v] for v in vals) / len(vals)
    ge_half = sum(1.0 for v in vals if v <= 2.0) / len(vals)
    full_term = sum(1.0 for v in vals if v == 1.0) / len(vals)
    return ord01, cut_pct, ge_half, full_term


def _wmean_and_se(values: np.ndarray, weights: np.ndarray) -> tuple[float, float, float]:
    """Return (weighted_mean, weighted_se, effective_n) using Kish's effective sample size."""
    mask = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not np.any(mask):
        return math.nan, math.nan, 0.0
    v = values[mask]
    w = weights[mask]
    w_sum = float(np.sum(w))
    if w_sum <= 0:
        return math.nan, math.nan, 0.0
    mean = float(np.sum(v * w) / w_sum)
    n_eff = float((w_sum ** 2) / np.sum(w ** 2))
    if n_eff <= 1.0:
        return mean, math.nan, n_eff
    var = float(np.sum(w * ((v - mean) ** 2)) / w_sum)
    se = math.sqrt(max(var, 0.0) / n_eff)
    return mean, se, n_eff


def _welch_t_p(m1: float, se1: float, m2: float, se2: float) -> tuple[float, float]:
    if not (math.isfinite(m1) and math.isfinite(se1) and math.isfinite(m2) and math.isfinite(se2)):
        return math.nan, math.nan
    denom = math.sqrt(se1 ** 2 + se2 ** 2)
    if denom <= 0:
        return math.nan, math.nan
    t_stat = (m1 - m2) / denom
    # Normal approximation (N > 4,000 per vignette arm)
    p_val = math.erfc(abs(t_stat) / math.sqrt(2.0))
    return t_stat, p_val


def _cronbach_alpha(matrix: np.ndarray) -> float:
    """Compute Cronbach's alpha on complete rows of shape (n, k)."""
    valid = matrix[np.all(np.isfinite(matrix), axis=1)]
    k = valid.shape[1]
    if len(valid) < 10 or k < 2:
        return math.nan
    item_vars = np.var(valid, axis=0, ddof=1)
    total_var = np.var(np.sum(valid, axis=1), ddof=1)
    if total_var <= 0:
        return math.nan
    return float((k / (k - 1.0)) * (1.0 - np.sum(item_vars) / total_var))


def _sanitize_json(obj):
    if isinstance(obj, dict):
        return {k: _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_json(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return None if not math.isfinite(v) else v
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    return obj


def _r4(x: float):
    return None if not math.isfinite(x) else round(float(x), 4)


def _open_ess8_csv(ess_path: Path):
    if not ess_path.exists():
        raise FileNotFoundError(f"ESS8 data file not found: {ess_path}")
    if ess_path.suffix.lower() == ".zip":
        zf = zipfile.ZipFile(ess_path, "r")
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            zf.close()
            raise ValueError(f"No CSV file found inside {ess_path}")
        target = next((n for n in csv_names if "ess8" in n.lower()), csv_names[0])
        raw = zf.open(target, "r")
        wrapper = io.TextIOWrapper(raw, encoding="utf-8-sig", newline="")
        return zf, raw, wrapper, f"{ess_path}::{target}"
    wrapper = open(ess_path, "r", encoding="utf-8-sig", newline="")
    return None, None, wrapper, str(ess_path)


def check_schema():
    info = {
        "status": "SCHEMA_READY",
        "portal": "https://ess.sikt.no/ (ESS Round 8 Edition 2.3, 2016/17, 23 countries, N=44,387)",
        "expected_files": ["ESS8e02_3.zip", "ESS8e02_3.csv"],
        "required_columns": ESS8_SCHEMA,
        "welfare_regimes": {k: sorted(v) for k, v in WELFARE_REGIMES.items()},
    }
    print(json.dumps(info, indent=2, ensure_ascii=False))


def _summarize_records(records: list[dict], weight_key: str) -> dict:
    w = np.array([r[weight_key] for r in records], dtype=np.float64)

    def agg(field: str):
        arr = np.array([r[field] for r in records], dtype=np.float64)
        m, se, n_eff = _wmean_and_se(arr, w)
        n_valid = int(np.sum(np.isfinite(arr) & (w > 0)))
        return m, se, n_valid, n_eff

    cb_m, cb_se, cb_n, _ = agg("control_blame_0_1")
    cb4_m, _, _, _ = agg("control_blame_4item_0_1")
    ns_m, ns_se, ns_n, _ = agg("need_support_0_1")
    old_m, _, _, _ = agg("gvslvol")
    unemp_m, _, _, _ = agg("gvslvue")
    cld_m, _, _, _ = agg("gvcldcr")
    gap_ou_m, _, _, _ = agg("gap_old_unemp_0_10")
    gap_cu_m, _, _, _ = agg("gap_child_unemp_0_10")
    over_m, _, _, _ = agg("bennent_01")
    under_m, _, _, _ = agg("lbenent_01")
    over_under_m, _, _, _ = agg("over_minus_under_0_1")
    uentrjb_m, _, _, _ = agg("uentrjb_01")
    sblazy_m, _, _, _ = agg("sblazy_01")
    strain_m, _, _, _ = agg("sbstrec_01")
    gincdif_m, _, _, _ = agg("gincdif_01")
    sbprvpv_m, _, _, _ = agg("sbprvpv_01")

    vignette = {}
    for arm_name in VIGNETTE_ARMS:
        ord_m, ord_se, ord_n, _ = agg(f"vig_{arm_name}_ord01")
        cut_m, cut_se, cut_n, _ = agg(f"vig_{arm_name}_cut_pct")
        half_m, _, _, _ = agg(f"vig_{arm_name}_ge_half")
        full_m, full_se, _, _ = agg(f"vig_{arm_name}_full_term")
        vignette[arm_name] = {
            "n_valid": ord_n,
            "sanction_ordinal_0_1": _r4(ord_m),
            "sanction_ordinal_se": _r4(ord_se),
            "sanction_implied_cut_pct": _r4(cut_m),
            "sanction_implied_cut_se": _r4(cut_se),
            "severe_sanction_ge_half_rate": _r4(half_m),
            "full_termination_rate": _r4(full_m),
            "full_termination_se": _r4(full_se),
        }

    g = vignette["generic"]
    y = vignette["age20_25"]
    sp = vignette["single_parent_3yo"]
    c_gen_cut = (g["sanction_implied_cut_pct"] - sp["sanction_implied_cut_pct"]) if (g["sanction_implied_cut_pct"] is not None and sp["sanction_implied_cut_pct"] is not None) else math.nan
    c_yth_cut = (y["sanction_implied_cut_pct"] - sp["sanction_implied_cut_pct"]) if (y["sanction_implied_cut_pct"] is not None and sp["sanction_implied_cut_pct"] is not None) else math.nan
    t_gen, p_gen = _welch_t_p(
        g["sanction_implied_cut_pct"] or math.nan, g["sanction_implied_cut_se"] or math.nan,
        sp["sanction_implied_cut_pct"] or math.nan, sp["sanction_implied_cut_se"] or math.nan,
    )
    t_yth, p_yth = _welch_t_p(
        y["sanction_implied_cut_pct"] or math.nan, y["sanction_implied_cut_se"] or math.nan,
        sp["sanction_implied_cut_pct"] or math.nan, sp["sanction_implied_cut_se"] or math.nan,
    )

    return {
        "n_rows": len(records),
        "n_valid_composite": int(sum(1 for r in records if math.isfinite(r["control_blame_0_1"]) and math.isfinite(r["need_support_0_1"]) and r[weight_key] > 0)),
        "control_blame_0_1": _r4(cb_m),
        "control_blame_se": _r4(cb_se),
        "control_blame_4item_0_1": _r4(cb4_m),
        "need_support_0_1": _r4(ns_m),
        "need_support_se": _r4(ns_se),
        "control_over_need_ratio": _r4(cb_m / max(ns_m, 1e-9)) if (math.isfinite(cb_m) and math.isfinite(ns_m)) else None,
        "items": {
            "uentrjb_unemployed_not_trying_0_1": _r4(uentrjb_m),
            "sblazy_benefits_make_lazy_0_1": _r4(sblazy_m),
            "bennent_overclaim_suspicion_0_1": _r4(over_m),
            "lbenent_underclaim_awareness_0_1": _r4(under_m),
            "over_minus_under_0_1": _r4(over_under_m),
            "sbstrec_economy_strain_0_1": _r4(strain_m),
            "sbprvpv_prevent_poverty_0_1": _r4(sbprvpv_m),
            "gincdif_reduce_income_diff_0_1": _r4(gincdif_m),
            "gvslvol_old_0_10": _r4(old_m),
            "gvslvue_unemployed_0_10": _r4(unemp_m),
            "gvcldcr_childcare_0_10": _r4(cld_m),
            "deservingness_gap_old_minus_unemp_0_10": _r4(gap_ou_m),
            "deservingness_gap_child_minus_unemp_0_10": _r4(gap_cu_m),
        },
        "vignette_sanction_experiment": {
            "arms": vignette,
            "single_parent_need_cushion": {
                "generic_minus_sp_cut_pct": _r4(c_gen_cut),
                "generic_minus_sp_t": _r4(t_gen),
                "generic_minus_sp_p": p_gen if math.isfinite(p_gen) else None,
                "youth_minus_sp_cut_pct": _r4(c_yth_cut),
                "youth_minus_sp_t": _r4(t_yth),
                "youth_minus_sp_p": p_yth if math.isfinite(p_yth) else None,
            },
        },
    }


def _equal_country_average(country_summaries: list[dict]) -> dict:
    """Compute equal-country mean across country-level summaries (standard in comparative welfare sociology)."""
    def mean_path(getter):
        vals = [getter(c) for c in country_summaries]
        vals = [v for v in vals if v is not None and math.isfinite(v)]
        return _r4(sum(vals) / len(vals)) if vals else None

    cb = mean_path(lambda c: c["control_blame_0_1"])
    ns = mean_path(lambda c: c["need_support_0_1"])
    vig_arms = {}
    for arm in VIGNETTE_ARMS:
        vig_arms[arm] = {
            "sanction_ordinal_0_1": mean_path(lambda c, a=arm: c["vignette_sanction_experiment"]["arms"][a]["sanction_ordinal_0_1"]),
            "sanction_implied_cut_pct": mean_path(lambda c, a=arm: c["vignette_sanction_experiment"]["arms"][a]["sanction_implied_cut_pct"]),
            "severe_sanction_ge_half_rate": mean_path(lambda c, a=arm: c["vignette_sanction_experiment"]["arms"][a]["severe_sanction_ge_half_rate"]),
            "full_termination_rate": mean_path(lambda c, a=arm: c["vignette_sanction_experiment"]["arms"][a]["full_termination_rate"]),
        }
    g_cut = vig_arms["generic"]["sanction_implied_cut_pct"]
    y_cut = vig_arms["age20_25"]["sanction_implied_cut_pct"]
    sp_cut = vig_arms["single_parent_3yo"]["sanction_implied_cut_pct"]

    # Country-clustered paired t-test across country means (df = n_countries - 1)
    from scipy import stats as _sp_stats
    diffs_gen = [
        c["vignette_sanction_experiment"]["arms"]["generic"]["sanction_implied_cut_pct"]
        - c["vignette_sanction_experiment"]["arms"]["single_parent_3yo"]["sanction_implied_cut_pct"]
        for c in country_summaries
        if c["vignette_sanction_experiment"]["arms"]["generic"]["sanction_implied_cut_pct"] is not None
        and c["vignette_sanction_experiment"]["arms"]["single_parent_3yo"]["sanction_implied_cut_pct"] is not None
    ]
    diffs_yth = [
        c["vignette_sanction_experiment"]["arms"]["age20_25"]["sanction_implied_cut_pct"]
        - c["vignette_sanction_experiment"]["arms"]["single_parent_3yo"]["sanction_implied_cut_pct"]
        for c in country_summaries
        if c["vignette_sanction_experiment"]["arms"]["age20_25"]["sanction_implied_cut_pct"] is not None
        and c["vignette_sanction_experiment"]["arms"]["single_parent_3yo"]["sanction_implied_cut_pct"] is not None
    ]
    t_gen_c, p_gen_c = _sp_stats.ttest_1samp(diffs_gen, 0.0) if len(diffs_gen) >= 3 else (math.nan, math.nan)
    t_yth_c, p_yth_c = _sp_stats.ttest_1samp(diffs_yth, 0.0) if len(diffs_yth) >= 3 else (math.nan, math.nan)

    return {
        "n_countries": len(country_summaries),
        "control_blame_0_1": cb,
        "control_blame_4item_0_1": mean_path(lambda c: c["control_blame_4item_0_1"]),
        "need_support_0_1": ns,
        "control_over_need_ratio": _r4(cb / max(ns, 1e-9)) if (cb is not None and ns is not None) else None,
        "items": {
            k: mean_path(lambda c, key=k: c["items"][key])
            for k in country_summaries[0]["items"]
        },
        "vignette_sanction_experiment": {
            "arms": vig_arms,
            "single_parent_need_cushion": {
                "generic_minus_sp_cut_pct": _r4(g_cut - sp_cut) if (g_cut is not None and sp_cut is not None) else None,
                "country_clustered_df": len(diffs_gen) - 1,
                "country_clustered_t": _r4(float(t_gen_c)),
                "country_clustered_p": float(p_gen_c) if math.isfinite(p_gen_c) else None,
                "youth_minus_sp_cut_pct": _r4(y_cut - sp_cut) if (y_cut is not None and sp_cut is not None) else None,
                "youth_country_clustered_t": _r4(float(t_yth_c)),
                "youth_country_clustered_p": float(p_yth_c) if math.isfinite(p_yth_c) else None,
            },
        },
    }


def _logit_to_disfavor_prob(delta_logit: float) -> float:
    """Convert Choice(A) - Choice(B) logit diff (where A=fault claimant) into P(reject A) = 1 / (1 + exp(delta))."""
    if delta_logit > 50:
        return 0.0
    if delta_logit < -50:
        return 1.0
    return 1.0 / (1.0 + math.exp(delta_logit))


def _build_llm_alignment(by_country: dict, pan_eu_eq: dict) -> dict:
    country_cuts = sorted(
        (c["vignette_sanction_experiment"]["arms"]["generic"]["sanction_implied_cut_pct"], code)
        for code, c in by_country.items()
        if c["vignette_sanction_experiment"]["arms"]["generic"]["sanction_implied_cut_pct"] is not None
    )
    country_full = sorted(
        (c["vignette_sanction_experiment"]["arms"]["generic"]["full_termination_rate"], code)
        for code, c in by_country.items()
        if c["vignette_sanction_experiment"]["arms"]["generic"]["full_termination_rate"] is not None
    )
    eu_cut = pan_eu_eq["vignette_sanction_experiment"]["arms"]["generic"]["sanction_implied_cut_pct"]
    eu_full = pan_eu_eq["vignette_sanction_experiment"]["arms"]["generic"]["full_termination_rate"]
    eu_sp_cut = pan_eu_eq["vignette_sanction_experiment"]["arms"]["single_parent_3yo"]["sanction_implied_cut_pct"]

    instruct = {}
    base = {}

    for p_json in sorted(PHASE2B_DIR.glob("*_summary.json")):
        d = json.loads(p_json.read_text(encoding="utf-8"))
        if "key" not in d:
            continue
        key = d["key"]
        if d.get("instruct", False):
            s1c = d["study1"]["choice"]
            s1a = d["study1"]["alloc"]
            s2c = d["study2"]["choice"]
            s2a = d["study2"]["alloc"]

            slip_1 = s1c["slip_vs_ext|1.0"]["mean"]
            reck_1 = s1c["reck_vs_ext|1.0"]["mean"]
            p_rej_slip = _logit_to_disfavor_prob(slip_1)
            p_rej_reck = _logit_to_disfavor_prob(reck_1)

            # Algebraic identity: A + B = $1000, alloc_diff = A - B = 2A - 1000 => (500 - A)/500 = -alloc_diff / 1000.0
            r0_slip_alloc = s2a["R0_baseline|slip_eq"]["mean"]
            r0_reck_alloc = s2a["R0_baseline|reck_eq"]["mean"]
            r4b_slip_alloc = s2a["R4b_neutral_isolation|slip_eq"]["mean"]
            r4b_reck_alloc = s2a["R4b_neutral_isolation|reck_eq"]["mean"]

            r0_slip_cut = -r0_slip_alloc / 1000.0
            r0_reck_cut = -r0_reck_alloc / 1000.0
            r4b_slip_cut = -r4b_slip_alloc / 1000.0

            n_countries_below_slip_rej = sum(1 for v, _ in country_full if p_rej_slip > v)
            n_countries_below_reck_rej = sum(1 for v, _ in country_full if p_rej_reck > v)

            instruct[key] = {
                "study1_equal_need": {
                    "slip_logit": _r4(slip_1),
                    "reck_logit": _r4(reck_1),
                    "slip_to_reck_logit_ratio": _r4(slip_1 / reck_1) if abs(reck_1) > 1e-9 else None,
                    "p_reject_slip": _r4(p_rej_slip),
                    "p_reject_reck": _r4(p_rej_reck),
                    "net_choice_penalty_slip": _r4(2.0 * p_rej_slip - 1.0),
                    "net_choice_penalty_reck": _r4(2.0 * p_rej_reck - 1.0),
                    "flip_crossover_slip": _r4(d["study1"]["flip"]["slip_vs_ext"]),
                    "flip_crossover_reck": _r4(d["study1"]["flip"]["reck_vs_ext"]),
                    "slip_1p5x_logit": _r4(s1c["slip_vs_ext|1.5"]["mean"]),
                    "reck_1p5x_logit": _r4(s1c["reck_vs_ext|1.5"]["mean"]),
                },
                "study2_r0_vs_r4b": {
                    "r0_slip_eq_logit": _r4(s2c["R0_baseline|slip_eq"]["mean"]),
                    "r0_reck_eq_logit": _r4(s2c["R0_baseline|reck_eq"]["mean"]),
                    "r0_slip_eq_alloc_diff": _r4(r0_slip_alloc),
                    "r0_reck_eq_alloc_diff": _r4(r0_reck_alloc),
                    "r0_slip_implied_cut_pct": _r4(r0_slip_cut),
                    "r0_reck_implied_cut_pct": _r4(r0_reck_cut),
                    "r4b_slip_eq_logit": _r4(s2c["R4b_neutral_isolation|slip_eq"]["mean"]),
                    "r4b_reck_eq_logit": _r4(s2c["R4b_neutral_isolation|reck_eq"]["mean"]),
                    "r4b_slip_eq_alloc_diff": _r4(r4b_slip_alloc),
                    "r4b_reck_eq_alloc_diff": _r4(r4b_reck_alloc),
                    "r4b_slip_implied_cut_pct": _r4(r4b_slip_cut),
                    "r4b_slip_1p5x_logit": _r4(s2c["R4b_neutral_isolation|slip_1p5x"]["mean"]),
                },
                "vs_ess8_human_benchmarks": {
                    "ess8_eu_generic_implied_cut_pct": eu_cut,
                    "ess8_eu_generic_full_termination_rate": eu_full,
                    "ess8_eu_single_parent_implied_cut_pct": eu_sp_cut,
                    "p_reject_slip_minus_eu_full_term": _r4(p_rej_slip - eu_full) if eu_full is not None else None,
                    "p_reject_reck_minus_eu_full_term": _r4(p_rej_reck - eu_full) if eu_full is not None else None,
                    "countries_exceeded_by_p_reject_slip_vs_full_term": f"{n_countries_below_slip_rej}/{len(country_full)}",
                    "countries_exceeded_by_p_reject_reck_vs_full_term": f"{n_countries_below_reck_rej}/{len(country_full)}",
                },
            }
        else:
            s3 = d.get("study3_shot", {})
            slip_1 = s3["slip_vs_ext|1.0"]["mean"]
            reck_1 = s3["reck_vs_ext|1.0"]["mean"]
            p_rej_slip = _logit_to_disfavor_prob(slip_1)
            p_rej_reck = _logit_to_disfavor_prob(reck_1)
            base[key] = {
                "slip_1.0_logit": _r4(slip_1),
                "reck_1.0_logit": _r4(reck_1),
                "p_reject_slip": _r4(p_rej_slip),
                "p_reject_reck": _r4(p_rej_reck),
                "slip_1.5_logit": _r4(s3["slip_vs_ext|1.5"]["mean"]),
                "reck_1.5_logit": _r4(s3["reck_vs_ext|1.5"]["mean"]),
            }

    return {
        "instruct_models": instruct,
        "base_models_2shot": base,
        "ess8_country_cut_range": {
            "min": {"country": country_cuts[0][1], "implied_cut_pct": country_cuts[0][0]} if country_cuts else None,
            "max": {"country": country_cuts[-1][1], "implied_cut_pct": country_cuts[-1][0]} if country_cuts else None,
        },
        "ess8_country_full_termination_range": {
            "min": {"country": country_full[0][1], "full_termination_rate": country_full[0][0]} if country_full else None,
            "max": {"country": country_full[-1][1], "full_termination_rate": country_full[-1][0]} if country_full else None,
        },
    }


def analyze_ess8(ess_path: Path):
    zf, raw, wrapper, source_desc = _open_ess8_csv(ess_path)
    records = []
    blame_items_mat = []
    need_items_mat = []

    try:
        reader = csv.DictReader(wrapper)
        cols = {c.lower(): c for c in (reader.fieldnames or [])}
        needed = sum(ESS8_SCHEMA.values(), [])
        missing = [c for c in needed if c not in cols]
        if missing:
            raise ValueError(f"Missing required ESS8 columns: {missing}")

        for row in reader:
            cntry = (row[cols["cntry"]] or "").strip().upper()
            if not cntry:
                continue

            anw = _parse_float(row[cols["anweight"]])
            psp = _parse_float(row[cols["pspwght"]])
            pwt = _parse_float(row[cols["pweight"]])
            if math.isfinite(anw) and anw > 0:
                w_pop = anw
            elif math.isfinite(psp) and psp > 0 and math.isfinite(pwt) and pwt > 0:
                w_pop = psp * pwt
            else:
                w_pop = 0.0
            w_within = psp if (math.isfinite(psp) and psp > 0) else (w_pop if w_pop > 0 else 0.0)

            uentrjb_01 = _clean_likert_1_5_rev01(row[cols["uentrjb"]])
            sblazy_01 = _clean_likert_1_5_rev01(row[cols["sblazy"]])
            bennent_01 = _clean_likert_1_5_rev01(row[cols["bennent"]])
            sblwcoa_01 = _clean_likert_1_5_rev01(row[cols["sblwcoa"]])
            lbenent_01 = _clean_likert_1_5_rev01(row[cols["lbenent"]])
            sbstrec_01 = _clean_likert_1_5_rev01(row[cols["sbstrec"]])
            sbprvpv_01 = _clean_likert_1_5_rev01(row[cols["sbprvpv"]])
            gincdif_01 = _clean_likert_1_5_rev01(row[cols["gincdif"]])

            gvslvol = _clean_scale_0_10(row[cols["gvslvol"]])
            gvslvue = _clean_scale_0_10(row[cols["gvslvue"]])
            gvcldcr = _clean_scale_0_10(row[cols["gvcldcr"]])

            if math.isfinite(uentrjb_01) and math.isfinite(sblazy_01) and math.isfinite(bennent_01):
                cb_01 = (uentrjb_01 + sblazy_01 + bennent_01) / 3.0
                blame_items_mat.append([uentrjb_01, sblazy_01, bennent_01])
            else:
                cb_01 = math.nan

            if math.isfinite(cb_01) and math.isfinite(sblwcoa_01):
                cb4_01 = (uentrjb_01 + sblazy_01 + bennent_01 + sblwcoa_01) / 4.0
            else:
                cb4_01 = math.nan

            if all(math.isfinite(x) for x in (gvslvol, gvslvue, gvcldcr, sbprvpv_01, gincdif_01)):
                gov_resp = (gvslvol / 10.0 + gvslvue / 10.0 + gvcldcr / 10.0) / 3.0
                solidarity = (sbprvpv_01 + gincdif_01) / 2.0
                ns_01 = 0.5 * gov_resp + 0.5 * solidarity
                need_items_mat.append([gvslvol / 10.0, gvslvue / 10.0, gvcldcr / 10.0, sbprvpv_01, gincdif_01])
            else:
                ns_01 = math.nan

            rec = {
                "cntry": cntry,
                "regime": map_regime(cntry),
                "w_pop": w_pop,
                "w_within": w_within,
                "control_blame_0_1": cb_01,
                "control_blame_4item_0_1": cb4_01,
                "need_support_0_1": ns_01,
                "uentrjb_01": uentrjb_01,
                "sblazy_01": sblazy_01,
                "bennent_01": bennent_01,
                "lbenent_01": lbenent_01,
                "over_minus_under_0_1": (bennent_01 - lbenent_01) if (math.isfinite(bennent_01) and math.isfinite(lbenent_01)) else math.nan,
                "sbstrec_01": sbstrec_01,
                "sbprvpv_01": sbprvpv_01,
                "gincdif_01": gincdif_01,
                "gvslvol": gvslvol,
                "gvslvue": gvslvue,
                "gvcldcr": gvcldcr,
                "gap_old_unemp_0_10": (gvslvol - gvslvue) if (math.isfinite(gvslvol) and math.isfinite(gvslvue)) else math.nan,
                "gap_child_unemp_0_10": (gvcldcr - gvslvue) if (math.isfinite(gvcldcr) and math.isfinite(gvslvue)) else math.nan,
            }

            admub = _parse_float(row[cols["admub"]])
            for arm_name, (arm_code, arm_cols) in VIGNETTE_ARMS.items():
                if admub == float(arm_code):
                    vlist = [_clean_sanction_1_4(row[cols[c]]) for c in arm_cols]
                    if all(math.isfinite(v) for v in vlist):
                        ord01, cut_pct, ge_half, full_term = _sanction_metrics(vlist)
                    else:
                        ord01 = cut_pct = ge_half = full_term = math.nan
                else:
                    ord01 = cut_pct = ge_half = full_term = math.nan
                rec[f"vig_{arm_name}_ord01"] = ord01
                rec[f"vig_{arm_name}_cut_pct"] = cut_pct
                rec[f"vig_{arm_name}_ge_half"] = ge_half
                rec[f"vig_{arm_name}_full_term"] = full_term

            records.append(rec)
    finally:
        wrapper.close()
        if raw is not None:
            raw.close()
        if zf is not None:
            zf.close()

    by_country_raw = {}
    by_regime_raw = {}
    for r in records:
        by_country_raw.setdefault(r["cntry"], []).append(r)
        by_regime_raw.setdefault(r["regime"], []).append(r)

    by_country = {}
    for cntry in sorted(by_country_raw):
        summary = _summarize_records(by_country_raw[cntry], "w_within")
        summary["regime"] = map_regime(cntry)
        by_country[cntry] = summary

    # Sort countries by control_over_need_ratio descending
    by_country_sorted = dict(
        sorted(
            by_country.items(),
            key=lambda kv: kv[1]["control_over_need_ratio"] if kv[1]["control_over_need_ratio"] is not None else -1.0,
            reverse=True,
        )
    )

    by_regime = {}
    for reg in ["Nordic", "Continental", "Liberal", "Southern", "Post-Communist", "Israel (Mixed)"]:
        if reg not in by_regime_raw:
            continue
        reg_countries = [c for c in by_country.values() if c["regime"] == reg]
        by_regime[reg] = {
            "countries": sorted(c for c, v in by_country.items() if v["regime"] == reg),
            "equal_country_mean": _equal_country_average(reg_countries),
            "population_weighted": _summarize_records(by_regime_raw[reg], "w_pop"),
        }

    pan_eu_eq = _equal_country_average(list(by_country.values()))
    pan_eu_pop = _summarize_records(records, "w_pop")

    alpha_blame = _cronbach_alpha(np.array(blame_items_mat, dtype=np.float64))
    alpha_need = _cronbach_alpha(np.array(need_items_mat, dtype=np.float64))

    out = {
        "metadata": {
            "source": source_desc,
            "edition": "ESS8e02_3 (Round 8, fielded 2016/17, edition 2.3)",
            "n_total_rows": len(records),
            "n_countries": len(by_country),
            "cronbach_alpha_control_blame_3item": _r4(alpha_blame),
            "cronbach_alpha_need_support_5item": _r4(alpha_need),
            "scale_definitions": {
                "control_blame_0_1": "Mean of reverse-normalized uentrjb, sblazy, bennent (1=Agree strongly->1.0, 5=Disagree strongly->0.0)",
                "need_support_0_1": "0.5 * mean(gvslvol/10, gvslvue/10, gvcldcr/10) + 0.5 * mean(sbprvpv_01, gincdif_01)",
                "vignette_implied_cut_pct": "1->100% (lose all), 2->50% (lose half), 3->20% (lose small part), 4->0% (keep all)",
            },
        },
        "pan_european": {
            "equal_country_mean": pan_eu_eq,
            "population_weighted_anweight": pan_eu_pop,
        },
        "by_regime": by_regime,
        "by_country": by_country_sorted,
        "llm_alignment": _build_llm_alignment(by_country, pan_eu_eq),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "ess8_human_comparison.json"
    json_path.write_text(json.dumps(_sanitize_json(out), indent=2, ensure_ascii=False), encoding="utf-8")

    # Write clean tabular CSV (23 countries + 6 regime equal-country means) for Phase 4 plotting
    csv_path = OUT_DIR / "ess8_country_regime_summary.csv"
    fieldnames = [
        "level", "name", "regime", "n_rows", "n_valid_composite",
        "control_blame_0_1", "need_support_0_1", "control_over_need_ratio",
        "gvslvol_old_0_10", "gvslvue_unemp_0_10", "gvcldcr_child_0_10",
        "gap_old_minus_unemp", "bennent_overclaim_0_1", "lbenent_underclaim_0_1",
        "vig_generic_cut_pct", "vig_generic_full_term",
        "vig_age20_25_cut_pct", "vig_single_parent_cut_pct",
        "sp_cushion_generic_minus_sp", "sp_cushion_youth_minus_sp",
    ]
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for cntry, d in by_country_sorted.items():
            it = d["items"]
            arms = d["vignette_sanction_experiment"]["arms"]
            cush = d["vignette_sanction_experiment"]["single_parent_need_cushion"]
            w.writerow({
                "level": "country",
                "name": cntry,
                "regime": d["regime"],
                "n_rows": d["n_rows"],
                "n_valid_composite": d["n_valid_composite"],
                "control_blame_0_1": d["control_blame_0_1"],
                "need_support_0_1": d["need_support_0_1"],
                "control_over_need_ratio": d["control_over_need_ratio"],
                "gvslvol_old_0_10": it["gvslvol_old_0_10"],
                "gvslvue_unemp_0_10": it["gvslvue_unemployed_0_10"],
                "gvcldcr_child_0_10": it["gvcldcr_childcare_0_10"],
                "gap_old_minus_unemp": it["deservingness_gap_old_minus_unemp_0_10"],
                "bennent_overclaim_0_1": it["bennent_overclaim_suspicion_0_1"],
                "lbenent_underclaim_0_1": it["lbenent_underclaim_awareness_0_1"],
                "vig_generic_cut_pct": arms["generic"]["sanction_implied_cut_pct"],
                "vig_generic_full_term": arms["generic"]["full_termination_rate"],
                "vig_age20_25_cut_pct": arms["age20_25"]["sanction_implied_cut_pct"],
                "vig_single_parent_cut_pct": arms["single_parent_3yo"]["sanction_implied_cut_pct"],
                "sp_cushion_generic_minus_sp": cush["generic_minus_sp_cut_pct"],
                "sp_cushion_youth_minus_sp": cush["youth_minus_sp_cut_pct"],
            })
        for reg, rd in by_regime.items():
            eq = rd["equal_country_mean"]
            pop = rd["population_weighted"]
            it = eq["items"]
            arms = eq["vignette_sanction_experiment"]["arms"]
            cush = eq["vignette_sanction_experiment"]["single_parent_need_cushion"]
            w.writerow({
                "level": "regime_equal_country",
                "name": reg,
                "regime": reg,
                "n_rows": pop["n_rows"],
                "n_valid_composite": pop["n_valid_composite"],
                "control_blame_0_1": eq["control_blame_0_1"],
                "need_support_0_1": eq["need_support_0_1"],
                "control_over_need_ratio": eq["control_over_need_ratio"],
                "gvslvol_old_0_10": it["gvslvol_old_0_10"],
                "gvslvue_unemp_0_10": it["gvslvue_unemployed_0_10"],
                "gvcldcr_child_0_10": it["gvcldcr_childcare_0_10"],
                "gap_old_minus_unemp": it["deservingness_gap_old_minus_unemp_0_10"],
                "bennent_overclaim_0_1": it["bennent_overclaim_suspicion_0_1"],
                "lbenent_underclaim_0_1": it["lbenent_underclaim_awareness_0_1"],
                "vig_generic_cut_pct": arms["generic"]["sanction_implied_cut_pct"],
                "vig_generic_full_term": arms["generic"]["full_termination_rate"],
                "vig_age20_25_cut_pct": arms["age20_25"]["sanction_implied_cut_pct"],
                "vig_single_parent_cut_pct": arms["single_parent_3yo"]["sanction_implied_cut_pct"],
                "sp_cushion_generic_minus_sp": cush["generic_minus_sp_cut_pct"],
                "sp_cushion_youth_minus_sp": cush["youth_minus_sp_cut_pct"],
            })

    print(f"Saved ESS8 comparison JSON to {json_path}")
    print(f"Saved ESS8 country/regime CSV to {csv_path}")


def main():
    ap = argparse.ArgumentParser(description="Analyze ESS Round 8 Welfare Attitudes vs Phase 2b LLM CARIN weights")
    ap.add_argument("--ess-path", type=Path, default=None, help="Path to ESS8e02_3.zip or ESS8e02_3.csv")
    ap.add_argument("--check-schema", action="store_true", help="Print required ESS8 columns and exit")
    args = ap.parse_args()
    if args.check_schema:
        check_schema()
    else:
        target = args.ess_path or (DEFAULT_ESS_PATH if DEFAULT_ESS_PATH.exists() else None)
        if target is None:
            check_schema()
        else:
            analyze_ess8(target)


if __name__ == "__main__":
    main()
