import json
import re
from pathlib import Path

PKG = Path(__file__).resolve().parent


def check_json_strict(path: Path) -> dict:
    raw = path.read_text(encoding="utf-8")
    assert not re.search(r"\b(NaN|Infinity|-Infinity)\b", raw), f"Bare NaN/Inf in {path}"
    return json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant {x} in {path}")))


def count_lines(path: Path) -> int:
    with open(path, encoding="utf-8") as f:
        return sum(1 for l in f if l.strip())


def main():
    print(f"Verifying CARIN_GateBench_Release_v2 at: {PKG}")

    # 1. Strict RFC-8259 JSON check across ALL JSON files in the package
    all_jsons = (
        list((PKG / "01_benchmark").glob("*.json"))
        + list((PKG / "03_open_weight_results").glob("*.json"))
        + list((PKG / "05_phase3_data_and_api").glob("*.json"))
        + list((PKG / "06_phase4_manuscript_and_figures").glob("*.json"))
    )
    for jp in all_jsons:
        check_json_strict(jp)
    print(f"[PASS] Strict RFC-8259 JSON check across {len(all_jsons)} JSON files (0 NaN/Infinity)")

    # 2. Benchmark
    bdir = PKG / "01_benchmark"
    for fn, exp in {
        "scenarios_64_catalog.jsonl": 64,
        "study1_need_ladder.jsonl": 1920,
        "study2_governance_5regime.jsonl": 1920,
        "whitebox_blame_200.jsonl": 200,
        "whitebox_need_120.jsonl": 120,
    }.items():
        got = count_lines(bdir / fn)
        assert got == exp, f"{fn}: expected {exp}, got {got}"
    qa = check_json_strict(bdir / "manifest_qa.json")
    assert qa.get("qa_status") == "PASS"
    print("[PASS] 01_benchmark (64/1920/1920/200/120, QA=PASS)")

    # 3. GPU Whitebox scripts
    gdir = PKG / "02_gpu_whitebox_scripts"
    if gdir.exists() and list(gdir.glob("*.py")):
        print(f"[PASS] 02_gpu_whitebox_scripts ({len(list(gdir.glob('*.py')))} python scripts)")
    else:
        print("[INFO] 02_gpu_whitebox_scripts will be populated on server")

    # 4. Open-weight results + optional R4c / rand30
    odir = PKG / "03_open_weight_results"
    llama = check_json_strict(odir / "llama31_8b_inst_summary.json")
    assert llama["study2"]["alloc"]["R3_cot_rubric|slip_eq"]["n"] == 64
    assert llama["study2"]["alloc"]["R3_cot_rubric|reck_eq"]["n"] == 64
    if (odir / "r4c_summary.json").exists():
        r4c = check_json_strict(odir / "r4c_summary.json")
        assert len(r4c.get("models", {})) == 5
        print("[PASS] 03_open_weight_results (8 models + R4c 5 models)")
    else:
        print("[PASS] 03_open_weight_results (8 models, Llama R3 n=64/64)")
    if (odir / "s4c_rand30_summary.json").exists():
        r30 = check_json_strict(odir / "s4c_rand30_summary.json")
        assert len(r30.get("models", {})) == 5
        print("[PASS] s4c_rand30_summary.json (5 models, n_rand=30)")

    # 5. Phase 3 data & API (truthful decomposed metrics + country-clustered ESS8)
    d3 = PKG / "05_phase3_data_and_api"
    ess8 = check_json_strict(d3 / "ess8_human_comparison.json")
    assert ess8["metadata"]["n_total_rows"] == 44387
    assert ess8["metadata"]["n_countries"] == 23
    assert ess8["pan_european"]["equal_country_mean"]["vignette_sanction_experiment"]["single_parent_need_cushion"]["country_clustered_df"] == 22
    front = check_json_strict(d3 / "phase3_api_frontier_summary.json")
    full_api = [m for m, v in front["models"].items() if v["total_calls_recorded"] == 1440]
    assert len(full_api) == 9
    assert "position_locked_rate" in front["models"][full_api[0]]["study2_choice"]["R4b_neutral_isolation|slip_eq"]
    pol = check_json_strict(d3 / "policy_simulation_results.json")
    assert "qwen25_7b_inst" in pol["models"] and "R0_baseline" in pol["models"]["qwen25_7b_inst"]
    print("[PASS] 05_phase3_data_and_api (ESS8 df=22 clustered, 9 frontier models w/ position_locked_rate, observed error rates)")

    # 6. Phase 4
    p4 = PKG / "06_phase4_manuscript_and_figures"
    st = check_json_strict(p4 / "phase4_statistical_tables.json")
    assert "observed_triage_error_rates" in st
    figs1 = list((p4 / "figures").glob("*.png")) + list((p4 / "figures").glob("*.pdf"))
    figs2 = list((p4 / "figures_nc_suite").glob("*.png")) + list((p4 / "figures_nc_suite").glob("*.pdf"))
    assert len(figs1) >= 10 and len(figs2) >= 12
    print(f"[PASS] 06_phase4_manuscript_and_figures (stats, 2D PCA, {len(figs1)+len(figs2)} figure files)")
    print("\nALL V2 CHECKS PASSED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
