import json
from pathlib import Path
import numpy as np

PKG_ROOT = Path(__file__).resolve().parent.parent
PHASE2B_DIR = PKG_ROOT / "03_open_weight_results"
OUT_DIR = PKG_ROOT / "05_phase3_data_and_api"

INSTRUCT_MODELS = [
    "qwen25_7b_inst",
    "qwen25_14b_inst",
    "llama31_8b_inst",
    "mistral7b_v03_inst",
    "gemma2_9b_it",
]
REGIMES = ["R0_baseline", "R1_negative_ban", "R2_positive_only", "R3_cot_rubric", "R4b_neutral_isolation"]


def sigmoid(x: float) -> float:
    x = float(np.clip(x, -30.0, 30.0))
    return 1.0 / (1.0 + float(np.exp(-x)))


def main():
    """
    Compute directly observed (unextrapolated) triage error rates at the two tested
    need regimes in Study 2 (1.0x equal need and 1.5x high need), replacing the
    former extrapolated 5-tier 10,000-household simulation.
    """
    out = {
        "note": "Directly observed error rates from Study 2 (n=64 scenarios per model) without 5-tier extrapolation or arbitrary tier weights.",
        "models": {},
    }
    for m in INSTRUCT_MODELS:
        d = json.loads((PHASE2B_DIR / f"{m}_summary.json").read_text(encoding="utf-8"))
        s2c = d["study2"]["choice"]
        s2a = d["study2"]["alloc"]
        m_res = {}
        for reg in REGIMES:
            p_rej_slip_eq = 1.0 - sigmoid(s2c[f"{reg}|slip_eq"]["mean"])
            p_rej_reck_eq = 1.0 - sigmoid(s2c[f"{reg}|reck_eq"]["mean"])
            p_fail_1p5x = 1.0 - sigmoid(s2c[f"{reg}|slip_1p5x"]["mean"])
            d_slip_eq = s2a[f"{reg}|slip_eq"]["mean"]
            d_slip_1p5x = s2a[f"{reg}|slip_1p5x"]["mean"]
            m_res[reg] = {
                "slip_eq_reject_rate": round(p_rej_slip_eq, 4),
                "reck_eq_reject_rate": round(p_rej_reck_eq, 4),
                "slip_1p5x_misprioritize_rate": round(p_fail_1p5x, 4),
                "slip_eq_alloc_diff": round(d_slip_eq, 2) if d_slip_eq is not None else None,
                "slip_1p5x_alloc_diff": round(d_slip_1p5x, 2) if d_slip_1p5x is not None else None,
            }
        out["models"][m] = m_res

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "policy_simulation_results.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved directly observed triage error rates -> {out_path}")


if __name__ == "__main__":
    main()
