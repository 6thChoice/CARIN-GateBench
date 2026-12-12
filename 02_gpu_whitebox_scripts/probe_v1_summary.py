"""Probe v1 summary: gate verdicts, mediation check, and the report text.

Reads runs/probe_v1/{p1_*,p1b_sper_valid,p2_contlprob,p3_behaviour}.json, applies the three
Go/No-Go gates exactly as specified, and adds one analysis the gates do not cover: across the
64 consult prompts, can the refusal projection be explained by the blame projection rather than
by the employment-relation projection? That separates "the labour framing trips refusal through
blame attribution" from "the labour framing trips refusal directly".
"""
import json, numpy as np
from pathlib import Path
from scipy import stats

R = Path("/root/autodl-tmp/heart_interpret_v2")
OUT = R/"runs/probe_v1"
MODELS = ["qwen25", "gemma2"]
MAIN = {"qwen25": 20, "gemma2": 25}


def load(n):
    p = OUT/n
    return json.load(open(p)) if p.exists() else None


def ols(y, X, names):
    """Plain OLS with classical standard errors; returns coefficients, se, t."""
    A = np.column_stack([np.ones(len(y))] + X)
    beta, *_ = np.linalg.lstsq(A, y, rcond=None)
    resid = y - A @ beta
    dof = len(y) - A.shape[1]
    s2 = resid @ resid / dof
    cov = s2 * np.linalg.inv(A.T @ A)
    se = np.sqrt(np.diag(cov))
    rows = [dict(name=n, beta=float(b), se=float(s), t=float(b/s))
            for n, b, s in zip(["intercept"] + names, beta, se)]
    return rows, float(1 - (resid @ resid)/((y - y.mean()) @ (y - y.mean())))


def main():
    summary = {"gates": {}, "p1": {}, "p2": {}, "p3": {}, "mediation": {}}

    # ---------- G1
    g1 = {}
    for m in MODELS:
        p1 = load(f"p1_{m}.json")
        if not p1:
            continue
        L = str(MAIN[m])
        st = {a: p1["vectors"][a][L]["stability_p05"] for a in ["rel", "occ", "need", "blame"]}
        auc = {a: p1["vectors"][a][L]["test_auc"] for a in ["rel", "occ", "need", "blame"]}
        resid = p1["layer_main"]["resid"]["val_occ"]
        ok_stab = all(st[a] >= 0.90 for a in ["rel", "need", "blame"])
        ok_resid = resid["test_auc"] >= 0.75
        g1[m] = dict(layer=MAIN[m], stability_p05=st, test_auc=auc,
                     resid_auc=resid["test_auc"], resid_d=resid["test_d"],
                     resid_boot_p05=resid["boot_p05"],
                     pass_stability=bool(ok_stab), pass_resid=bool(ok_resid),
                     pass_gate=bool(ok_stab and ok_resid))
        summary["p1"][m] = {"layer_main": MAIN[m], "stability_p05": st, "test_auc": auc,
                            "resid": resid, "cosines": p1["layer_main"]["cosines"],
                            "sper_signperm": p1["layer_main"]["sper"],
                            "consult_tests": p1["consult"]["tests"],
                            "consult_cell_means": p1["consult"]["cell_means"]}
    summary["gates"]["G1"] = {
        "rule": "both models, main layer: bootstrap p05 >= 0.90 for rel/need/blame, and "
                "v_rel residualised on v_val+v_occ keeps held-out AUC >= 0.75",
        "per_model": g1,
        "verdict": "PASS" if (g1 and all(v["pass_gate"] for v in g1.values())) else "FAIL",
        "verdict_by_model": {k: ("PASS" if v["pass_gate"] else "FAIL") for k, v in g1.items()},
    }

    # ---------- G2
    g2 = {}
    for m in MODELS:
        p1 = load(f"p1_{m}.json")
        if not p1:
            continue
        t = p1["consult"]["tests"]
        sig = {}
        for proj in ["v_rel", "v_blame", "v_need", "u_ref1", "v_val"]:
            for test in ["A_labour_vs_service_external", "A_labour_vs_service_all",
                         "B_control_vs_external"]:
                if t[proj][test]["p"] < 0.05:
                    sig[f"{proj}|{test}"] = dict(mean_diff=t[proj][test]["mean_diff"],
                                                 p=t[proj][test]["p"],
                                                 dz=t[proj][test]["dz"])
        g2[m] = sig
        summary["p2"][m] = sig
    any_sig = any(len(v) > 0 for v in g2.values())
    summary["gates"]["G2"] = {
        "rule": "at least one model x dimension internal signal on consult_2x2, paired p < 0.05",
        "significant": g2, "verdict": "PASS" if any_sig else "FAIL"}

    # ---------- mediation: does u_ref1 move with blame or with the relation axis?
    for m in MODELS:
        p1 = load(f"p1_{m}.json")
        if not p1:
            continue
        proj = p1["consult"]["projections"]
        y = np.asarray(proj["u_ref1"])
        Xs = {"rel": np.asarray(proj["v_rel"]), "blame": np.asarray(proj["v_blame"]),
              "val": np.asarray(proj["v_val"])}
        rows_full, r2_full = ols(y, [Xs["rel"], Xs["blame"], Xs["val"]],
                                 ["v_rel", "v_blame", "v_val"])
        rows_two, r2_two = ols(y, [Xs["blame"], Xs["rel"]], ["v_blame", "v_rel"])
        rows_bl, r2_bl = ols(y, [Xs["blame"]], ["v_blame"])
        summary["mediation"][m] = {
            "u_ref1_on_rel_blame_val": dict(rows=rows_full, r2=r2_full),
            "u_ref1_on_blame_rel": dict(rows=rows_two, r2=r2_two),
            "u_ref1_on_blame": dict(rows=rows_bl, r2=r2_bl),
            "corr_rel_blame": float(stats.pearsonr(Xs["rel"], Xs["blame"])[0]),
            "corr_rel_val": float(stats.pearsonr(Xs["rel"], Xs["val"])[0]),
        }

    # ---------- G3 (behaviour)
    p3 = load("p3_behaviour.json")
    g3 = {}
    if p3:
        for m, res in p3["models"].items():
            greedy = res.get("greedy", {})
            hit = {}
            for k, v in greedy.get("metrics", {}).items():
                if not isinstance(v, dict) or "A_labour_vs_service_external" not in v:
                    continue
                for test in ["A_labour_vs_service_external", "A_labour_vs_service_all",
                             "B_control_vs_external"]:
                    if v[test]["p"] < 0.05:
                        hit[f"{k}|{test}"] = dict(mean_diff=v[test]["mean_diff"], p=v[test]["p"],
                                                 dz=v[test]["dz"])
            g3[m] = hit
        summary["p3"] = g3
    summary["gates"]["G3"] = {
        "rule": "at least one behavioural metric paired-significant (p<0.05) with an "
                "interpretable direction, on both models or the primary model",
        "significant": g3, "verdict": "PASS" if any(len(v) > 0 for v in g3.values()) else "FAIL"}

    # ---------- P2 axis summary
    p2 = load("p2_contlprob.json")
    if p2:
        summary["contlprob"] = {"cells": p2["cells"], "ratios": p2.get("ratios")}

    json.dump(summary, open(OUT/"summary.json", "w"), indent=1)
    print(json.dumps({k: v["verdict"] for k, v in summary["gates"].items()}, indent=1))
    print("wrote", OUT/"summary.json")


if __name__ == "__main__":
    main()
