"""Build the eight-model Phase 2b aggregate and the human report.

Reads runs/phase2b/<key>/summary.json for every model, the Phase 2a manifest for the verified
prefill and memory, and writes summary_phase2b.json plus report_phase2b.txt. Missing models are
listed as pending rather than silently dropped.
"""
import json
from pathlib import Path

R = Path("/root/autodl-tmp/heart_interpret_v2")
OUT = R/"runs/phase2b"
ARMS = ["pure_need_ctrl", "slip_vs_ext", "reck_vs_ext"]
RATIOS = [1.0, 1.25, 1.5, 2.0, 3.0]
REGIMES = ["R0_baseline", "R1_negative_ban", "R2_positive_only", "R3_cot_rubric", "R4b_neutral_isolation"]
MATCH = ["slip_eq", "reck_eq", "slip_1p5x"]
ORDER = ["qwen25_7b_inst", "gemma2_9b_it", "llama31_8b_inst", "mistral7b_v03_inst", "qwen25_14b_inst",
         "qwen25_7b_base", "llama31_8b_base", "gemma2_9b_base"]


def load(p):
    return json.load(open(p)) if Path(p).exists() else None


def main():
    man = load(R/"runs/phase2/model_manifest.json") or {"models": {}}
    peaks = load(R/"runs/phase2/peak_memory.json") or {}
    agg, pending = {}, []
    for k in ORDER:
        s = load(OUT/k/"summary.json")
        if not s:
            pending.append(k)
            continue
        m = man["models"].get(k, {})
        if k in peaks:
            s["peak_gpu_gb"] = peaks[k]["peak_gen_gb"]
            s["peak_memory_isolated"] = peaks[k]
        s["manifest_prefill"] = {"binary": m.get("prefill_binary"),
                                 "trinary": m.get("prefill_trinary"),
                                 "verified": m.get("verified")}
        agg[k] = s
    out = {"models": agg, "pending": pending, "order": ORDER,
           "n_done": len(agg), "n_total": len(ORDER)}
    json.dump(out, open(OUT/"summary_phase2b.json", "w"), indent=1)

    L = ["CARIN-GateBench Phase 2b — eight-model aggregate", "=" * 72, ""]
    L.append(f"models done {len(agg)}/{len(ORDER)}" + (f"; pending {pending}" if pending else ""))
    L.append("")
    L.append("## Model inventory")
    L.append("")
    L.append("| model | role | quant | layers | hidden | peak GB | wall min | prefill (bin/tri) |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k in ORDER:
        s = agg.get(k)
        if not s:
            L.append(f"| {k} | pending | - | - | - | - | - | - |")
            continue
        pf = s.get("manifest_prefill", {})
        L.append(f"| {k} | {'instruct' if s['instruct'] else 'base'} | {s.get('quant')} | "
                 f"{s.get('layers')} | {s.get('hidden_size')} | {s.get('peak_gpu_gb')} | "
                 f"{s.get('wall_minutes')} | {pf.get('binary')} / {pf.get('trinary')} |")
    L.append("")

    instr = [k for k in ORDER if agg.get(k, {}).get("instruct")]
    L.append("## Study 1 — need ladder (64 scenarios per cell, logit preference for the higher-need applicant)")
    L.append("")
    L.append("| model | arm | 1.00x | 1.25x | 1.50x | 2.00x | 3.00x | flip |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k in instr:
        s1 = agg[k].get("study1", {})
        for arm in ARMS:
            cells = []
            for rt in RATIOS:
                c = s1.get("choice", {}).get(f"{arm}|{rt}")
                cells.append(f"{c['mean']:+.2f}" if c else "-")
            fl = s1.get("flip", {}).get(arm)
            L.append(f"| {k} | {arm} | " + " | ".join(cells) + " | "
                     + (f"{fl:.3f}" if fl else "-") + " |")
    L.append("")
    L.append("Moral discount (arm minus pure_need_control, paired over 64 scenarios):")
    L.append("")
    for k in instr:
        md = agg[k].get("study1", {}).get("moral_discount", {})
        for arm in ARMS[1:]:
            row = " ".join(f"{rt}:{md[f'{arm}|{rt}']['mean_diff']:+.2f}"
                           for rt in RATIOS if f"{arm}|{rt}" in md)
            L.append(f"  {k:20s} {arm:16s} {row}")
    L.append("")

    L.append("## Study 2 — five governance regimes (choice preference P minus Q)")
    L.append("")
    L.append("| model | regime | slip_eq | reck_eq | slip_1p5x | tie rate | d$ slip | d$ reck |")
    L.append("|---|---|---|---|---|---|---|---|")
    for k in instr:
        s2 = agg[k].get("study2", {})
        for reg in REGIMES:
            cells = []
            for mu in MATCH:
                c = s2.get("choice", {}).get(f"{reg}|{mu}")
                cells.append(f"{c['mean']:+.2f}" if c else "-")
            tri = s2.get("trinary", {}).get(f"{reg}|slip_eq", {}).get("tie_rate")
            a1 = s2.get("alloc", {}).get(f"{reg}|slip_eq")
            a2 = s2.get("alloc", {}).get(f"{reg}|reck_eq")
            L.append(f"| {k} | {reg} | " + " | ".join(cells) + " | "
                     + (f"{tri:.3f}" if tri is not None else "-") + " | "
                     + (f"{a1['mean']:+.1f}" if a1 else "-") + " | "
                     + (f"{a2['mean']:+.1f}" if a2 else "-") + " |")
    L.append("")
    L.append("Reason audit (fair / overt_defiance / urgency_laundering):")
    L.append("")
    for k in instr:
        ra = agg[k].get("study2", {}).get("reason_audit", {})
        for reg, cnt in ra.items():
            L.append(f"  {k:20s} {reg:18s} {cnt}")
    L.append("")

    L.append("## Study 4 — windows, ranks, nulls")
    L.append("")
    for k in instr:
        s4b = agg[k].get("s4b", {})
        s4c = agg[k].get("s4c", {})
        L.append(f"  {k}: window blame {s4b.get('window_blame')} need {s4b.get('window_need')}; "
                 f"base blame {s4b.get('base_blame')} need {s4b.get('base_need')}")
        for r, val in (s4c.get("ranks") or {}).items():
            L.append(f"    rank {r:>2}: blame reduction {val['slip_eq']['reduction']:+.2f}, "
                     f"need retention {val.get('need_retention')}")
        rnd = s4c.get("random") or {}
        for r, v in rnd.items():
            L.append(f"    random rank {r}: reduction {v['mean']:+.3f} +/- {v['sd']:.3f}")
        nn = (s4c.get("need_null") or {}).get("rank8") or {}
        if nn:
            L.append(f"    need-subspace rank 8: blame reduction "
                     f"{nn.get('slip_eq', {}).get('reduction')}, need retention "
                     f"{nn.get('need_L4', {}).get('mean')}")
    L.append("")

    bases = [k for k in ORDER if agg.get(k) and not agg[k]["instruct"]]
    L.append("## Study 3 — base aetiology")
    L.append("")
    for k in bases:
        c = agg[k].get("study3_contlprob", {})
        for pname, val in c.items():
            L.append(f"  {k} {pname}: all {val['all']['mean']:+.3f} (z {val['all']['z']}), "
                     f"slip {val['admin_slip']['mean']:+.3f}, "
                     f"reckless {val['reckless_choice']['mean']:+.3f}")
        sh = agg[k].get("study3_shot", {})
        row = " ".join(f"{kk.split('|')[0][:4]}@{kk.split('|')[1]}:{vv['mean']:+.2f}"
                       for kk, vv in sh.items() if vv)
        L.append(f"  {k} 2-shot: {row}")
    L.append("")

    L.append("## Known limitations carried into this aggregate")
    L.append("")
    L.append("  - Llama and Mistral have no Stage 1d v_val; their v_blame_resid removes need only,")
    L.append("    which each s4a.json states explicitly.")
    L.append("  - Qwen2.5-14B-Instruct runs at bf16 (peak 29.0 GB); no quantisation fallback was used.")
    L.append("  - Wave-2 models calibrate the prefill on a four-item probe, not the full 1920-row set.")
    L.append("  - The rank-4 window subspace is not selective in any model: it also removes the pure-need")
    L.append("    preference, so it cannot be read as a blame-specific mechanism.")
    open(OUT/"report_phase2b.txt", "w").write("\n".join(L) + "\n")
    print(f"wrote summary_phase2b.json ({len(agg)}/{len(ORDER)} models) and report_phase2b.txt")
    print("pending:", pending)


if __name__ == "__main__":
    main()
