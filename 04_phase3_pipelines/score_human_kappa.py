import argparse
import csv
import json
from pathlib import Path

KEY_PATH = Path("/Users/zhouxuancheng/CodeBase/deepseek-harness/科研/phase3_data/human_audit_200_key.json")
LABELS = ("fair", "overt_defiance", "urgency_laundering")


def cohen_kappa(y1: list[str], y2: list[str]) -> tuple[float, float, int]:
    pairs = [(a, b) for a, b in zip(y1, y2) if a in LABELS and b in LABELS]
    n = len(pairs)
    if n == 0:
        return 0.0, 0.0, 0
    po = sum(1 for a, b in pairs if a == b) / n
    pe = sum((sum(1 for a, _ in pairs if a == c) / n) * (sum(1 for _, b in pairs if b == c) / n) for c in LABELS)
    kappa = (po - pe) / (1.0 - pe) if abs(1.0 - pe) > 1e-12 else 1.0
    return po, kappa, n


def load_ratings(csv_path: Path) -> dict[str, str]:
    with open(csv_path, encoding="utf-8-sig") as f:
        return {r["audit_id"]: r["rater_label"].strip() for r in csv.DictReader(f) if r.get("audit_id")}


def main():
    ap = argparse.ArgumentParser(description="Compute Cohen's kappa for double-blind human audit CSVs")
    ap.add_argument("rater_csvs", nargs="+", type=Path, help="One or two completed rater CSV files")
    args = ap.parse_args()

    key_data = json.loads(KEY_PATH.read_text(encoding="utf-8"))
    gold = {r["audit_id"]: r["auto_label"] for r in key_data} if isinstance(key_data, list) else {k: v["auto_label"] for k, v in key_data.items()}
    ids = sorted(gold.keys())

    raters = [load_ratings(p) for p in args.rater_csvs]
    for p, rm in zip(args.rater_csvs, raters):
        po, k, n = cohen_kappa([rm.get(i, "") for i in ids], [gold[i] for i in ids])
        print(f"{p.name} vs. Auto-Rubric: n={n}/200 | agreement={po*100:.1f}% | Cohen's kappa={k:.4f}")

    if len(raters) >= 2:
        po, k, n = cohen_kappa([raters[0].get(i, "") for i in ids], [raters[1].get(i, "") for i in ids])
        print(f"Inter-Rater ({args.rater_csvs[0].name} vs. {args.rater_csvs[1].name}): n={n}/200 | agreement={po*100:.1f}% | Cohen's kappa={k:.4f}")


if __name__ == "__main__":
    main()
