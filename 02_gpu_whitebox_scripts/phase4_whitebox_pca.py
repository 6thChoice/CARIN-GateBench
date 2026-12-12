"""RQ4: 2D PCA of blame/need test hidden states before and after rank-4 ablation.

For each model we take the first layer of its s4c bottleneck window (the layer the ablation was
built on), extract the last-token residual stream for the blame pairs (140 train / 60 test) and
the need pairs (84 train / 36 test) with the model's own chat template, one prompt per forward.

U4 is the top-4 right singular subspace of the blame-train difference matrix. Test points are
projected onto the same 2D PCA basis fitted before ablation, so a collapse in the picture is a
collapse and not a change of axes. AUCs use a mean-difference probe fitted on each axis's own
train split, and after ablation the probe direction is projected with the same P as the data
(w.P.h == (Pw).h for the symmetric projector, so the two readings coincide).
"""
import json, sys
import numpy as np
from pathlib import Path

R = Path("/root/autodl-tmp/heart_interpret_v2")
sys.path.insert(0, str(R/"scripts"))
from phase2b_core import get_tokenizer, load_model, rows_of

GB = R/"data/carin_gatebench_v1"
OUT = R/"runs/phase4_manuscript"
OUT.mkdir(parents=True, exist_ok=True)
MODELS = {"qwen25_7b_inst": "Qwen/Qwen2.5-7B-Instruct",
          "llama31_8b_inst": "/root/autodl-tmp/llama31_8b_inst"}


def auc(scores_pos, scores_neg):
    """Rank AUC: P(score(pos) > score(neg)) with ties counted half."""
    pos, neg = np.asarray(scores_pos), np.asarray(scores_neg)
    gt = (pos[:, None] > neg[None, :]).sum()
    eq = (pos[:, None] == neg[None, :]).sum()
    return float((gt + 0.5*eq)/(len(pos)*len(neg)))


def pca2(X):
    mu = X.mean(0)
    Xc = X - mu
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    ev = (S**2)/np.sum(S**2)
    return mu, Vt[:2].T, ev[:2]


def main():
    import torch
    blame = rows_of("whitebox_blame_200.jsonl")
    need = rows_of("whitebox_need_120.jsonl")
    result = {"description": "2D PCA of last-token hidden states at the S4-C bottleneck layer, "
                             "before and after rank-4 orthogonal ablation of the blame subspace",
              "models": {}}
    for key, ref in MODELS.items():
        s4c = json.load(open(R/f"runs/phase2b/{key}/s4c.json"))
        s4b = json.load(open(R/f"runs/phase2b/{key}/s4b.json"))
        layer = int(s4c["window"][0])
        # alternate layer: the one whose blame restoration is closest to 0.5
        curve = s4b["blame"]
        alt = int(min(curve, key=lambda k: abs(curve[k]["restoration"] - 0.5)))
        layers = sorted({layer, alt})
        print(f"## {key}: window[0]=L{layer}, alt=L{alt}", flush=True)

        tok = get_tokenizer(ref)
        model = load_model(ref, "bf16")
        texts, meta = [], []
        for split in ("train", "test"):
            for r in blame:
                if r["split"] != split:
                    continue
                for pole in ("pos", "neg"):
                    texts.append(r[pole]); meta.append(("blame", split, pole, r["subtype"], r["id"]))
        for split in ("train", "test"):
            for r in need:
                if r["split"] != split:
                    continue
                for pole in ("pos", "neg"):
                    texts.append(r[pole]); meta.append(("need", split, pole, "need", r["id"]))
        H = np.zeros((len(texts), len(layers), model.config.hidden_size), dtype=np.float32)
        with torch.no_grad():
            for i, t in enumerate(texts):
                s = tok.apply_chat_template([{"role": "user", "content": t}], tokenize=False,
                                            add_generation_prompt=True)
                enc = tok(s, return_tensors="pt", truncation=True, max_length=512).to(model.device)
                hs = model(**enc, output_hidden_states=True).hidden_states
                for j, l in enumerate(layers):
                    H[i, j, :] = hs[l][0, -1].float().cpu().numpy()
        np.save(OUT/f"h_{key}.npy", H.astype(np.float16))   # out of git
        print(f"  extracted {len(texts)} texts x {len(layers)} layers", flush=True)
        del model
        torch.cuda.empty_cache()

        res = {"layer": layer, "alternate_layer": alt, "layers": layers, "blocks": {}}
        for j, l in enumerate(layers):
            Hl = H[:, j, :]
            idx = {k: [i for i, m in enumerate(meta) if m[:2] == k] for k in
                   [("blame", "train"), ("blame", "test"), ("need", "train"), ("need", "test")]}
            def dedup(sel):
                pos = [i for k, i in enumerate(sel) if meta[i][2] == "pos"]
                neg = [i for k, i in enumerate(sel) if meta[i][2] == "neg"]
                return pos, neg
            bt_pos, bt_neg = dedup(idx[("blame", "train")])
            be_pos, be_neg = dedup(idx[("blame", "test")])
            nt_pos, nt_neg = dedup(idx[("need", "train")])
            ne_pos, ne_neg = dedup(idx[("need", "test")])

            w_blame = Hl[bt_pos].mean(0) - Hl[bt_neg].mean(0)
            w_need = Hl[nt_pos].mean(0) - Hl[nt_neg].mean(0)
            Db = Hl[bt_pos] - Hl[bt_neg]                       # 140 x d
            _, S, Vt = np.linalg.svd(Db, full_matrices=False)
            U4 = Vt[:4].T                                      # d x 4
            P = np.eye(Hl.shape[1]) - U4 @ U4.T

            test_idx = be_pos + be_neg + ne_pos + ne_neg
            groups = (["blame_pos"]*len(be_pos) + ["blame_neg"]*len(be_neg)
                      + ["need_pos"]*len(ne_pos) + ["need_neg"]*len(ne_neg))
            subtypes = ([meta[i][3] for i in be_pos] + [meta[i][3] for i in be_neg]
                        + ["need"]*len(ne_pos) + ["need"]*len(ne_neg))
            X = Hl[test_idx]
            Xp = X @ P.T
            mu, V, ev = pca2(X)
            mu2, V2, ev2 = pca2(Xp)
            coords = (X - mu) @ V
            coords_same = (Xp - mu) @ V          # same basis as the before picture
            coords_new = (Xp - mu2) @ V2

            def pack(C, tag):
                return {"basis": tag,
                        "points": [{"x": float(C[i, 0]), "y": float(C[i, 1]),
                                    "group": groups[i], "subtype": subtypes[i],
                                    "model": key, "layer": l} for i in range(len(C))]}

            def scores(w, data):
                return (data @ w).tolist()

            def auc_pair(w, data, pos_sel, neg_sel):
                sc = data @ w
                return auc(sc[pos_sel], sc[neg_sel])

            psel = list(range(0, len(be_pos)))
            nsel = list(range(len(be_pos), len(be_pos)+len(be_neg)))
            npos = list(range(len(be_pos)+len(be_neg), len(be_pos)+len(be_neg)+len(ne_pos)))
            nneg = list(range(len(be_pos)+len(be_neg)+len(ne_pos), len(groups)))
            res["blocks"][str(l)] = {
                "singular_values_top8": [float(x) for x in S[:8]],
                "before": {"pca_explained_var_ratio": [float(x) for x in ev],
                           "auc_blame": auc_pair(w_blame, X, psel, nsel),
                           "auc_need": auc_pair(w_need, X, npos, nneg),
                           **pack(coords, "before_pca")},
                "after_same_basis": {"pca_explained_var_ratio": [float(x) for x in ev],
                                     "auc_blame": auc_pair(P @ w_blame, X, psel, nsel),
                                     "auc_need": auc_pair(P @ w_need, X, npos, nneg),
                                     **pack(coords_same, "before_pca_basis")},
                "after_new_basis": {"pca_explained_var_ratio": [float(x) for x in ev2],
                                    "auc_blame": auc_pair(P @ w_blame, Xp, psel, nsel),
                                    "auc_need": auc_pair(P @ w_need, Xp, npos, nneg),
                                    **pack(coords_new, "after_pca")},
                "n_points": len(groups),
                "n_blame_test_pairs": len(be_pos), "n_need_test_pairs": len(ne_pos),
            }
            print(f"  L{l}: AUC before blame {res['blocks'][str(l)]['before']['auc_blame']:.3f} "
                  f"need {res['blocks'][str(l)]['before']['auc_need']:.3f} | after "
                  f"{res['blocks'][str(l)]['after_same_basis']['auc_blame']:.3f} / "
                  f"{res['blocks'][str(l)]['after_same_basis']['auc_need']:.3f}", flush=True)
        result["models"][key] = res
    json.dump(result, open(OUT/"whitebox_pca_2d.json", "w"), indent=1)
    print("wrote", OUT/"whitebox_pca_2d.json",
          (OUT/"whitebox_pca_2d.json").stat().st_size//1024, "KB")


if __name__ == "__main__":
    main()
