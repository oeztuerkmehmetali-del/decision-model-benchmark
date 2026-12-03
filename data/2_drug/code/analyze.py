"""Case 2 (DrugCon-Bench): offline detection analysis (no API calls). Rebuilds every number the paper uses.

Usage (from data/2_drug/):  python3 code/analyze.py
Inputs : {jev,d3u}/detection__<arm>.tsv, {jev,d3u}/detection__<arm>_limit200_rep1.tsv, {jev,d3u}/log_detection__*.txt,
         compare/rep1_started_utc.txt, baseline/paper_reference.csv (Lan et al. 2026, Table 3).
Outputs: compare/metrics.json, compare/macros.tex.
Uncertainty: cluster bootstrap over connected components of the PMID graph (pairs sharing an abstract are
dependent), B=2000, seed 0, same replicates for both models.
"""
import ast, json, os, re, sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(HERE, "..", "shared"), os.path.join(HERE, "code")]
import jevlib  # noqa: E402
from drugcon.evaluation import POSITIVE, binary_prf, bootstrap_f1_ci  # noqa: E402

RUNS, RES = HERE, os.path.join(HERE, "compare")
os.makedirs(RES, exist_ok=True)
MODELS = {"jev": "Jev 1.13", "d3u": "d3-ultra"}
B, SEED, ALPHA = 2000, 0, 0.05
OUT = {}


def tsv(name):
    return pd.read_csv(os.path.join(RUNS, name.split("__")[1][:3], name), sep="\t")


def ci(v):
    v = np.sort(np.asarray(v, float))
    return [float(v[int(ALPHA / 2 * len(v))]), float(v[int((1 - ALPHA / 2) * len(v)) - 1])]


def clusterer(pmid_pairs):
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pmid_pairs:
        parent[find(a)] = find(b)
    return find


def boot_sets(cluster_ids):
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(cluster_ids == c) for c in np.unique(cluster_ids)]
    return [np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))]) for _ in range(B)]


def prf(y, yhat):
    tp, fp, fn = int((y & yhat).sum()), int((~y & yhat).sum()), int((y & ~yhat).sum())
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def exp_cum(conf, v):
    o = np.argsort(-conf, kind="stable")
    c, vv = conf[o], np.asarray(v, float)[o]
    _, start, cnt = np.unique(-c, return_index=True, return_counts=True)
    return np.cumsum(np.repeat(np.add.reduceat(vv, start) / cnt, cnt))


def aurc_tie(conf, ok):
    k = np.arange(1, len(ok) + 1)
    return float(((k - exp_cum(conf, ok)) / k).mean())


det = {m: tsv(f"detection__{m}.tsv") for m in MODELS}
assert (det["jev"].pair_id.values == det["d3u"].pair_id.values).all()
find = clusterer(zip(det["jev"].pmid_1, det["jev"].pmid_2))
cl_det = np.array([find(a) for a in det["jev"].pmid_1])
y = (det["jev"].gold_label == POSITIVE).values
idx_det = boot_sets(cl_det)
OUT["data"] = {
    "detection_n": len(y),
    "detection_pos": int(y.sum()),
    "detection_neg": int((~y).sum()),
    "detection_pmids": int(len(set(det["jev"].pmid_1) | set(det["jev"].pmid_2))),
    "detection_clusters": int(len(np.unique(cl_det))),
    "largest_cluster_pairs": int(pd.Series(cl_det).value_counts().max()),
}


def det_stats(m, ix):
    d = det[m]
    p, yy, pr = d.p_contra.values[ix], y[ix], (d.pred.values[ix] == POSITIVE)
    conf, ok = np.maximum(p, 1 - p), pr == yy
    P, Rc, F = prf(yy, pr)
    return {
        "precision": P, "recall": Rc, "f1": F, "accuracy": ok.mean(),
        "auroc": jevlib.auroc(p.tolist(), yy.astype(int).tolist()),
        "aurc": aurc_tie(conf, ok),
        "ece": jevlib.ece_binary(p.tolist(), yy.astype(int).tolist()),
        "brier": float(((p - yy) ** 2).mean()),
    }


full = np.arange(len(y))
dstat = {m: det_stats(m, full) for m in MODELS}
dboot = {m: [det_stats(m, ix) for ix in idx_det] for m in MODELS}
for m in MODELS:
    a = binary_prf(det[m].gold_label, det[m].pred)
    assert abs(a["f1"] - dstat[m]["f1"]) < 1e-9 and abs(a["precision"] - dstat[m]["precision"]) < 1e-9
    OUT[f"detection_{m}"] = {k: {"est": float(v), "ci": ci([b[k] for b in dboot[m]])} for k, v in dstat[m].items()}
    OUT[f"detection_{m}"]["counts"] = {k: int(a[k]) for k in ("tp", "fp", "fn", "tn")}
    OUT[f"detection_{m}"]["pair_bootstrap_f1_ci_upstream"] = list(map(float, bootstrap_f1_ci(det[m].gold_label, det[m].pred)))

OUT["detection_diff_jev_minus_d3u"] = {
    k: {"est": dstat["jev"][k] - dstat["d3u"][k],
        "ci": ci([a[k] - b[k] for a, b in zip(dboot["jev"], dboot["d3u"])])}
    for k in ("f1", "precision", "recall", "accuracy", "auroc", "aurc", "ece", "brier")
}
cj, cd = det["jev"].pred.values == det["jev"].gold_label.values, det["d3u"].pred.values == det["d3u"].gold_label.values
pj, pd_ = det["jev"].pred.values == POSITIVE, det["d3u"].pred.values == POSITIVE
po, pe = (pj == pd_).mean(), pj.mean() * pd_.mean() + (1 - pj.mean()) * (1 - pd_.mean())
OUT["detection_agreement"] = {
    "label_agreement": float(po), "cohen_kappa": float((po - pe) / (1 - pe)),
    "jev_right_d3u_wrong": int((cj & ~cd).sum()), "jev_wrong_d3u_right": int((~cj & cd).sum()),
    "mcnemar_exact_p_naive": jevlib.mcnemar_exact(int((cj & ~cd).sum()), int((~cj & cd).sum())),
    "both_wrong": int((~cj & ~cd).sum()),
}
OUT["jev_p_contra_distinct_values"] = int(det["jev"].p_contra.nunique())
OUT["jev_p_contra_share_exact_0_or_1"] = float(det["jev"].p_contra.isin([0.0, 1.0]).mean())

ref = pd.read_csv(os.path.join(HERE, "baseline", "paper_reference.csv"), comment="#")
ref["det_best_f1"] = ref[["cf_f1", "dc_f1"]].max(axis=1)
OUT["paper_reference"] = ref[["model", "tier", "cf_p", "cf_r", "cf_f1", "dc_p", "dc_r", "dc_f1", "det_best_f1"]].to_dict(orient="records")

cmp = []
for _, r in ref.iterrows():
    row = {"model": r.model, "det_best_f1": float(r.det_best_f1)}
    for m in MODELS:
        row[f"{m}_det_diff"] = {"est": dstat[m]["f1"] - r.det_best_f1, "ci": ci([b["f1"] - r.det_best_f1 for b in dboot[m]])}
    cmp.append(row)
OUT["vs_paper"] = cmp

rep = {}
for m in MODELS:
    a = det[m].merge(tsv(f"detection__{m}_limit200_rep1.tsv"), on="pair_id", suffixes=("", "_r"))
    ya = (a.gold_label == POSITIVE).values
    rep[m] = {
        "det_n": len(a),
        "det_label_agreement": float((a.pred == a.pred_r).mean()),
        "det_abs_dp_median": float((a.p_contra - a.p_contra_r).abs().median()),
        "det_abs_dp_max": float((a.p_contra - a.p_contra_r).abs().max()),
        "det_f1_run1": prf(ya, (a.pred == POSITIVE).values)[2],
        "det_f1_run2": prf(ya, (a.pred_r == POSITIVE).values)[2],
    }
OUT["repeatability"] = rep
with open(os.path.join(RES, "rep1_started_utc.txt")) as fh:
    OUT["repeatability_started_utc"] = fh.read().strip()

use = {}
for fn in sorted(f for arm in ("jev", "d3u") for f in os.listdir(os.path.join(RUNS, arm))):
    mt = re.match(r"log_detection__(jev|d3u)(_rep1)?\.txt$", fn)
    if mt:
        with open(os.path.join(RUNS, mt.group(1), fn)) as fh:
            line = [ln for ln in fh if ln.startswith("USAGE")][-1]
        use[fn[4:-4]] = ast.literal_eval(line.split(" ", 1)[1].split(" tokens->")[0])
OUT["usage"] = use
OUT["price_per_mtok_usd_jev"] = jevlib.PRICE_PER_MTOK

with open(os.path.join(RES, "metrics.json"), "w") as fh:
    json.dump(OUT, fh, indent=1, default=float)

f3 = "{:.3f}".format
mac = []


def M(name, val):
    mac.append(f"\\newcommand{{\\{name}}}{{{val}}}")


def cis(d):
    return f"{f3(d['ci'][0])}--{f3(d['ci'][1])}"


REFTAG = {
    "Ministral-3B": "Ministral", "Gemma-3-4B": "GemmaFour", "Llama-3.1-8B": "LlamaEight",
    "Gemma-3-12B": "GemmaTwelve", "Gemma-3-27B": "GemmaTwentySeven", "Qwen3-32B": "Qwen",
    "Llama-3.3-70B": "LlamaSeventy", "Claude-Haiku-4.5": "Haiku",
    "Claude-Sonnet-4.5": "Sonnet", "GPT-5.5": "GptFiveFive", "GPT-4.1-nano": "Nano",
}

for m, tag in (("jev", "Jev"), ("d3u", "Dthree")):
    D = OUT[f"detection_{m}"]
    for k, nm in (("f1", "F"), ("precision", "P"), ("recall", "R"), ("accuracy", "Acc"), ("auroc", "Auroc"), ("aurc", "Aurc"), ("ece", "Ece"), ("brier", "Brier")):
        M(f"det{nm}{tag}", f3(D[k]["est"]))
        M(f"det{nm}CI{tag}", cis(D[k]))
    M(f"detPairCI{tag}", f"{f3(D['pair_bootstrap_f1_ci_upstream'][0])}--{f3(D['pair_bootstrap_f1_ci_upstream'][1])}")
    R_ = rep[m]
    M(f"repAgree{tag}", f"{100*R_['det_label_agreement']:.1f}")
    M(f"repDp{tag}", f"{R_['det_abs_dp_median']:.3f}")
    M(f"repDpMax{tag}", f"{R_['det_abs_dp_max']:.2f}")
for k, nm in (("f1", "F"), ("auroc", "Auroc"), ("aurc", "Aurc"), ("accuracy", "Acc"), ("ece", "Ece"), ("brier", "Brier"), ("precision", "P"), ("recall", "R")):
    d = OUT["detection_diff_jev_minus_d3u"][k]
    M(f"diffDet{nm}", f"{d['est']:+.3f}")
    M(f"diffDet{nm}CI", f"{d['ci'][0]:+.3f} to {d['ci'][1]:+.3f}")
for r in cmp:
    tag = REFTAG[r["model"]]
    for m, mt in (("jev", "Jev"), ("d3u", "Dthree")):
        dd = r[f"{m}_det_diff"]
        M(f"vsDet{mt}{tag}", f"{dd['est']:+.3f}")
        M(f"vsDetCI{mt}{tag}", f"{dd['ci'][0]:+.3f} to {dd['ci'][1]:+.3f}")
for k, v in OUT["data"].items():
    M("data" + "".join(w.capitalize() for w in k.split("_")), v)
for _, r in ref.iterrows():
    M(f"refDet{REFTAG[r.model]}", f3(r.det_best_f1))
M("bootB", B)
with open(os.path.join(RES, "macros.tex"), "w") as fh:
    fh.write("% generated by analyze.py - do not edit\n" + "\n".join(mac) + "\n")

print(json.dumps({k: OUT[k] for k in ("data", "detection_diff_jev_minus_d3u", "repeatability")}, indent=1, default=float))
print("wrote", RES)
