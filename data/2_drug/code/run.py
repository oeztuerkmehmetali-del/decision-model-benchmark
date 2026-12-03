"""Case 2 (DrugCon-Bench): typed decision models (Jev 1.13, d3-ultra) on binary drug-trial contradiction detection.

Usage (from data/2_drug/):  python3 code/run.py --model jev|d3u [--limit N] [--tag _rep1]
Writes <model>/detection__<model>.tsv (one row per pair, gold + probabilities) and prints metrics.
Decision rule fixed before any run: detection = argmax choice.
"""
import argparse, os, sys
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))  # data/2_drug
sys.path[:0] = [os.path.join(HERE, "..", "shared"), os.path.join(HERE, "code")]
MODELS = {"jev": ("https://api.typesafe.ai", "TYPESAFE_API_KEY", "jev-1.13.0"),
          "d3u": ("https://decision.vllm-sr.ai", "VLLM_SR_API_KEY", "vllm-sr/d3-ultra")}

DET_STATE = {"task": (
    "Decide whether two biomedical claims about the same drug-disease association present a contradiction, using "
    "counterfactual reasoning: assume Claim 1 is true and ask whether Claim 2's overall assessment of the drug for the "
    "disease still holds; then the reverse. A contradiction here is an apparent contradiction: the two claims give "
    "opposing overall assessments of the same drug for the same disease (effective vs. ineffective, beneficial vs. "
    "harmful, safe vs. unsafe); it need not be a strict logical impossibility. A contradiction may be partial: if one "
    "subclaim opposes the other claim, the pair is contradictory even if other parts agree. Do NOT dismiss a "
    "contradiction merely because the studies differ in outcome, patient subgroup, dose, duration, timing, comparator "
    "or study design.")}


def det_q(r, positive="Contradiction exists", negative="Claims can coexist"):
    criteria = {
        positive: "The overall assessments of the drug for the disease oppose each other, fully or in part.",
        negative: "The claims concern different drugs or diseases, express the same overall direction, or make no clear assessment of the drug-disease association.",
    }
    return DET_STATE, {"pair": {"type": "choice", "criteria": criteria,
                                "instructions": f"Claim 1: {r.claim_1}\nClaim 2: {r.claim_2}"}}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--model", choices=MODELS, required=True)
    a.add_argument("--limit", type=int, default=0)
    a.add_argument("--workers", type=int, default=4)
    a.add_argument("--tag", default="", help="suffix for cache + output; a new tag forces fresh API answers (repeatability run)")
    a = a.parse_args()
    os.environ["TYPESAFE_BASE_URL"], os.environ["JEV_KEY_ENV"], model_id = MODELS[a.model]
    import jevlib  # noqa: E402
    from drugcon.evaluation import POSITIVE, NEGATIVE, binary_prf, bootstrap_f1_ci  # noqa: E402

    f = os.path.join(HERE, "input", "eval_sets", "detection.csv")
    d = pd.read_csv(f)
    if a.limit:
        d = d.sample(n=a.limit, random_state=0).reset_index(drop=True)
    os.makedirs(os.path.join(HERE, a.model), exist_ok=True)
    resps = jevlib.ask_many([det_q(r, POSITIVE, NEGATIVE) for r in d.itertuples()],
                            cache=os.path.join(HERE, a.model, f"cache_{a.model}{a.tag}.jsonl"), workers=a.workers, model=model_id)
    tag = f"detection__{a.model}" + (f"_limit{a.limit}" if a.limit else "") + a.tag
    ans = [r["answers"]["pair"] for r in resps]
    d["p_contra"] = [x["probabilities"][POSITIVE] for x in ans]
    d["pred"] = [x["choice"] for x in ans]
    m = binary_prf(d.gold_label, d.pred)
    lo, hi = bootstrap_f1_ci(d.gold_label, d.pred)
    print(f"{model_id} detection n={m['n']} P {m['precision']:.3f} R {m['recall']:.3f} F1 {m['f1']:.3f} [{lo:.3f},{hi:.3f}] acc {m['accuracy']:.3f}  tp/fp/fn/tn {m['tp']}/{m['fp']}/{m['fn']}/{m['tn']}")
    cols = ["pair_id", "pmid_1", "pmid_2", "gold_label", "pred", "p_contra"]
    d[cols].to_csv(os.path.join(HERE, a.model, f"{tag}.tsv"), sep="\t", index=False)
    print("USAGE", jevlib.USAGE, f"tokens->cost at Jev price ${jevlib.cost_usd():.4f}")


if __name__ == "__main__":
    main()
