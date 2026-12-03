"""Case 4 (Mass spectrometry): score Sage PSMs with a pretrained decision model (Jev 1.13 or d3-ultra).

python3 code/run_boundary.py --all --qtype choice --variant sage_rel_ev \
    --pin input/sage_nopep.pin --evidence input/evidence.tsv \
    --mok baseline/tB.mokapot.psms.txt --mok-decoy baseline/tB.mokapot.decoy.psms.txt \
    --out jev/tB_all_choice.tsv   (paths relative to the case folder)
The model sees allow-listed search-engine and fragment-ion features only (psm_serializer.py).
"""
import argparse, os, sys
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "shared"))  # shared model client: paper/data/shared/jevlib.py
import jevlib  # noqa: E402
import psm_serializer as ps  # noqa: E402


def read_pin(path):
    """PIN rows may carry extra tab-separated protein columns -> split on header width only."""
    with open(path) as f:
        hdr = f.readline().rstrip("\n").split("\t")
        rows = [dict(zip(hdr, line.rstrip("\n").split("\t", len(hdr) - 1))) for line in f]
    return pd.DataFrame(rows)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--pin", required=True); a.add_argument("--mok", required=True)
    a.add_argument("--mok-decoy", required=True); a.add_argument("--out", required=True)
    a.add_argument("--qlo", type=float, default=0.005); a.add_argument("--qhi", type=float, default=0.05)
    a.add_argument("--batch", type=int, default=16); a.add_argument("--limit", type=int, default=0)
    a.add_argument("--variant", default="sage_rel_ev", choices=ps.VARIANTS)
    a.add_argument("--evidence", default=None); a.add_argument("--cache", default=None)
    a.add_argument("--all", action="store_true", help="score every PSM (targets+decoys), global buckets")
    a.add_argument("--qtype", default="choice", choices=("noul", "choice"))
    a.add_argument("--seed", type=int, default=0, help="replicate k>0: shuffle PSM order so batch contexts differ")
    a = a.parse_args()
    a.cache = a.cache or os.path.join(HERE, "..", "jev", f"boundary_jev_cache_{a.variant}.jsonl")

    pin = read_pin(a.pin); pin["SpecId"] = pin["SpecId"].astype(str)
    if a.evidence:
        pin = pin.merge(pd.read_csv(a.evidence, sep="\t").rename(columns={"psm_id": "SpecId"}).astype({"SpecId": str}), on="SpecId", how="left")
    pin = pin.drop_duplicates("SpecId").set_index("SpecId")
    t = pd.read_csv(a.mok, sep="\t"); t["is_decoy"] = 0
    d = pd.read_csv(a.mok_decoy, sep="\t"); d["is_decoy"] = 1
    m = pd.concat([t, d], ignore_index=True)
    m["SpecId"] = m["SpecId"].astype(str)
    m = m.rename(columns={"mokapot score": "score", "mokapot q-value": "q"})[["SpecId", "ScanNr", "score", "q", "is_decoy"]]
    s_hi = t["mokapot score"][t["mokapot q-value"] <= a.qlo].min()
    s_lo = t["mokapot score"][t["mokapot q-value"] <= a.qhi].min()
    band = m.reset_index(drop=True) if a.all else m[(m.score >= s_lo) & (m.score < s_hi)].reset_index(drop=True)
    if a.limit:
        band = band.sample(n=min(a.limit, len(band)), random_state=0).reset_index(drop=True)
    if a.seed:
        band = band.sample(frac=1, random_state=a.seed).reset_index(drop=True)
    print(f"band score [{s_lo:.3f},{s_hi:.3f}): {len(band)} PSMs "
          f"({int((band.is_decoy == 0).sum())} T / {int(band.is_decoy.sum())} D)", file=sys.stderr)

    feats = pin.loc[band.SpecId]
    ref = {"band": {k: sorted(feats[k].astype(float))
                    for k in [k for k, *_ in ps.SAGE_FEATURES] + [k for k, *_ in ps.EVIDENCE_FEATURES]
                    if k in feats}}

    items, ids = [], []
    for b in range(0, len(band), a.batch):
        chunk = [(i, feats.iloc[i]) for i in range(b, min(b + a.batch, len(band)))]
        items.append((ps.STATE, ps.build_questions(chunk, ref, variant=a.variant, qtype=a.qtype)))
        ids.append([i for i, _ in chunk])
    resps = jevlib.ask_many(items, cache=a.cache, workers=4)

    p, yes = {}, {}
    for idx, r in zip(ids, resps):
        for i in idx:
            ans = r["answers"][f"psm_{i}"]
            p[i] = ans["noul"] if a.qtype == "noul" else ans["probabilities"]["yes"]
            if a.qtype == "choice":
                yes[i] = int(ans["choice"] == "yes")
    band["jev_p"] = [p[i] for i in range(len(band))]
    if yes:
        band["jev_yes"] = [yes[i] for i in range(len(band))]
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    band.to_csv(a.out, sep="\t", index=False)
    print(f"requests={jevlib.USAGE['requests']} cache_hits={jevlib.USAGE['cache_hits']} "
          f"tokens={jevlib.USAGE['input_tokens']} cost=${jevlib.cost_usd():.4f} -> {a.out}")


if __name__ == "__main__":
    main()
