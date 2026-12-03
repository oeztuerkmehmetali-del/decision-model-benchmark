"""Sage PIN row -> decision-model question text. Leakage-safe by construction (allow-list, not ban-list).

The model sees ONLY allow-listed Sage search-engine and fragment-ion features. Never serialized:
Label, SpecId, Proteins (decoy/species), Peptide (sequence), or any mokapot score/q/PEP.
"""
import bisect

STATE = {"task": ("Tandem-MS peptide-spectrum match (PSM) quality control. Each question describes one "
                  "database-search PSM by search-engine features only. Estimate the probability that the "
                  "PSM is a correct identification.")}

VARIANTS = ("sage_rel", "sage_rel_ev")

# Sage PIN columns (posterior_error dropped upstream: it is label-trained). (column, label, decimals)
SAGE_FEATURES = (("ln(hyperscore)", "ln hyperscore", 2), ("ln(delta_next)", "ln gap to next-best candidate (delta_next)", 2),
                 ("matched_peaks", "matched fragment peaks", 0),
                 ("longest_y_pct", "longest y run / peptide length", 2), ("ln(matched_intensity_pct)", "ln % of spectrum intensity matched", 2),
                 ("ln(-poisson)", "ln(-log10 Poisson score)", 2), ("fragment_ppm", "mean absolute fragment mass error (ppm)", 1),
                 ("ln(precursor_ppm)", "ln precursor mass error (ppm)", 2), ("sqrt(delta_rt_model)", "sqrt retention-time prediction error", 2),
                 ("scored_candidates", "candidate peptides scored for this spectrum", 0), ("peptide_len", "peptide length", 0),
                 ("missed_cleavages", "missed cleavages", 0))
EVIDENCE_FEATURES = (("top5_expl", "of the 5 most intense peaks explained by b/y ions", 0, 5), ("top10_expl", "of the 10 most intense peaks explained", 0, 10),
                     ("top20_expl", "of the 20 most intense peaks explained", 0, 20), ("tic_expl", "fraction of total ion current explained", 2, None),
                     ("b_frac", "fraction of possible b ions matched", 2, None), ("y_frac", "fraction of possible y ions matched", 2, None))
SAGE_HINT = (" Context: Sage search against a target-decoy database; only candidates near the 1% FDR cut-off are listed, so many are false."
             " A correct match usually explains the intense peaks of the spectrum with long contiguous b/y ladders (especially y);"
             " a false match typically matches many weak/noise peaks, scattered ions, few of the intense peaks. Buckets compare this PSM"
             " with the other listed PSMs (10 = highest). Answer with the probability that this PSM is correct.")


def decile(value, sorted_ref):
    """1..10 rank bucket of value within a label-free reference distribution (ascending list)."""
    return 1 + min(9, int(10 * bisect.bisect_left(sorted_ref, value) / max(1, len(sorted_ref))))


def describe(row, ref, variant="sage_rel_ev"):
    """Sage features (band-relative buckets) [+ fragment-ion evidence beyond the PIN]. Allow-list only."""
    if variant not in VARIANTS:
        raise ValueError(f"unsupported variant {variant!r}; expected one of {VARIANTS}")
    with_ev = variant.endswith("_ev")
    parts = []
    for k, label, nd in SAGE_FEATURES:
        if k in row:
            v = float(row[k]); parts.append(f"{label}={v:.{nd}f} (bucket {decile(v, ref['band'][k])}/10)")
    z = [c for c in ("z=2", "z=3", "z=4", "z=5", "z=6") if c in row and float(row[c]) == 1.0]
    if z:
        parts.append(f"charge={z[0][-1]}+")
    if with_ev:
        for k, label, nd, of in EVIDENCE_FEATURES:
            v = float(row[k]); b = f" (bucket {decile(v, ref['band'][k])}/10)" if k in ref["band"] else ""
            parts.append(f"{int(v)}/{of} {label}" if of else f"{label}={v:.{nd}f}{b}")
        parts.append(f"matched ion ladders (ordinals from the N-terminus for b, C-terminus for y): {row['ladder']}")
    return "; ".join(parts)


def build_questions(rows, ref, prefix="psm", variant="sage_rel_ev", qtype="choice"):
    """rows: list of (id, row). One question per PSM. qtype noul -> probability; choice -> yes/no verdict."""
    out = {}
    for i, r in rows:
        ins = "Is this PSM a correct identification? " + describe(r, ref, variant) + SAGE_HINT
        out[f"{prefix}_{i}"] = ({"type": "noul", "instructions": ins} if qtype == "noul"
                                else {"type": "choice", "instructions": ins, "criteria": {"yes": None, "no": None}})
    return out
