#!/usr/bin/env python3
"""Offline evaluation for Case 1 (Study screening): Jev 1.13 and d3-ultra vs ASReview LAB 3.0.8 (elas_u4)
on 39 SYNERGY+ systematic reviews (held-out test splits, 18,183 records, 577 eligible).

Reads only stored model answers, dev thresholds, frozen split, and ASReview baselines (no API calls).
Writes compare/screening_results.json. Run from data/1_screening/: python3 code/evaluate.py
"""
import json, statistics as st
import numpy as np

from layout import P  # noqa: E402
import jevlib         # noqa: E402
from sweep import sweep  # noqa: E402

TARGET = 0.95


def reads_to_level(labels, n_inc):
    found = 0
    for k, y in enumerate(labels, 1):
        found += y
        if found / n_inc >= TARGET:
            return k
    raise RuntimeError("target recall not reached")


def wss_from_reads(n, k):
    return (n - k) / n - (1 - TARGET)


def load_arm(split, dev_json, test_json, tau_json, revs):
    out = {}
    for rev in revs:
        sp = split[rev]
        dev_ids = sp["ids"]["dev"]
        test_ids = sp["ids"]["test"]
        dev_want, test_want = set(dev_ids), set(test_ids)
        dev = [(rid, r["answers"], r["label"]) for rid, r in dev_json[rev].items() if rid in dev_want]
        test = [(rid, r["answers"], r["label"]) for rid, r in test_json[rev].items() if rid in test_want]
        assert len(dev) == len(dev_ids) and len(test) == len(test_ids), (rev, len(dev), len(test))
        p = [a["include"]["noul"] for _, a, _ in test]
        y = [l for _, _, l in test]
        assert all(v is not None for v in p), rev
        tau = tau_json[rev]["tau"]
        assert sweep([(a["include"]["noul"], l) for _, a, l in dev])[0] == tau, rev
        n_test = len(y)
        n_inc = sum(y)
        caught = sum(1 for pv, yv in zip(p, y) if pv >= tau and yv == 1)
        reads_frozen = sum(1 for pv in p if pv >= tau)
        rec = caught / n_inc
        excl = (n_test - reads_frozen) / n_test
        out[rev] = {
            "ids": [rid for rid, _, _ in test],
            "n_dev": len(dev), "n_test": n_test, "n_inc_test": n_inc,
            "tau": tau,
            "oracle_wss": jevlib.wss_at_recall(p, y),
            "frozen_wss_achieved": excl - (1 - rec),
            "frozen_wss_nominal": excl - (1 - TARGET),
            "frozen_recall": rec,
            "frozen_caught": caught,
            "frozen_reads": reads_frozen,
        }
    return out


def paired_ci(a, b, revs):
    d = [round(a[r] - b[r], 12) for r in revs]
    lo, hi = jevlib.bootstrap_ci(st.median, d, n=10000, seed=0)
    return {
        "n": len(d),
        "median": st.median(d),
        "ci95_B10000_seed0": [lo, hi],
        "wins": sum(x > 0 for x in d),
        "losses": sum(x < 0 for x in d),
        "ties": sum(x == 0 for x in d),
    }


def main():
    revs = sorted(json.load(open(P("data/processed/reviews_union.json"))))
    assert len(revs) == 39, len(revs)
    split = json.load(open(P("data/processed/split.union.json")))["reviews"]
    asr = {r: json.load(open(P(f"runs/asreview/{r.lower()}_elas_u4.json"))) for r in revs}

    jev = load_arm(
        split,
        json.load(open(P("runs/jev/jev_dev.json"))),
        json.load(open(P("runs/jev/jev_test.json"))),
        json.load(open(P("runs/jev/dev_tau.union.json")))["reviews"],
        revs,
    )
    d3u = load_arm(
        split,
        json.load(open(P("runs/d3u/d3u_dev.json"))),
        json.load(open(P("runs/d3u/d3u_test.json"))),
        json.load(open(P("runs/d3u/dev_tau.d3u.json")))["reviews"],
        revs,
    )

    asr_full = {}
    per_review = {}
    for rev in revs:
        a = asr[rev]
        ids = jev[rev]["ids"]
        lab_map = {rid: r["label"] for rid, r in json.load(open(P("runs/jev/jev_test.json")))[rev].items() if rid in set(ids)}
        n_t, n_inc = jev[rev]["n_test"], jev[rev]["n_inc_test"]
        found = k_sub = 0
        for rid in a["full"]["order"]:
            if rid in lab_map:
                k_sub += 1
                found += lab_map[rid]
                if found / n_inc >= TARGET:
                    break
        w_full = wss_from_reads(n_t, k_sub)
        assert abs(w_full - a["test_from_full"]["wss95"]) < 1e-9, rev
        asr_full[rev] = w_full
        per_review[rev] = {
            "n_dev": jev[rev]["n_dev"],
            "n_test": n_t,
            "n_inc_test": n_inc,
            "asr_from_full": w_full,
            "jev_oracle": jev[rev]["oracle_wss"],
            "jev_tau": jev[rev]["tau"],
            "jev_frozen_achieved": jev[rev]["frozen_wss_achieved"],
            "jev_frozen_caught": jev[rev]["frozen_caught"],
            "jev_frozen_recall": jev[rev]["frozen_recall"],
            "d3u_oracle": d3u[rev]["oracle_wss"],
            "d3u_tau": d3u[rev]["tau"],
            "d3u_frozen_achieved": d3u[rev]["frozen_wss_achieved"],
            "d3u_frozen_caught": d3u[rev]["frozen_caught"],
            "d3u_frozen_recall": d3u[rev]["frozen_recall"],
        }

    def summarize(arm):
        return {
            "median_oracle_wss": st.median(v["oracle_wss"] for v in arm.values()),
            "median_frozen_wss_achieved": st.median(v["frozen_wss_achieved"] for v in arm.values()),
            "reviews_reaching_095": sum(v["frozen_recall"] >= TARGET for v in arm.values()),
            "relevant_caught": sum(v["frozen_caught"] for v in arm.values()),
            "relevant_total": sum(v["n_inc_test"] for v in arm.values()),
            "reads_frozen_total": sum(v["frozen_reads"] for v in arm.values()),
        }

    jev_o = {r: per_review[r]["jev_oracle"] for r in revs}
    d3u_o = {r: per_review[r]["d3u_oracle"] for r in revs}
    jev_f = {r: per_review[r]["jev_frozen_achieved"] for r in revs}
    d3u_f = {r: per_review[r]["d3u_frozen_achieved"] for r in revs}

    out = {
        "n_reviews": len(revs),
        "n_test_records": sum(v["n_test"] for v in per_review.values()),
        "n_test_eligible": sum(v["n_inc_test"] for v in per_review.values()),
        "asreview_full_median": st.median(asr_full.values()),
        "jev": summarize(jev),
        "d3u": summarize(d3u),
        "paired": {
            "jev_oracle_minus_asr_full": paired_ci(jev_o, asr_full, revs),
            "d3u_oracle_minus_asr_full": paired_ci(d3u_o, asr_full, revs),
            "d3u_oracle_minus_jev_oracle": paired_ci(d3u_o, jev_o, revs),
            "jev_frozen_minus_asr_full": paired_ci(jev_f, asr_full, revs),
            "d3u_frozen_minus_asr_full": paired_ci(d3u_f, asr_full, revs),
        },
        "per_review": per_review,
    }
    json.dump(out, open(P("results/screening_results.json"), "w"), indent=1)
    print("ok:", json.dumps({k: out[k] for k in ("n_reviews", "n_test_records", "n_test_eligible", "asreview_full_median", "jev", "d3u", "paired")}, indent=1))


if __name__ == "__main__":
    main()
