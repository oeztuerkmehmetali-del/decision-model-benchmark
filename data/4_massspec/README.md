# Case 4: Mass spectrometry (PSM re-scoring; Fig. 5, Table 1)

**Question.** Does a zero-shot decision model (Jev 1.13, d3-ultra) accept as many correct peptide-spectrum matches (PSMs) at 1% estimated error as the trained re-scorer mokapot 0.10.0, on one PXD001468 HEK293 run (`b1931_293T_proteinID_11A`) searched with Sage 0.14.6 against a human + *Arabidopsis thaliana* (entrapment) + reversed-decoy database? Answer: no (Fig. 5, Table 1 row 5).

## 2. Decision-model task
Both models score all 46,191 PSMs of the Sage search (37,061 targets, 9,130 decoys), 16 PSMs per request, keyed `psm_0`..`psm_46190` in the order of the mokapot output files (targets descending by score, then decoys). Each question lists search-engine and fragment-ion features only (`code/psm_serializer.py`, variant `sage_rel_ev`; `code/serializer_test.py` checks allow-list hygiene). Answer = binary choice `yes`/`no` with probabilities; `p(yes)` ranks the matches. Ground truth is entrapment (*Arabidopsis*-only targets in `input/sage_ev.pin`).

| | Jev 1.13 | d3-ultra |
|---|---|---|
| model id | `jev-1.13.0` (`https://api.typesafe.ai/v1/systemone`) | `vllm-sr/d3-ultra` (same wire format) |
| script | `code/run_boundary.py --all --qtype choice --variant sage_rel_ev` | identical command & prompts |
| stored answers | `jev/boundary_jev_cache_tB_all_choice.jsonl` (2,887 requests), `jev/tB_all_choice.tsv` | `d3u/cache_tB_all_choice.jsonl` (2,887 requests), `d3u/tB_all_choice.tsv` |
| settings | none sent (no temperature, seed, or threshold) | same |

Exact first request and stored answers: `input/example_request_jev.json` and `input/example_request_d3u.json` (rebuilt by `python3 code/show_requests.py jev|d3u`).

## 3. Comparator
- `mokapot 0.10.0`: standard 30-feature run (`baseline/tB.mokapot.psms.txt`), 24-feature trained reader on Jev's input features (`baseline/tB_fm_ev.mokapot.psms.txt`), and mokapot with Jev or d3-ultra added (`jev/tBjev.mokapot.psms.txt`, `d3u/tBd3.mokapot.psms.txt`).
- Engine score reference: `ln(hyperscore)` from `input/sage_ev.pin`.

## 4. Reproduce offline (from `data/4_massspec/` unless stated)
1. Recompute main entrapment table (`compare/master_result.txt`): `python3 code/master_eval.py > compare/master_result.txt`
2. Verify exact first requests against caches: `python3 code/show_requests.py jev && python3 code/show_requests.py d3u`
3. Rebuild Fig. 5 and `figs/numbers.json["massspec"]` (from repo root): `python3 scripts/fig5_massspec.py`
4. Optional small-run subset retraining (requires `mokapot==0.10.0`): `python3 code/small_data.py > compare/small_data_result.txt`

Headline (`compare/master_result.txt`, accepted at 1% entrapment FDP): mokapot `27,047`; trained reader `27,071`; engine score `21,939` (`-18.9%`); Jev 1.13 `18,906` (`-30.1%`); d3-ultra `12,157` (`-55.1%`); mokapot + Jev `27,047`; mokapot + d3-ultra `27,021`.

## 5. Known gaps
- Sage CLI command line, mzXML conversion, UniProt release date, and Jev call dates were not recorded; stored Sage outputs and PIN files serve as inputs.
- `mokapot 0.10.0` is not bit-reproducible across reruns with `--seed 1`; stored `compare/small_data.tsv` is the 2026-11-26 run.
- Raw spectra (`b1931.mzXML`, `b1931.ms2.mzML`) are hosted on the GitHub `data-v1` release (`sh input/fetch.sh`) and are not required for offline reproduction.
