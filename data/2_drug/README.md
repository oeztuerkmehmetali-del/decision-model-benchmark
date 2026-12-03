# Case 2: Drug-trial claim contradictions (DrugCon-Bench; Fig. 3, Table 1)

Everything below is relative to `data/2_drug/`. Nothing outside the paper repository is needed.

## 1. Question
Does a pretrained decision model (Jev 1.13 or d3-ultra) detect contradictory drug-trial claim pairs as well as the eleven language models reported with DrugCon-Bench (Lan et al. 2026, medRxiv doi:10.64898/2026.11.11.26367856)?  
Metric: detection F1 on 1,731 pairs (542 contradictory, 217 PMID-connected clusters), 95% cluster bootstrap CI (`B = 2,000`, seed 0).

## 2. Decision-model task
- Models: `jev-1.13.0` (`https://api.typesafe.ai`, key `TYPESAFE_API_KEY`) and `vllm-sr/d3-ultra` (`https://decision.vllm-sr.ai`, key `VLLM_SR_API_KEY`).
- Settings: none sent; payload is strictly `{"model", "state", "questions"}` (`code/run.py`, `../shared/jevlib.py`).
- Decision rule (fixed before any run): argmax of the typed binary `choice` (`Contradiction exists` vs. `Claims can coexist`).
- Calls: 1,731 main detection pairs (`2026-11-20`) plus a fresh 200-pair repeat run (`random_state=0`, `compare/rep1_started_utc.txt`) per model. Caches (`jev/cache_jev*.jsonl`, `d3u/cache_d3u*.jsonl`) hold the exact 1,731 main + 200 repeat detection responses per model.
- Worked example: `input/worked_example.json` (rebuilt by `code/worked_example.py`).

## 3. Comparator
Eleven language models from Lan et al. 2026 Table 3 (`baseline/paper_reference.csv`, transcribed 2026-11-20 from medRxiv Table 3 image). Detection score per model is the better of its two prompt columns (`cf_f1`, `dc_f1`); highest is Claude-Sonnet-4.5 (`0.793`). Published values carry no sampling intervals and are treated as fixed scalars.

## 4. Reproduce offline (from `data/2_drug/` unless stated)
1. Verify file checksums and clean tree: `python3 code/manifest.py --check`
2. Rebuild `compare/metrics.json` and `compare/macros.tex`: `bash code/reproduce.sh --verify`
3. Rebuild worked example: `python3 code/worked_example.py`
4. Rebuild Fig. 3 and `figs/numbers.json["drug"]` (from repo root): `python3 scripts/fig3_drug.py`

## 5. Known gaps
- `baseline/paper_reference.csv` was hand-transcribed from the medRxiv Table 3 image.
- Fresh model calls require API keys and may drift (repeatability on 200 pairs: 99.5% label agreement for Jev, 100% for d3-ultra).
- `code/MANIFEST.json` hashes `../shared/jevlib.py`; updating `jevlib.py` requires rerunning `python3 code/manifest.py`.
