# RCT-Reviewer Validation Harness v4.0

[![Version](https://img.shields.io/badge/version-v4.0-8A2BE2)](https://github.com/RCT-Reviewer/Validation/releases/tag/v4.0)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.22260983.svg)](https://doi.org/10.5281/zenodo.22260983)

**Harness version v4.0** — aligned with **RCT-Reviewer v4.0**.

This suite validates RCT-Reviewer v4.0 against the original RobotReviewer code (2022 master snapshot, `robotreviewer-master`). It has five tiers: predictive validity on the Clinical Hedges benchmark, RCT screening ensemble ablation/reproduction (with the original CNN executed live via a NumPy forward pass of its HDF5 weights), Risk-of-Bias implementation fidelity on identical text, parser throughput on a 1,000-PDF corpus, and external human-referenced Risk-of-Bias validation against Tian et al. (2024) including parser and PDF-source arms.

Scope notes:

- **Same original models, same inherited metrics:** RCT-Reviewer loads the original RobotReviewer model weights. Published Risk-of-Bias accuracy (~71.0%) and supporting-text precision/recall (~87% / ~90%) are therefore inherited unchanged **(same)**; Tier C verifies 6,018/6,018 identical RoB judgements. The full screening ensemble (SVM+CNN+ptyp) is validated separately in Tiers A/B.
- The original `RCTRobot` screening classifier uses an SVM+CNN+ptyp ensemble. TensorFlow 1.x cannot be run directly, but the ten original CNN HDF5 models are executed live in Tier B using `cnn_runner.py` (a NumPy forward pass over the original weights), alongside the original SVM via the shim. Stored 2016 ensemble outputs are kept as a drift reference.
- `BiasRobot` (the Risk-of-Bias model) is SVM-based in both the original and refactored code. Tier C and the Tier E control compare the complete original and refactored RoB models on identical text. They test implementation fidelity, not PDF extraction.
- Tier D is a throughput and lexical check, not an extraction-accuracy benchmark. Tier E includes a separate parser check that runs both BiasRobot implementations on PyMuPDF text and on text from a second parser (GROBID if a local server is available, or `pdfminer.six`) for the same PMC PDFs.

## Directory Structure

- `RCT-Reviewer/` - refactored tool under test (Python 3.12/3.13).
- `robotreviewer-master/` - original repository at commit `9a27819` (2022-06-24), the reference implementation.
- `validation_shim.py` - compatibility shim that runs the original code inside the modern venv without editing either repository.
- `cnn_runner.py` - NumPy forward pass for the ten original CNN HDF5 models (no TensorFlow needed).
- `fetch_corpus.py` - downloads recent open-access RCT PDFs from Europe PMC, filtered by RCT-Reviewer's own SVM.
- `evaluate.py` - Tiers A-D: benchmark, ablation, RoB implementation fidelity, parser throughput.
- `evaluate_tian.py` - Tier E: human-referenced validation, implementation control, parser/source check.
- `corpus/` - 1,000-PDF corpus (PDFs are not redistributed; `metadata.csv` is tracked).
- `tian_corpus/` - Tier E open-access PDFs (not redistributed).
- `reference_data/tian_rob.xlsx` - snapshot of the Tian et al. (2024) OSF reference dataset.
- `validation_results/` - Tiers A-D outputs: `report.md`, per-tier CSV/JSON, figures in PNG + SVG + PDF.
- `validation_results_tian/` - Tier E outputs: `tian_report.md`, agreement/control/parser CSVs, figures.
- `requirements.txt` - Python dependencies.

## Environment

See `validation_results/provenance.json` and `validation_results_tian/tian_parser_provenance.json` for the exact versions used for the latest run. The latest verification used Python 3.13.11, numpy 2.5.5, scipy 1.18.1, scikit-learn 1.10.0, spaCy 3.8.21 (`en_core_web_sm` 3.8.0), PyMuPDF 2.2, pandas 2.3.3, statsmodels 0.15.0, matplotlib 3.11.x, seaborn 0.13.x, openpyxl, and pdfminer.six 20260107 for the parser check.

## How to Run

1. Clone this repository.

```bash
git clone https://github.com/RCT-Reviewer/Validation.git
cd Validation
```

2. Put the two upstream repositories at the paths expected by the scripts.

```bash
git clone https://github.com/aurumz-rgb/RCT-Reviewer.git RCT-Reviewer
(cd RCT-Reviewer && git lfs pull)

git clone https://github.com/ijmarshall/robotreviewer.git robotreviewer-master
```

The shim loads weights from `RCT-Reviewer/data` and verifies them against the original repository's Git LFS object hashes, so `robotreviewer-master` only needs its code and test fixtures (not its own LFS weights).

3. Create a virtual environment and install dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

The parser check uses `pdfminer.six` (included in `requirements.txt`).

4. Obtain the 1,000-PDF corpus. PDFs are not redistributed in this repository because of publisher licensing. Three options are supported:

- Restricted Zenodo archive (exact PDFs used here): see `https://doi.org/10.5281/zenodo.22260256` and unzip into `corpus/`.
- Rebuild 1:1 from audited metadata: `python fetch_corpus.py --pmcid-list corpus/metadata.csv` (about one hour; Europe PMC may rate-limit or challenge automated downloads).
- Fresh query: `python fetch_corpus.py --target 1000` gives a comparable but not paper-identical corpus. Tiers A/B/C do not depend on the corpus; Tier D statistics are descriptive.

5. Run Tiers A-D.

```bash
python evaluate.py --tier all --corpus-dir corpus
```

For individual tiers: `--tier A`, `--tier B`, `--tier C`, `--tier D`. Use `--limit N` only for smoke tests; it overwrites the normal outputs.

6. Run Tier E (human-referenced validation).

```bash
python evaluate_tian.py --unpaywall-email YOUR_EMAIL
python evaluate_tian.py --phase compare
python evaluate_tian.py --phase control
```

The first command runs resolve -> pmcid -> download -> expand -> analyze -> compare. The compare phase writes `tian_report.md`, `tian_agreement.csv`, and the per-domain concordance figure. The control phase runs the original BiasRobot on the identical PyMuPDF text that RCT-Reviewer judged. It is an implementation check only; it holds parser and source fixed.

7. Run the parser check (optional, recommended). This re-parses the same PMC PDFs with a second parser and runs both BiasRobot implementations on both texts.

With `pdfminer.six` (pip-installable, no server required):

```bash
python evaluate_tian.py --phase parser --parser pdfminer --workers 4
python evaluate_tian.py --phase parser_compare
```

With a local GROBID service (for the original parser family):

```bash
python evaluate_tian.py --phase parser --parser grobid --grobid-url http://localhost:8070
python evaluate_tian.py --phase parser_compare
```

`--phase parser` resumes from cached text in `tian_parser_cache/` (ignored by git) and existing rows. The parser phase uses a separate provenance file and writes `tian_parser_check.csv`, `tian_parser_text.csv`, `tian_parser_summary.json`, and `figure_tier_e_parser_source.*`; `parser_compare` appends the decomposition to `tian_report.md`.

**Trial PDFs for Tier E:** the exact open-access PDFs used are in the restricted Zenodo archive `https://doi.org/10.5281/zenodo.22286385`; place them in `tian_corpus/` or let the download phases fetch open-access copies. Europe PMC render endpoints may require a browser-like client in some environments; the scripts cache PDFs and resume.

**Runtime (M1 Pro, reference runs):** Tiers A+B about 6 min; Tier C about 70 min over 1,003 documents; Tier D about 35 min over 1,000 PDFs; Tier E resolve/download/analyze 1.5-2.5 h network-bound; parser check about 15-30 min depending on parser and workers.

## Complete end-to-end reproduction (all tiers, figures, CSVs, reports)

Run these commands from the repository root after steps 1-3 above. The PDF corpora are
not tracked in git (publisher licensing); place the exact PDFs from the restricted
Zenodo archives (`corpus/` from `10.5281/zenodo.22260256`, `tian_corpus/` from
`10.5281/zenodo.22286385`) before running, or rebuild them with the fetch commands
described in steps 4 and 6.

```bash
# Fresh environment
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm

# Tiers A-D: benchmark, live CNN/ptyp ablation, RoB fidelity, parser throughput.
# This regenerates all Tier A-D figures (PNG/SVG/PDF), CSVs, JSON, provenance.json,
# master_summary.csv and validation_results/report.md.
python evaluate.py --tier all --corpus-dir corpus

# Tier E: human-referenced validation (n=331), implementation control, and parser check.
python evaluate_tian.py --unpaywall-email YOUR_EMAIL
python evaluate_tian.py --phase compare
python evaluate_tian.py --phase control
python evaluate_tian.py --phase parser --parser pdfminer --workers 4
python evaluate_tian.py --phase parser_compare
```

Do not use `--limit` for final numbers; it is for smoke tests and overwrites outputs
with a subset. Use `--tier all` once for a complete Tier A-D run. Running only one
`--tier` writes only that tier's outputs and can leave `master_summary.csv` partial.

Expected artifacts:

- Tiers A-D: `validation_results/report.md`, `master_summary.csv`, `provenance.json`,
  `tier_ab_records.csv`, `tier_ab_summary.json`, `tier_c_domain_comparisons.csv`,
  `tier_c_summary.json`, `tier_d_documents.csv`, `tier_d_keyword_hits.csv`,
  `tier_d_summary.json`, `tier_d_grobid_case.json`, and figures
  `figure_tier_a_confusion_matrix.*`, `figure_tier_a_calibration.*`,
  `figure_tier_b_ablation.*`, `figure_tier_d_keywords.*`, `figure_tier_d_scale.*`.
- Tier E: `validation_results_tian/tian_report.md`, `tian_agreement.csv`,
  `tian_control.csv`, `tian_rr_judgments.csv`, `tian_resolution.csv`,
  `tian_subset_characteristics.csv`, `tian_parser_check.csv`, `tian_parser_text.csv`,
  `tian_parser_summary.json`, `tian_parser_provenance.json`, and figures
  `figure_tier_e_human_concordance.*`, `figure_tier_e_parser_source.*`.

All figures are saved in **PNG + SVG + PDF** by `save_fig`.

## What Each Tier Tests

### Tier A - RCT screening predictive validity and execution fidelity

- **Ablation/comparison note:** Tier A reports the original SVM classifier tested alone for fidelity and ablation comparison. RCT-Reviewer itself runs the full SVM+CNN(+ptyp) ensemble; the default SVM+CNN and full SVM+CNN+ptyp ensemble results are reported below and in Tier B.
- Parses the Clinical Hedges MEDLINE benchmark (`pubmed_test.txt`) with the original parser and keeps records with both title and abstract (n = 751 after parsing 1,000 records / 926 unique PMIDs).
- **Label definition caveat:** Clinical Hedges ground truth (`hedges_is_rct=1`) requires a rigorous treatment RCT assessed from full text (original article, treatment purpose, random allocation, >=80% follow-up, analysis consistent with design), not merely any report of a randomised trial. RCT-Reviewer's production target is a broader RCT-report screening task; some benchmark disagreements reflect this scope difference.
- Scores each record with the refactored `RCTRobot` (`svm`, balanced threshold) and computes sensitivity, specificity, accuracy, PPV, NPV, F1, Cohen's kappa (Wilson CIs for proportions, 10,000-resample bootstrap for F1/kappa), ROC AUC, and Brier score.
- Calibration diagnostics use 5-fold stratified out-of-fold Platt scaling: each held-out record is calibrated by a logistic model fit on the other folds. In-sample Platt Brier is retained as a reference only.
- Implementation gate: max |score difference| < 1e-9 between the refactored classifier and the original `RCTRobot` executed via the shim with the SVM component alone as an ablation check (`ensemble_type='svm'`, comparison configuration only, not the deployed pipeline). The refactored scores match the executed original exactly (max |delta| = 0.0). Against the stored original outputs from the 2016 environment, three decisions differ (max |delta| = 0.093), attributable to scikit-learn version drift.

### Tier B - RCT screening classifier ablation

- The deployed original `RCTRobot` uses SVM+CNN+ptyp. Tier B executes the original CNN live via `cnn_runner.py` (10 original HDF5 models, NumPy forward pass) plus the original SVM and ptyp features on the same 751 records, and compares both the refactored SVM-classifier-alone ablation arm (we also tested the original SVM classifier alone) and the refactored tool's default SVM+CNN ensemble against live and stored ensemble outputs. The SVM-classifier-alone arm is an ablation comparison only; RCT-Reviewer itself runs the full SVM+CNN(+ptyp) ensemble.
- Reports per-arm sensitivity, specificity, F1, kappa; paired bootstrap 95% CIs for SVM-alone ablation minus full ensemble (live and stored); McNemar exact tests; stored and live transition counts; and agreement between live CNN/full-ensemble outputs and stored 2016 outputs.
- Live NumPy CNN vs stored 2016 CNN scores: Pearson r = 0.9979, decision agreement 99.2% (κ 0.984). Live full ensemble vs stored full ensemble: decision agreement 99.5% (κ 0.989). The residual drift is from tokenization/precision differences between the 2016 and current stacks.
- The reported ablation cost is real and statistically significant. No equivalence or non-inferiority margin was pre-specified, so Tier B quantifies the loss rather than claiming equivalence. Both CNN and ptyp contribute; the stored transition counts show the CNN step contributes more of the net accuracy gain than the ptyp step.

### Tier C - Risk-of-Bias implementation fidelity

- Runs the original `BiasRobot` (via the shim) and the refactored `BiasRobot` over identical sentence lists extracted by the PyMuPDF parser from 1,003 documents (1,000 corpus PDFs plus bundled examples and a GROBID fixture abstract), covering 6 RoB domains.
- Performs a vectorizer equivalence probe on identical plain and interaction-tuple texts (14 probes).
- This tier tests classifier/vectorizer port fidelity only because both implementations see identical text. It is not an ablation of the RoB model (BiasRobot is SVM-based) and it does not test PDF parsing. Parser effects are covered by Tier D and the Tier E parser check.

### Tier D - parser throughput and lexical checks (descriptive)

- Parses the 1,000-PDF corpus with the new PyMuPDF parser and records status, pages, characters, sentences, and seconds per document.
- Reports keyword hit-rates of the top-3 highlighted evidence sentences per RoB domain against hand-written regex lexicons. Low hit rates are descriptive; they are not an extraction error rate and do not measure accuracy.
- Includes an n=1 PyMuPDF-vs-GROBID case on `example.pdf` where the stored GROBID parse recovers title tokens missing from the PyMuPDF text. This documents a genuine extraction gap and motivates the parser check in Tier E, not a claim that PyMuPDF extraction is equivalent to GROBID.

### Tier E - external human-referenced validation, control, and parser check

- Reference standard: Tian et al. (2024), Res Synth Methods 15(6):1111-1119; 1,955 RCTs with human-consensus RoB on 4 of the 6 domains (incomplete outcome data and selective reporting are absent from the reference dataset), plus the original RobotReviewer's deposited automatic labels on publisher PDFs.
- Evaluated subset: 331 of the 340 trials marked with a usable open-access PDF in the reference resolution (9 PDFs were unavailable in the local cache for this rerun; licensing and open-access availability select the subset). `tian_subset_characteristics.csv` reports differences from the remaining 1,624 reference trials (publication year, outcome type, domain low-risk prevalence, journal concentration).
- For each domain: concordance and Cohen's kappa vs human consensus (Wilson and bootstrap CIs), PPA/NPA, agreement with the original deposited labels, paired differences (concordance and kappa) between original deposited labels and RCT-Reviewer with bootstrap CIs, and McNemar exact tests on paired correctness.
- Control: the original BiasRobot runs on the identical PyMuPDF text that RCT-Reviewer judged. This checks implementation equivalence only.
- Parser check: the same PMC PDFs are parsed with a second parser (`pdfminer.six` or GROBID), and both original and refactored BiasRobot judge both texts. This yields parser arms on the same source PDFs, an implementation check on second-parser text, and a source contrast (original BiasRobot + second parser on PMC vs original deposited labels on publisher PDFs). The parser check uses a non-random 100-trial subset selected by cached secondary-parser availability; the old-parser arm covers 11 trials. It quantifies extraction sensitivity; it does not by itself fully isolate source from parser unless the secondary parser matches the original stack.

## Current Results

### Tiers A and B (n = 751 Clinical Hedges records)

- **Refactored tool default (SVM+CNN, no ptyp):** sensitivity 95.5 (93.1-97.1), specificity 94.8 (91.9-96.7), accuracy 95.2 (93.4-96.5), PPV 96.0 (93.6-97.5), NPV 94.3 (91.2-96.3), F1 0.957 (0.943-0.970), kappa 0.903 (0.871-0.932), ROC AUC 0.9817; agreement with stored 2016 SVM+CNN decisions 99.1% (98.1-99.5), kappa 0.981.
- **Refactored tool with ptyp metadata (SVM+CNN+ptyp):** sensitivity 98.1 (96.3-99.0), specificity 95.1 (92.2-97.0), accuracy 96.8 (95.3-97.8), PPV 96.3 (94.0-97.7), NPV 97.5 (95.2-98.7), F1 0.972 (0.960-0.982), kappa 0.935 (0.908-0.959), ROC AUC 0.9869 (stored 2016 full ensemble ROC AUC 0.9861); agreement with stored 2016 full ensemble 99.5% (98.6-99.8), kappa 0.989. Exact McNemar live full vs stored full p = 0.625: no evidence of superiority (drift/reproduction check).
- **Ablation experiment - original SVM classifier alone (comparison only; not the deployed pipeline):** sensitivity 94.1 (91.4-96.0), specificity 88.1 (84.2-91.2), accuracy 91.5 (89.3-93.3), PPV 91.1 (88.0-93.4), NPV 92.1 (88.5-94.6), F1 0.925 (0.906-0.943), kappa 0.826 (0.784-0.865), ROC AUC 0.9658, prevalence 56.2%.
- Brier score: 0.0680 with 5-fold out-of-fold Platt scaling; 0.0674 in-sample (reference only).
- Fidelity vs executed original RCTRobot (SVM-alone ablation): max |delta| = 0.0, agreement 100.0% (95% CI 99.5-100.0). vs stored 2016 outputs: max |delta| = 0.0925, decision agreement 99.6% (98.8-99.9), kappa 0.9918.
- Tier B: live SVM-alone ablation vs stored full ensemble agreement 92.5% (90.4-94.2), kappa 0.847; stored SVM-alone ablation vs stored full ensemble 92.7% (90.6-94.3), kappa 0.850.
- Arms vs Hedges: SVM-alone ablation live F1 0.925 (0.906-0.943), kappa 0.826 (0.784-0.865); stored SVM-alone ablation F1 0.925 (0.905-0.942), kappa 0.823 (0.780-0.862); SVM+CNN (no ptyp) F1 0.956 (0.942-0.969), kappa 0.900 (0.868-0.930); full SVM+CNN+ptyp stored F1 0.969 (0.957-0.980), kappa 0.930 (0.902-0.954); full ensemble live NumPy CNN F1 0.972 (0.960-0.982), kappa 0.935 (0.908-0.959).
- Live full NumPy CNN vs stored 2016 CNN outputs: Pearson r = 0.9979, decision agreement 99.2% (κ 0.984); live full ensemble vs stored full ensemble: decision agreement 99.5% (κ 0.989), mean |Δscore| = 0.188, max |Δscore| = 0.849.
- Live SVM-alone ablation minus live full ensemble: sensitivity -4.0 pp (-6.1 to -2.2), specificity -7.0 pp (-10.5 to -3.6), F1 -0.046 (-0.064 to -0.030), kappa -0.109 (-0.148 to -0.071).
- Live transitions: refactored SVM-alone ablation -> live full 54 flips (47 wrong->correct, 7 correct->wrong; net +40); stored full -> live full 4 flips (net +2).
- Stored ablation transitions: SVM-alone ablation -> SVM+CNN 40 flips (34 wrong->correct, 6 correct->wrong; net +28), SVM+CNN -> full 23 flips (17 wrong->correct, 6 correct->wrong; net +11), SVM-alone ablation -> full 55 flips (net +39).
- McNemar exact: live SVM-alone ablation vs stored full p = 2.57e-7; stored SVM-alone ablation vs full p = 8.07e-8; stored SVM-alone ablation vs SVM+CNN p = 8.36e-6; SVM+CNN vs full p = 0.0347; live SVM-alone ablation vs live full p = 2.29e-8; live full vs stored full p = 0.625 (not significant; no evidence of superiority). All p-values are exploratory and unadjusted for multiplicity; no primary endpoint was pre-specified.

### Tier C (1,003 documents x 6 domains = 6,018 comparisons)

- Judgement agreement 100.0% (95% CI 99.9-100.0), kappa 1.0000, max |sentence score delta| = 0.0, vectorizer matrices identical on 14/14 probes, all 4 weight files SHA-256 identical to the original repository.

### Tier D (1,000 PDFs)

- Parse success 1,000/1,000 (95% CI 99.6-100.0), median 1.57 s/PDF (IQR 1.26-1.95), time-length Pearson r = 0.97, maximum 4.05 s.
- Keyword hit-rates: random sequence generation 40.5%, allocation concealment 7.2%, blinding of participants/personnel 28.6%, blinding of outcome assessment 1.6%, incomplete outcome data 14.2%, selective reporting 4.5% (3,000 snippets per domain).
- n=1 PyMuPDF-vs-GROBID case: GROBID title token coverage 48.1%, abstract 70.0%; missing title tokens are absent from raw PyMuPDF text (font Unicode mapping gap).

### Tier E (331 Tian et al. trials, 4 domains)

- RCT-Reviewer vs human consensus: concordance 62.2/60.7/76.4/62.8% and kappa 0.25/0.21/0.49/0.13 (10,000-resample bootstrap CIs in `tian_agreement.csv`).
- Original deposited labels (publisher PDFs) vs human on the same trials: concordance 69.5/61.3/84.0/72.8%, kappa 0.39/0.24/0.60/0.31.
- Cross-source agreement: RCT-Reviewer (PMC + PyMuPDF) vs original deposited labels (publisher PDFs) 78.7% of domain judgements.
- Paired difference (original deposited minus RCT-Reviewer): concordance +7.3/+0.6/+7.6/+10.0 pp; kappa +0.141/+0.031/+0.110/+0.184; McNemar p = 0.0049/0.902/0.0041/0.0002.
- Control: original BiasRobot vs RCT-Reviewer on identical PyMuPDF text = 100.0% agreement (1,324/1,324 domain comparisons), with identical human kappa (0.25/0.21/0.49/0.13). This rules out implementation differences; it does not separate source from parser.
- Subset representativeness: evaluated trials have later median publication year (2013 vs 2010, p = 2.1e-19), lower human low-risk prevalence for blinding of outcome assessment (22.7% vs 30.0%, p = 0.0063), lower rate from NEJM/Lancet/JAMA (2.1% vs 19.8%), and different journal mix; full table in `tian_subset_characteristics.csv`.
- Parser check (n=100 trials, pdfminer.six 20260107 vs PyMuPDF on the same PMC PDFs): median token Jaccard 0.994 (IQR 0.932-0.999), 1.0% of documents below 0.8. Refactored BiasRobot label agreement between parsers was 93.0-98.0% across domains; pdfminer minus PyMuPDF concordance difference was -5.0 to +2.0 pp and kappa difference -0.088 to +0.018 (95% CIs mostly include 0; McNemar p = 0.125-1.0). Against deposited publisher labels, the secondary-parser PMC arm still shows higher publisher-PDF human concordance (deposited minus PMC concordance +6 to +14 pp, kappa +0.093 to +0.282; McNemar p = 0.004-0.31). Original and refactored BiasRobot agreed 100% on pdfminer text in an 11-trial subset (44 domain comparisons). Full section in `tian_report.md`; machine-readable summary in `tian_parser_summary.json`.

## Figures

All figures are saved in PNG + SVG + PDF by `save_fig`.

- `validation_results/figure_tier_a_confusion_matrix.*` - confusion matrix for the 751 Clinical Hedges records (397 TP, 25 FN, 39 FP, 290 TN).
- `validation_results/figure_tier_a_calibration.*` - reliability diagram on 5-fold out-of-fold Platt probabilities.
- `validation_results/figure_tier_b_ablation.*` - RCT screening comparison: SVM ablation (classifier alone) live, SVM+CNN refactored tool live, full ensemble stored, full ensemble live NumPy CNN.
- `validation_results/figure_tier_d_keywords.*` - keyword hit-rates by RoB domain (descriptive).
- `validation_results/figure_tier_d_scale.*` - parse time vs document length across 1,000 PDFs.
- `validation_results_tian/figure_tier_e_human_concordance.*` - RCT-Reviewer (open-access PMC, PyMuPDF) vs original deposited labels (publisher PDFs) against human consensus.
- `validation_results_tian/figure_tier_e_parser_source.*` - parser and source arms on the 100-trial parser subset.

## Limitations

- RCT-Reviewer is a continuation/port of the original repository; port fidelity is not an independent implementation verification.
- The original CNN is executed via a NumPy reimplementation of the original forward pass over the original HDF5 weights, not through the original TensorFlow 1.x runtime; it reproduces stored 2016 CNN/full-ensemble decisions at 99.2%/99.5% agreement, with residual drift due to tokenization/precision differences.
- Tier C and Tier E control hold extracted text fixed; they do not validate PDF parsing. Tier D is descriptive throughput/lexical checking, not extraction accuracy. The Tier E parser check quantifies parser sensitivity on a 100-trial subset with pdfminer.six as a secondary parser (the GROBID option is implemented but was not run here); full isolation of PDF source from parser still requires the original parser stack on the same PDFs.
- The 1,000-PDF Tier D corpus is self-selected by the tool's own SVM and includes trial protocols. The 331-trial Tier E subset is selected by open-access availability and differs from the full reference sample on year, outcome type, some domain prevalence, and journal mix.
- The calibration Brier score in Tier A is now out-of-fold, but the tool's production calibration artifact was not refit; calibration remains optimistic for deployment.
- No new RoB ground truth was collected; RoB validity transfers by weight identity and is evaluated against existing human labels.

## License and Attribution

GPL-3.0, matching both upstream repositories. The original RobotReviewer authors and model artifacts are credited in the manuscript and in the repository. RCT-Reviewer is an independent refactoring by a different team; all original evaluation claims belong to the original publications.
