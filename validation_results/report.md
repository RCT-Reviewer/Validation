# RCT-Reviewer validation — automated results

Generated 2026-12-15T20:37:55. Python 3.13.11, numpy 2.5.5, scikit-learn 1.10.0, spaCy 3.8.21, PyMuPDF 2.2.

Weight provenance (SHA-256 of the exact files loaded by the tool):
- `bias/bias_doc_level.npz`: `233e706a323aefec…`
- `bias/bias_sent_level.npz`: `659f967020c115af…`
- `rct/rct_svm_weights.npz`: `965279af5307d5ed…`
- `rct/rct_model_calibration.json`: `37a167ecbf8fc178…`

**Weight identity vs the original repository: 4/4 files verified byte-identical** — RCT-Reviewer's weight files were hashed and compared against the original RobotReviewer repository's Git LFS object hashes (or direct hashes for non-LFS files). The published performance of the original system therefore attaches to exactly these artifacts.

## Tier A — RCT classifier on the Clinical Hedges benchmark (SVM-classifier-alone ablation check; not the deployed pipeline)

**Ablation note (comparison only):** This Tier A table reports the original SVM classifier tested alone for fidelity and ablation comparison. RCT-Reviewer itself runs the full SVM+CNN(+ptyp) ensemble; the full ensemble results are shown below and in Tier B.

n = 751 records (corpus parsed: 751); balanced threshold.

**Label definition caveat:** Clinical Hedges ground truth (`hedges_is_rct=1`) requires a rigorous treatment RCT assessed from full text (original article, treatment purpose, random allocation, >=80% follow-up, analysis consistent with design), not merely any report of a randomised trial. RCT-Reviewer's production target is a broader RCT-report screening task; some benchmark disagreements reflect this scope difference.

| metric | value (95% CI) |
|---|---|
| Sensitivity | 94.1 (91.4–96.0) |
| Specificity | 88.1 (84.2–91.2) |
| Accuracy | 91.5 (89.3–93.3) |
| PPV | 91.1 (88.0–93.4) |
| NPV | 92.1 (88.5–94.6) |
| F1 | 0.925 (0.906–0.943) |
| Cohen's kappa | 0.826 (0.784–0.865) |

Implementation fidelity vs stored original-model outputs:
- max |Δ score| = 9.253e-02, mean |Δ| = 1.519e-02, Pearson r = 0.999947
- decision agreement 99.6 (98.8–99.9), kappa 0.9918

- vs original reference code (2022 snapshot) executed in this environment (same SVM-alone ablation configuration as the refactored tool): max |Δ| = 0.000e+00, agreement 100.0 (99.5–100.0)

The max |Δ| of 9.3e-02 against the *stored* outputs reflects scikit-learn preprocessing/precision drift between the 2016 environment that generated them and this one; against the original code executed here in the same SVM-alone ablation configuration the scores are bit-identical (max |Δ| = 0.0), and decisions agree 99.6% with the stored outputs. Scope: this executed comparison validates the shared SVM component. The original CNN ensemble is executed live in Tier B via a NumPy forward pass of the original HDF5 weights (no TensorFlow required).

**Advanced statistics:**
- ROC AUC (SVM-alone ablation baseline): 0.9658 (rank-based; unaffected by the SVM score's arbitrary scale)
- ROC AUC (default SVM+CNN ensemble): 0.9817
- ROC AUC (full SVM+CNN+ptyp ensemble): 0.9869
- ROC AUC (stored 2016 full ensemble): 0.9861
- Brier score, 5-fold out-of-fold Platt: 0.0680
- Brier score, in-sample Platt (reference only): 0.0674
- Benchmark RCT prevalence: 56.2% — PPV and NPV are prevalence-dependent and will differ on a literature stream with a different case mix.

**Refactored tool default ensemble (SVM+CNN, no ptyp) vs Clinical Hedges:**
- sensitivity 95.5 (93.1–97.1), specificity 94.8 (91.9–96.7), accuracy 95.2 (93.4–96.5), F1 0.957 (0.943–0.970), kappa 0.903 (0.871–0.932), ROC AUC 0.9817
**Refactored tool with ptyp metadata (SVM+CNN+ptyp) vs Clinical Hedges:**
- sensitivity 98.1 (96.3–99.0), specificity 95.1 (92.2–97.0), accuracy 96.8 (95.3–97.8), F1 0.972 (0.960–0.982), kappa 0.935 (0.908–0.959), ROC AUC 0.9869

**Inclusion funnel:**
- 1000 MEDLINE records parsed → 926 unique PMIDs → 751 retained (both title and abstract present) and scored.
- Excluded records (duplicates; missing title or abstract) were not scored, and ground-truth labels were not available for them.

## Tier B — RCT screening classifier ablation (we also tested the original SVM classifier alone vs the full SVM+CNN+ptyp ensemble)

**Comparison-only arms:** The SVM ablation rows below are the original SVM classifier tested alone for comparison; RCT-Reviewer itself runs the full SVM+CNN(+ptyp) ensemble.

The CNN/ptyp ensemble belongs to the RCT screening classifier (RCTRobot), not to the Risk-of-Bias model (BiasRobot). The refactored tool is executed live. The original CNN is also executed live on this run: ten original HDF5 weight files are evaluated with a NumPy forward pass (Embedding -> Conv1D k=1,3,5 -> global max-pool -> dense -> sigmoid) using the original vocabulary, preprocessing, calibration scales and thresholds. The stored 2016 ensemble outputs are retained as a drift reference.

| configuration | sensitivity | specificity | F1 | kappa |
|---|---|---|---|---|
| SVM ablation - classifier alone (refactored, live) | 94.1 (91.4–96.0) | 88.1 (84.2–91.2) | 0.925 (0.906–0.943) | 0.826 (0.784–0.865) |
| SVM+CNN, refactored tool (live) | 95.5 (93.1–97.1) | 94.8 (91.9–96.7) | 0.957 (0.943–0.970) | 0.903 (0.871–0.932) |
| SVM+CNN+ptyp, refactored tool (live) | 98.1 (96.3–99.0) | 95.1 (92.2–97.0) | 0.972 (0.960–0.982) | 0.935 (0.908–0.959) |
| SVM ablation - classifier alone (stored, drift reference) | 94.3 (91.7–96.1) | 87.5 (83.5–90.7) | 0.925 (0.905–0.942) | 0.823 (0.780–0.862) |
| SVM+CNN, no ptyp (stored) | 95.5 (93.1–97.1) | 94.5 (91.5–96.5) | 0.956 (0.942–0.969) | 0.900 (0.868–0.930) |
| SVM+CNN+ptyp, full ensemble (stored, 2016) | 97.6 (95.7–98.7) | 95.1 (92.2–97.0) | 0.969 (0.957–0.980) | 0.930 (0.902–0.954) |
| SVM+CNN+ptyp, full ensemble (live NumPy CNN) | 98.1 (96.3–99.0) | 95.1 (92.2–97.0) | 0.972 (0.960–0.982) | 0.935 (0.908–0.959) |

- Live SVM-alone ablation vs stored full ensemble: decision agreement 92.5 (90.4–94.2), kappa 0.8474
- Refactored tool ensemble (live) vs stored 2016 SVM+CNN: decision agreement 99.1 (98.1–99.5), kappa 0.9811
- Refactored tool with ptyp (live) vs stored 2016 full ensemble: decision agreement 99.5 (98.6–99.8), kappa 0.9891
- Stored SVM-alone ablation vs stored full ensemble (same environment, no drift): decision agreement 92.7 (90.6–94.3), kappa 0.8500
- Live NumPy CNN vs stored 2016 CNN outputs: score Pearson r = 0.997872, mean |Δscore| = 0.0624, max |Δscore| = 0.9847, decision agreement 99.2 (98.3–99.6), kappa 0.9838
- Live full ensemble vs stored full ensemble: decision agreement 99.5 (98.6–99.8), kappa 0.9891, mean |Δscore| = 0.1880, max |Δscore| = 0.8493

**Refactored SVM-alone ablation minus live original full ensemble** (paired bootstrap 95% CI; negative = lower than ensemble):
- sensitivity: -4.0 pp (-6.1 to -2.2)
- specificity: -7.0 pp (-10.5 to -3.6)
- F1: -0.046 (-0.064 to -0.030)
- kappa: -0.109 (-0.148 to -0.071)

**Live transition counts** (refactored SVM-alone ablation vs original full ensemble):
- SVM-alone ablation -> live full ensemble: 54 flips, 47 wrong->correct and 7 correct->wrong (net +40 correct)
- stored full -> live full ensemble: 4 flips, net +2 correct

**Refactored SVM-alone ablation minus stored full ensemble** (paired bootstrap 95% CI; negative = lower than ensemble):
- sensitivity: -3.6 pp (-5.7 to -1.5)
- specificity: -7.0 pp (-10.5 to -3.6)
- F1: -0.044 (-0.061 to -0.028)
- kappa: -0.103 (-0.144 to -0.065)

**Stored SVM-alone ablation minus stored full ensemble** (same 2016 environment; paired bootstrap 95% CI):
- sensitivity: -3.3 pp (-5.4 to -1.4)
- specificity: -7.6 pp (-11.1 to -4.3)
- F1: -0.045 (-0.063 to -0.029)
- kappa: -0.106 (-0.147 to -0.069)

**Stored ablation transitions** (SVM-alone ablation → +CNN → +ptyp):
- SVM-alone ablation → SVM+CNN: 40 decision flips, 34 wrong→correct and 6 correct→wrong (net +28 correct)
- SVM+CNN → full ensemble: 23 decision flips, 17 wrong→correct and 6 correct→wrong (net +11 correct)
- SVM-alone ablation → full ensemble: 55 decision flips, net +39 correct

The stored transition counts show the CNN step contributes more of the total accuracy/F1 gain than the ptyp step on this benchmark; the two steps are not additive and are reported separately.

**Ablation statistical tests (McNemar exact, paired):**
- live SVM-alone ablation vs stored full ensemble: p < 0.0001
- stored SVM-alone ablation vs stored full ensemble: p < 0.0001
- stored SVM-alone ablation vs SVM+CNN (no ptyp): p < 0.0001
- SVM+CNN (no ptyp) vs full ensemble: p = 0.0347
- live SVM-alone ablation vs live full ensemble: p < 0.0001
- live full vs stored full ensemble: p = 0.6250

The SVM-alone ablation comparisons quantify the performance cost of dropping components and are statistically significant. The live full vs stored 2016 full comparison is a drift/reproduction check, not an advantage test: exact McNemar p = 0.625 provides no evidence that the live implementation is superior to the stored outputs. All p-values are exploratory and unadjusted for multiplicity; no primary endpoint and no equivalence/non-inferiority margin were pre-specified.


## Tier C — Risk-of-Bias implementation fidelity (original vs refactored BiasRobot)

- documents: 1003, comparisons: 6018 (documents × 6 domains)
- judgement agreement: 100.0 (99.9–100.0), kappa 1.0000
- max |Δ sentence score|: 0.000e+00
- vectorizer matrices identical: True (14 probes)

**Scope:** BiasRobot is an SVM model in both the original and refactored code (interaction-hashed vectorizer + linear SVMs over the shared weight files). The Keras/TensorFlow CNN bypassed by the shim belongs to RCTRobot (RCT screening) and is not used by BiasRobot, so this is not an ablated RoB path. Both implementations received identical sentence lists extracted by the refactored PyMuPDF parser; Tier C therefore tests classifier port fidelity only. PDF text extraction is not tested here (see Tier D and the Tier E parser check).

## Tier D — parser throughput and lexical checks on the open-access corpus (descriptive, not accuracy)

**Corpus note:** Tier D ran on the 1000 open-access PDFs downloaded from Europe PMC via `fetch_corpus.py` into `corpus/`. The fetcher reached its 1,000-PDF target. The corpus is intentionally self-selected: the fetcher kept only papers RCT-Reviewer's own SVM classified as RCTs, so Tier D measures robustness on tool-relevant open-access RCT-like PDFs, not on a representative literature sample. Trial protocols accepted by the SVM are retained as valid parse targets; the protocol share of the corpus can be estimated from corpus/metadata.csv.

- PDFs: 1000, parse success 100.0 (99.6–100.0)
- median time 1.57s (IQR 1.26–1.95)
- status counts: {'success': 1000}

| domain | keyword hit-rate | snippets |
|---|---|---|
| Random sequence generation | 40.5% | 3000 |
| Allocation concealment | 7.2% | 3000 |
| Blinding of participants and personnel | 28.6% | 3000 |
| Blinding of outcome assessment | 1.6% | 3000 |
| Incomplete outcome data | 14.2% | 3000 |
| Selective reporting | 4.5% | 3000 |

## PyMuPDF vs GROBID case study (n=1, example.pdf)

- pages: 10, PyMuPDF chars: 62835
- GROBID title token coverage: 48.1% (14 of 27 GROBID title tokens missing from the extracted text)
- GROBID abstract token coverage: 70.0%
- **Interpretation:** the missing title tokens (human, papillomavirus, hpv, hpv, antibody…) are absent even as substrings of the raw extracted text — the title font in this PDF maps no Unicode, so PyMuPDF silently loses the title while the GROBID parse recovered it. This is a genuine extraction gap in raw PyMuPDF extraction on real-world PDFs, not a metric artifact, and is one motivation for the sentence-level robustness checks in Tier D.

## Framing notes (for the manuscript)

- The Risk-of-Bias model weights loaded by RCT-Reviewer are the
  original validated RobotReviewer artifacts (hashes above); published
  RoB accuracy therefore transfers to the refactored tool by
  weight-identity, verified here by exact pipeline reproduction
  (Tier C). No new RoB ground truth was collected.
- Scope of live comparisons: the original RCT screening
  classifier (RCTRobot) uses an SVM+CNN+ptyp ensemble. The Tier A
  executed-code check runs RCTRobot with the SVM component alone on
  both sides as an ablation/fidelity comparison (not the deployed
  pipeline); RCT-Reviewer itself runs the full SVM+CNN(+ptyp)
  ensemble. Tier B also executes the ten original CNN HDF5 models
  live via a NumPy forward pass (cnn_runner.py), without
  TensorFlow, and compares against stored 2016 ensemble outputs.
  BiasRobot (the RoB model) is SVM-based in both versions; Tier C
  and the Tier E control run the complete original and refactored
  RoB models on identical text.
- Clinical Hedges ground-truth labels denote rigorous treatment
  RCTs judged from full text, not simply any report of a
  randomised trial; benchmark scope differs from the tool's
  broader RCT-report screening target.
- Tier C and the Tier E control hold text extraction fixed; they
  do not test PDF parsing. Parser effects are examined in Tier D
  (descriptive) and the Tier E parser check (a secondary parser
  vs PyMuPDF on the same open-access PDFs).
- Tier D is a throughput/extraction-integrity check on modern
  open-access PDFs, explicitly not an accuracy validation.
- Data and code availability: the full validation harness
  (validation_shim.py, cnn_runner.py, fetch_corpus.py, evaluate.py), the
  per-tier CSV/JSON outputs, corpus metadata (corpus/metadata.csv,
  with the SVM decision for every candidate paper), and SHA-256
  hashes of every model weight loaded (provenance.json) ship with
  this repository. The Clinical Hedges benchmark and the stored
  original-model outputs are distributed with the original
  RobotReviewer data and are byte-identical copies.
- Positioning: the contribution is a maintained, Java-free
  refactoring of RobotReviewer with demonstrated input-output
  fidelity to the validated original — not a claim of new
  state-of-the-art accuracy. The tool executes the full
  SVM+CNN(+ptyp) ensemble, including the original CNN via a NumPy
  forward pass of its HDF5 weights. Tier B quantifies the
  screening performance cost of dropping the CNN and/or ptyp
  components; live and stored 2016 ensemble outputs agree on
  99.5% of decisions.
