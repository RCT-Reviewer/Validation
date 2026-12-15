# Tier E — RCT-Reviewer vs human RoB reference standard (Tian 2024)

Generated 2026-12-15T20:28:55.

Reference: Tian et al., Res Synth Methods 2024;15(6):1111-1119 — 1,955 RCTs with human-consensus RoB + original RobotReviewer labels (OSF: https://osf.io/k6w9q/).

- Trials analysed with RCT-Reviewer: **331** (of 1,955; limited by open-access PDF availability)
- Domain-level comparisons: **1324** (4 domains per trial)
- Of 340 trials marked with a usable open-access PDF, 9 PDF files were not present in the local cache during this run and were skipped.

**Why the evaluated subset is smaller than Tian's 1,955.** Tian et al. assessed publisher PDFs obtained through their own review pipeline. This harness can only legitimately retrieve **open-access** full texts: of 1955 trials, 1820 resolved to PubMed records, 427 have a PMC record, and 340 yielded an open-access PDF (PMC + Unpaywall). The remaining trials are paywalled (JAMA, NEJM, Ann Oncol, etc.) and are excluded rather than scraped. Bounded human-referenced evaluations are an established design: Hirt 2021 used n=190, Armijo-Olivo 2020 used n=393. Note: some trials visible in PMC could not be downloaded because they are author manuscripts whose publisher licence (Lancet, NEJM, JAMA, etc.) forbids programmatic PDF delivery — Europe PMC returns HTTP 500 for them; this is a licensing restriction, not a tool failure.
Tian et al. provide human consensus for four of the six RoB domains; incomplete outcome data and selective reporting are not in the reference dataset. Per-domain agreement with the human consensus is shown against the original RobotReviewer's deposited labels on the same trials (publisher PDFs) and Tian's published full-sample values:

| Domain | n | RCT-Rev vs human: concordance (95% CI) | κ (95% CI) | PPA | NPA | Original RR vs human (same subset): concordance | κ | Tian published κ (full n=1955) |
|---|---|---|---|---|---|---|---|---|
| Random sequence generation | 331 | 62.2 (56.9–67.3) | 0.25 (0.15–0.35) | 0.69 | 0.57 | 69.5 | 0.39 | 0.46 |
| Allocation concealment | 331 | 60.7 (55.4–65.8) | 0.21 (0.11–0.31) | 0.58 | 0.66 | 61.3 | 0.24 | 0.25 |
| Blinding of participants and personnel | 331 | 76.4 (71.6–80.7) | 0.49 (0.39–0.58) | 0.72 | 0.90 | 84.0 | 0.60 | 0.59 |
| Blinding of outcome assessment | 331 | 62.8 (57.5–67.9) | 0.13 (0.02–0.23) | 0.48 | 0.67 | 72.8 | 0.31 | 0.27 |

Paired comparison of original deposited labels vs RCT-Reviewer (same 331 trials; positive difference = original deposited labels closer to human consensus):

| Domain | Δ concordance, pp (95% CI) | Δ κ (95% CI) | McNemar p |
|---|---|---|---|
| Random sequence generation | +7.3 (+2.4 to +12.1) | +0.141 (+0.045 to +0.237) | 0.004903 |
| Allocation concealment | +0.6 (-4.2 to +5.4) | +0.031 (-0.056 to +0.121) | 0.9022 |
| Blinding of participants and personnel | +7.6 (+2.7 to +12.4) | +0.110 (+0.008 to +0.211) | 0.004065 |
| Blinding of outcome assessment | +10.0 (+5.1 to +15.1) | +0.184 (+0.069 to +0.299) | 0.0002168 |

Cross-source agreement: on the identical trials, RCT-Reviewer (open-access PMC PDFs, PyMuPDF) agrees with the original RobotReviewer's deposited labels (publisher PDFs) in 78.7% of domain comparisons on average. Tier C and the control below show the two implementations give identical judgements when given the same text, so this gap is not an implementation difference. It compares two inputs at once, however: the PDF source (open-access PMC vs publisher-typeset) and the extraction stack (PyMuPDF in the refactored tool vs the original parser used for the deposited labels). The parser check below estimates the extraction-stack component; the source component is the remaining contrast against the original pipeline on the same open-access PDFs.


**Subset representativeness (331 evaluated vs 1,955 reference trials):**

| characteristic | evaluated subset | remaining full sample | p | test |
|---|---|---|---|---|
| Trials | 331 | 1624 |  |  |
| Publication year, median (IQR) | 2013 (2010–2015) | 2010 (2005–2013) | 2.147e-19 | Mann–Whitney U |
| Subjective outcome indicator | 50.2% | 52.1% | 0.5463 | Fisher exact |
| Human low risk: Random sequence generation | 44.7% | 49.3% | 0.1321 | Fisher exact |
| Human low risk: Allocation concealment | 67.1% | 62.5% | 0.1183 | Fisher exact |
| Human low risk: Blinding of participants and personnel | 76.4% | 74.1% | 0.4066 | Fisher exact |
| Human low risk: Blinding of outcome assessment | 22.7% | 30.0% | 0.006346 | Fisher exact |
| Overall human low risk (all domains) | 9.4% | 12.1% | 0.1873 | Fisher exact |
| Original RobotReviewer low risk (all domains) | 18.7% | 28.0% | 0.0004675 | Fisher exact |
| Trials in NEJM/Lancet/JAMA | 2.1% | 19.8% | 4.314e-20 | Fisher exact |
| Trials in top 5 full-sample journals | 17.8% | 36.2% | 1.794e-11 | Fisher exact |


Figure: figure_tier_e_human_concordance.(png|svg|pdf)

## Parser and source decomposition (pdfminer vs PyMuPDF)

Secondary parser: pdfminer 20260107; trials parsed: 100. The same open-access PMC PDFs were parsed with both parsers, and the refactored BiasRobot was run on both texts; the original BiasRobot was also run on a subset of secondary-parser texts to verify implementation equivalence.

| Domain | arm | n | concordance with human (95% CI) | κ (95% CI) |
|---|---|---|---|---|
| Random sequence generation | RCT-Reviewer, PMC + PyMuPDF | 100 | 65.0 (55.3–73.6) | 0.29 (0.09–0.47) |
| Random sequence generation | Original BiasRobot, PMC + PyMuPDF | 100 | 65.0 (55.3–73.6) | 0.29 (0.09–0.47) |
| Random sequence generation | RCT-Reviewer, PMC + pdfminer 20260107 | 100 | 60.0 (50.2–69.1) | 0.20 (0.01–0.39) |
| Random sequence generation | Original BiasRobot, PMC + pdfminer 20260107 | 11 | 54.5 (28.0–78.7) | 0.07 (-0.47–0.63) |
| Random sequence generation | Original deposited labels, publisher PDFs | 100 | 74.0 (64.6–81.6) | 0.48 (0.30–0.64) |
| Allocation concealment | RCT-Reviewer, PMC + PyMuPDF | 100 | 62.0 (52.2–70.9) | 0.24 (0.05–0.42) |
| Allocation concealment | Original BiasRobot, PMC + PyMuPDF | 100 | 62.0 (52.2–70.9) | 0.24 (0.05–0.42) |
| Allocation concealment | RCT-Reviewer, PMC + pdfminer 20260107 | 100 | 61.0 (51.2–70.0) | 0.23 (0.03–0.41) |
| Allocation concealment | Original BiasRobot, PMC + pdfminer 20260107 | 11 | 54.5 (28.0–78.7) | 0.07 (-0.47–0.63) |
| Allocation concealment | Original deposited labels, publisher PDFs | 100 | 68.0 (58.3–76.3) | 0.37 (0.19–0.54) |
| Blinding of participants and personnel | RCT-Reviewer, PMC + PyMuPDF | 100 | 76.0 (66.8–83.3) | 0.48 (0.31–0.65) |
| Blinding of participants and personnel | Original BiasRobot, PMC + PyMuPDF | 100 | 76.0 (66.8–83.3) | 0.48 (0.31–0.65) |
| Blinding of participants and personnel | RCT-Reviewer, PMC + pdfminer 20260107 | 100 | 76.0 (66.8–83.3) | 0.48 (0.32–0.65) |
| Blinding of participants and personnel | Original BiasRobot, PMC + pdfminer 20260107 | 11 | 90.9 (62.3–98.4) | 0.79 (0.00–1.00) |
| Blinding of participants and personnel | Original deposited labels, publisher PDFs | 100 | 82.0 (73.3–88.3) | 0.58 (0.40–0.74) |
| Blinding of outcome assessment | RCT-Reviewer, PMC + PyMuPDF | 100 | 62.0 (52.2–70.9) | 0.07 (-0.10–0.25) |
| Blinding of outcome assessment | Original BiasRobot, PMC + PyMuPDF | 100 | 62.0 (52.2–70.9) | 0.07 (-0.10–0.25) |
| Blinding of outcome assessment | RCT-Reviewer, PMC + pdfminer 20260107 | 100 | 64.0 (54.2–72.7) | 0.09 (-0.09–0.27) |
| Blinding of outcome assessment | Original BiasRobot, PMC + pdfminer 20260107 | 11 | 72.7 (43.4–90.3) | 0.30 (0.00–1.00) |
| Blinding of outcome assessment | Original deposited labels, publisher PDFs | 100 | 77.0 (67.8–84.2) | 0.34 (0.12–0.54) |

**Parser effect on the same PMC PDFs** (pdfminer minus PyMuPDF; positive = pdfminer closer to human consensus):

| Domain | implementation | label agreement | Δ concordance, pp (95% CI) | Δ κ (95% CI) | McNemar p |
|---|---|---|---|---|---|
| Random sequence generation | original (subset) (11) | 81.8% | -18.2 (-45.5 to +0.0) | -0.391 (-0.806 to +0.000) | 0.5 |
| Random sequence generation | refactored (100) | 93.0% | -5.0 (-10.0 to +0.0) | -0.088 (-0.186 to +0.002) | 0.125 |
| Allocation concealment | original (subset) (11) | 72.7% | -9.1 (-36.4 to +18.2) | -0.174 (-0.830 to +0.455) | 1 |
| Allocation concealment | refactored (100) | 93.0% | -1.0 (-6.0 to +4.0) | -0.013 (-0.115 to +0.089) | 1 |
| Blinding of participants and personnel | original (subset) (11) | 100.0% | +0.0 (+0.0 to +0.0) | +0.000 (+0.000 to +0.000) | 1 |
| Blinding of participants and personnel | refactored (100) | 98.0% | +0.0 (-3.0 to +3.0) | +0.000 (-0.047 to +0.048) | 1 |
| Blinding of outcome assessment | original (subset) (11) | 100.0% | +0.0 (+0.0 to +0.0) | +0.000 (+0.000 to +0.000) | 1 |
| Blinding of outcome assessment | refactored (100) | 98.0% | +2.0 (+0.0 to +5.0) | +0.018 (+0.000 to +0.049) | 0.5 |

**Source contrast on the secondary parser** (RCT-Reviewer + pdfminer on PMC vs original deposited labels on publisher PDFs; deposited minus PMC; positive = publisher labels closer to human consensus; implementation differences are ruled out by the control and the old/new subset check):

| Domain | label agreement | Δ concordance, pp (95% CI) | Δ κ (95% CI) | McNemar p |
|---|---|---|---|---|
| Random sequence generation | 78.0% | +14.0 (+5.0 to +23.0) | +0.282 (+0.106 to +0.465) | 0.004344 |
| Allocation concealment | 75.0% | +7.0 (-3.0 to +17.0) | +0.141 (-0.055 to +0.335) | 0.2295 |
| Blinding of participants and personnel | 76.0% | +6.0 (-3.0 to +16.0) | +0.093 (-0.093 to +0.283) | 0.3075 |
| Blinding of outcome assessment | 73.0% | +13.0 (+3.0 to +23.0) | +0.247 (+0.028 to +0.459) | 0.01916 |

Implementation agreement on pdfminer text (11-trial subset): 100.0% (44 domain comparisons).

**Subset caveat:** the parser check is a non-random subset selected by cached secondary-parser availability; the old-parser arm covers only trials with old-parser results. The source/parser contrasts are exploratory and do not fully isolate source from parser.

**Text extraction similarity** (same PMC PDFs): median token Jaccard 0.994 (IQR 0.932–0.999), 1.0% of documents below 0.8.
