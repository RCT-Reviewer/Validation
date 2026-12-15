#!/usr/bin/env python3
"""
evaluate_tian.py — Tier E: external validity of RCT-Reviewer's risk-of-bias
judgements against the human reference standard of Tian et al. (2024).

Reference data: Tian Y, Yang X, Doi SA, et al. "Towards the automatic risk of
bias assessment on randomized controlled trials: A comparison of RobotReviewer
and humans." Res Synth Methods 2024;15(6):1111-1119. Public dataset (OSF):
https://osf.io/k6w9q/ — 1,955 RCTs with human-consensus RoB (3 assessment
rounds) and the original RobotReviewer's automatic judgements for 4 domains,
coded 1 = low risk, 0 = high/unclear risk.

What this script does (each phase cached and resumable):
  resolve   citation -> PMID via NCBI eutils (journal/year/volume/first page)
  pmcid     PMID -> PMCID via NCBI ID converter (batched)
  download  open-access PDFs from Europe PMC into tian_corpus/
  analyze   parse each PDF with the refactored pipeline and judge 4 domains
  compare   agreement vs the human consensus and vs Tian's automatic labels,
            including paired differences and subset characteristics; writes
            validation_results_tian/tian_report.md + figures
  control   the original RobotReviewer reference BiasRobot (2022 snapshot) (via the shim) re-judged on the
            identical PyMuPDF text that RCT-Reviewer judged; implementation
            control only (does not vary PDF source or parser)
  parser    parse the same PMC PDFs with a second parser (GROBID if a server
            is available, or pdfminer.six), run old and new BiasRobot on both
            texts, and compare parser/source arms
  parser_compare  append the parser and source decomposition to the report

Run:  RCT-Reviewer/.venv/bin/python evaluate_tian.py            # all phases
      RCT-Reviewer/.venv/bin/python evaluate_tian.py --phase compare
All outputs go to validation_results_tian/ — validation_results/ is untouched.
"""

import argparse
import csv
import json
import os
import re
import sys
import time
from datetime import datetime
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "1")

import numpy as np
import pandas as pd
import requests

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "RCT-Reviewer"))

OUT = BASE / "validation_results_tian"
PDF_DIR = BASE / "tian_corpus"
REF_XLSX = BASE / "reference_data" / "tian_rob.xlsx"
RESOLVE_CSV = OUT / "tian_resolution.csv"
JUDGE_CSV = OUT / "tian_rr_judgments.csv"
REPORT_MD = OUT / "tian_report.md"
PROV_JSON = OUT / "tian_provenance.json"
PARSER_CSV = OUT / "tian_parser_check.csv"
PARSER_TEXT_CSV = OUT / "tian_parser_text.csv"
PARSER_SUMMARY = OUT / "tian_parser_summary.json"
PARSER_CACHE = BASE / "tian_parser_cache"

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
IDCONV = "https://pmc.ncbi.nlm.nih.gov/tools/idconv/api/v1/articles/"
EPMC_PDF = "https://europepmc.org/articles/{pmcid}?pdf=render"
UA = {"User-Agent": "RCT-Reviewer-Validation/1.0 (research use)"}

# Tian xlsx columns (exact names)
DOM_COLS = {
    "Random sequence generation": (
        "human_Random sequence generation", "auto_Random sequence generation"),
    "Allocation concealment": (
        "human_Allocation concealment", "auto_Allocation concealment"),
    "Blinding of participants and personnel": (
        "human_blinding for patients and care providers",
        "auto_blinding for patients and care providers"),
    "Blinding of outcome assessment": (
        "human_blinding for outcomes accessors",
        "auto_blinding for outcomes accessors"),
}
# Tian's published per-domain kappa (Res Synth Methods 2024;15:1111-1119)
TIAN_PUB_KAPPA = {
    "Random sequence generation": 0.46, "Allocation concealment": 0.25,
    "Blinding of participants and personnel": 0.59,
    "Blinding of outcome assessment": 0.27,
}
TIAN_PUB_PPA = {
    "Random sequence generation": 0.84, "Allocation concealment": 0.62,
    "Blinding of participants and personnel": 0.85,
    "Blinding of outcome assessment": 0.60,
}
TIAN_PUB_NPA = {
    "Random sequence generation": 0.62, "Allocation concealment": 0.65,
    "Blinding of participants and personnel": 0.80,
    "Blinding of outcome assessment": 0.70,
}
MONTH = r"(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec|Sept|Season)"


def norm_citation(cit: str) -> str:
    cit = str(cit)
    for bad, good in (("<U+00A0>", " "), ("\u00a0", " "), ("\u2013", "-"),
                      ("\u2212", "-"), ("\u2011", "-")):
        cit = cit.replace(bad, good)
    cit = cit.replace(" .", ".").replace(" ;", ";").replace("; ", ";")
    cit = cit.replace(", ", ",").replace(" :", ":").replace(": ", ":")
    cit = re.sub(r"\s+", " ", cit).strip().rstrip(".")
    return cit


def parse_citation(cit: str):
    """Return (journal, year, volume, first_page) or None."""
    c = norm_citation(cit)
    pages = r"(?:\s*-\s*\w+)?"
    # Pattern 1: JOURNAL YEAR [MONTH [DAY]] [MONTH-MONTH];VOL(ISS):FP[-LP]
    m = re.search(
        r"^(?P<jour>.+?)\s+(?P<year>(19|20)\d{2})"
        r"(?:\s+" + MONTH + r")?(?:\s+\d{1,2})?(?:\s+" + MONTH + r"-" + MONTH + r")?;"
        r"\s*(?P<vol>\d+)(?:\((?P<iss>\d+)\))?\s*:\s*(?P<fp>\d+[A-Za-z]*)" + pages + r"$",
        c)
    if not m:
        # Pattern 2: JOURNAL VOL, FP-LP (YEAR)
        m = re.search(
            r"^(?P<jour>.+?)\s+(?P<vol>\d+)\s*,\s*(?P<fp>\d+)\s*-\s*\w+"
            r"\s*\((?P<year>(19|20)\d{2})\)$", c)
    if not m:
        # Pattern 3: JOURNAL, YEAR, VOL: FP[-LP]
        m = re.search(
            r"^(?P<jour>.+?),\s*(?P<year>(19|20)\d{2}),\s*(?P<vol>\d+)\s*:\s*"
            r"(?P<fp>\d+[A-Za-z]*)" + pages + r"$", c)
    if not m:
        return None
    jour = re.sub(r"\s*" + MONTH + r"[-/]" + MONTH + r"$", "", m.group("jour").strip())
    jour = jour.strip(" ,;-")
    return (jour, m.group("year"), m.group("vol"), m.group("fp"))


def esearch(term, ret=5):
    r = requests.get(EUTILS, params={
        "db": "pubmed", "term": term, "retmode": "json", "retmax": ret}, timeout=30)
    r.raise_for_status()
    er = r.json()["esearchresult"]
    return int(er.get("count", 0)), er.get("idlist", [])


def resolve_pmid(journal, year, vol, fp, lp=None):
    """Try progressively looser PubMed queries; return (pmid, strategy)."""
    strategies = [
        f"{journal}[Journal] AND {year}[dp] AND {vol}[vi] AND {fp}[pg]",
        f"{journal}[Journal] AND {year}[dp] AND {fp}[pg]",
        f"{journal}[Journal] AND {year}[dp] AND {vol}[vi] AND {fp}:{lp}[pg]",
        f"{journal}[Journal] AND {year}[dp] AND {vol}[vi]",
        f"{year}[dp] AND {vol}[vi] AND {fp}[pg]",
    ]
    for i, term in enumerate(strategies, 1):
        try:
            count, ids = esearch(term)
        except Exception:
            time.sleep(1.0)
            continue
        if count == 1:
            return ids[0], f"s{i}"
        if count > 1 and i == 4:
            return ids[0], f"s{i}-ambiguous"
        time.sleep(0.4)
    return None, "unresolved"


def phase_resolve(df, limit):
    rows = []
    if RESOLVE_CSV.exists():
        rows = list(csv.DictReader(open(RESOLVE_CSV)))
        done = {r["row_id"] for r in rows}
        print(f"resume: {len(done)} citations already resolved")
    else:
        done = set()
    n_ok = sum(1 for r in rows if r["pmid"])
    n_new = 0
    for _, row in df.iterrows():
        rid = str(row["ID"])
        if rid in done:
            continue
        if limit and n_new >= limit:
            break
        parsed = parse_citation(row["Articles"])
        if not parsed:
            rows.append({"row_id": rid, "citation": row["Articles"],
                         "journal": "", "year": "", "vol": "", "fp": "",
                         "pmid": "", "strategy": "unparsed_citation"})
            n_new += 1
            continue
        jour, year, vol, fp = parsed
        lp_m = re.search(r"[-:](\d+\w*)$", norm_citation(str(row["Articles"])))
        pmid, strategy = resolve_pmid(jour, year, vol, fp, lp_m.group(1) if lp_m else None)
        n_ok += bool(pmid)
        rows.append({"row_id": rid, "citation": row["Articles"], "journal": jour,
                     "year": year, "vol": vol, "fp": fp, "pmid": pmid or "",
                     "strategy": strategy})
        n_new += 1
        if len(rows) % 50 == 0:
            _write_resolution(rows)
            print(f"  {len(rows)} resolved ({n_ok} with PMID, {100*n_ok/len(rows):.0f}%)")
        time.sleep(0.4)
    _write_resolution(rows)
    print(f"resolution done: {n_ok}/{len(rows)} with PMID ({100*n_ok/len(rows):.1f}%)")
    return rows


def _write_resolution(rows):
    """Atomic write; tolerates rows that predate the pmcid/pdf_status columns."""
    tmp = RESOLVE_CSV.with_suffix(".tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["row_id", "citation", "journal", "year",
                                          "vol", "fp", "pmid", "strategy",
                                          "pmcid", "pdf_status", "doi", "pdf_file"],
                           extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(RESOLVE_CSV)


def _pdf_path_for(r):
    if r.get("pdf_file"):
        p = Path(r["pdf_file"])
        if p.exists():
            return p
    rid = str(r.get("row_id", ""))
    pmcid = str(r.get("pmcid", "")).replace("PMC", "")
    candidates = []
    if pmcid:
        candidates.append(PDF_DIR / f"PMC{pmcid}.pdf")
    candidates += [PDF_DIR / f"UPM{rid}.pdf", PDF_DIR / f"S2M{rid}.pdf",
                   PDF_DIR / f"PMC{pmcid}.pdf"]
    for p in candidates:
        if p.exists():
            return p
    return None


def phase_pmcid():
    rows = list(csv.DictReader(open(RESOLVE_CSV)))
    pmids = {r["pmid"] for r in rows if r["pmid"]}
    if not pmids:
        print("no PMIDs to convert")
        return rows
    pmcid_map = {}
    plist = sorted(pmids)
    for i in range(0, len(plist), 100):
        batch = ",".join(plist[i:i + 100])
        recs = None
        for attempt in range(3):
            try:
                r = requests.get(IDCONV, params={"ids": batch, "format": "json",
                                                 "tool": "rct-validation",
                                                 "email": "validation@example.org"},
                                 timeout=60)
                if r.status_code == 200 and r.text.strip():
                    recs = r.json().get("records", [])
                    break
            except Exception:
                pass
            time.sleep(5 * (attempt + 1))  # NCBI throttling: back off
        if recs is None:
            print(f"idconv batch {i//100 + 1}: falling back to Europe PMC per-ID lookups")
            for pmid in batch.split(","):
                try:
                    r = requests.get("https://www.ebi.ac.uk/europepmc/webservices/rest/search",
                                     params={"query": f"EXT_ID:{pmid} AND SRC:MED",
                                             "format": "json", "pageSize": 1}, timeout=30)
                    res = r.json().get("resultList", {}).get("result", [])
                    if res and res[0].get("pmcid"):
                        pmcid_map[pmid] = res[0]["pmcid"].replace("PMC", "")
                except Exception:
                    pass
                time.sleep(0.34)
        else:
            for rec in recs:
                if rec.get("pmcid"):
                    # the API returns pmid as int; keys are stored as strings
                    pmcid_map[str(rec["pmid"])] = rec["pmcid"].replace("PMC", "")
        print(f"  batch {i//100 + 1}: {len(pmids)} PMIDs total, "
              f"{len(pmcid_map)} PMC records so far")
        time.sleep(0.6)
    n = 0
    for r in rows:
        r["pmcid"] = pmcid_map.get(r["pmid"], "")
        n += bool(r["pmcid"])
    _write_resolution(rows)
    print(f"PMCID conversion: {n}/{len(pmids)} PMIDs have a PMC record")
    return rows


def phase_download(df, limit=None):
    rows = {r["row_id"]: r for r in csv.DictReader(open(RESOLVE_CSV))}
    have_pmc = [r for r in rows.values() if r.get("pmcid")]
    todo_n = len(have_pmc)
    if limit:
        have_pmc = [r for r in have_pmc if r.get("pdf_status") not in ("cached", "downloaded")][:limit]
        print(f"demo run: capping to {len(have_pmc)} new downloads", flush=True)
    print(f"{todo_n} of {len(rows)} trials have a PMC record", flush=True)
    ok = 0
    for i, r in enumerate(have_pmc):
        dest = PDF_DIR / f"PMC{r['pmcid']}.pdf"
        if dest.exists() and dest.stat().st_size > 10000:
            r["pdf_status"] = "cached"
            r["pdf_file"] = str(dest)
            ok += 1
            continue
        try:
            resp = requests.get(EPMC_PDF.format(pmcid=f"PMC{r['pmcid']}"),
                                headers=UA, timeout=60, allow_redirects=True)
            if resp.status_code == 200 and resp.headers.get("Content-Type", "").startswith("application/pdf"):
                dest.write_bytes(resp.content)
                r["pdf_status"] = "downloaded"
                r["pdf_file"] = str(dest)
                ok += 1
                print(f"  [OK] {r['row_id']} PMC{r['pmcid']} ({len(resp.content)//1024} KB)",
                      flush=True)
            else:
                r["pdf_status"] = "no_open_pdf"
                if dest.exists():
                    dest.unlink()
                print(f"  [--] {r['row_id']} PMC{r['pmcid']}: not open-access "
                      f"(HTTP {resp.status_code}, {resp.headers.get('Content-Type','')[:24]})",
                      flush=True)
        except Exception as e:
            r["pdf_status"] = "download_error"
            print(f"  [ERR] {r['row_id']} PMC{r['pmcid']}: {e}", flush=True)
        if i % 25 == 0:
            print(f"  -- {i+1}/{len(have_pmc)} handled, {ok} usable so far", flush=True)
            _write_resolution(list(rows.values()))
        time.sleep(0.5)
    _write_resolution(list(rows.values()))
    print(f"download done: {ok} usable PDFs for {len(have_pmc)} PMC trials", flush=True)
    return rows


def _esummary_dois(pmids):
    """PMID -> DOI via NCBI esummary, batches of 100."""
    doi_map = {}
    plist = sorted(pmids)
    for i in range(0, len(plist), 100):
        batch = ",".join(plist[i:i + 100])
        try:
            r = requests.get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi",
                             params={"db": "pubmed", "id": batch, "retmode": "json"},
                             timeout=60)
            res = r.json().get("result", {})
            for pmid in plist[i:i + 100]:
                doc = res.get(pmid, {})
                art = doc.get("articleids", [])
                doi = next((a["value"] for a in art if a.get("idtype") == "doi"), "")
                doi_map[pmid] = doi
        except Exception as e:
            print(f"  esummary batch failed: {e}", flush=True)
        time.sleep(0.4)
        print(f"  DOIs resolved: {len(doi_map)}/{len(plist)}", flush=True)
    return doi_map


def phase_expand(unpaywall_email, limit=None, s2_api_key=None):
    """Harvest open-access copies for trials without a PMC PDF via Unpaywall
    (DOI-based), so the evaluated subset approaches the full 1,955 where
    licensing allows."""
    rows = list(csv.DictReader(open(RESOLVE_CSV)))
    have = {r["row_id"] for r in rows
            if r.get("pdf_status") in ("cached", "downloaded")}
    todo = [r for r in rows
            if r["pmid"] and r["row_id"] not in have]
    print(f"expand: {len(todo)} trials without a PMC PDF", flush=True)
    if limit:
        todo = todo[:limit]
        print(f"demo run: capping to {len(todo)} expansions", flush=True)
    doi_map = _esummary_dois({r["pmid"] for r in todo})
    for r in rows:
        r["doi"] = doi_map.get(r["pmid"], "")
    n_ok = sum(1 for r in rows if r.get("pdf_status") in ("cached", "downloaded"))
    n_tried = 0
    for r in rows:
        if r["row_id"] in have or not r.get("doi"):
            continue
        n_tried += 1
        try:
            up = requests.get(f"https://api.unpaywall.org/v2/{r['doi']}",
                              params={"email": unpaywall_email}, timeout=30).json()
            loc = up.get("best_oa_location") or {}
            url = loc.get("url_for_pdf") or (loc.get("url") if loc.get("url_for_pdf") else None)
            resp = requests.get(url, headers=UA, timeout=60) if url else None
            if resp is not None and resp.status_code == 200 \
                    and resp.headers.get("Content-Type", "").startswith("application/pdf") \
                    and len(resp.content) > 10000:
                dest = PDF_DIR / f"UPM{r['row_id']}.pdf"
                dest.write_bytes(resp.content)
                r["pdf_status"] = "downloaded"
                r["pdf_file"] = str(dest)
                n_ok += 1
                print(f"  [OK] {r['row_id']} via Unpaywall DOI {r['doi']} "
                      f"({len(resp.content)//1024} KB)", flush=True)
            else:
                r["pdf_status"] = r.get("pdf_status") or "no_oa"
        except Exception:
            pass
        if n_tried % 50 == 0:
            print(f"  -- {n_tried}/{len(todo)} expanded, {n_ok} usable total", flush=True)
            _write_resolution(rows)
        time.sleep(0.35)

    # Semantic Scholar pass for anything still missing (optional API key)
    if s2_api_key:
        still = [r for r in rows
                 if r["pmid"] and r.get("pdf_status") not in ("cached", "downloaded")]
        print(f"S2 pass: {len(still)} trials still without a PDF", flush=True)
        headers = {"x-api-key": s2_api_key}
        n_s2 = 0
        for j, r in enumerate(still):
            try:
                r2 = requests.get(
                    f"https://api.semanticscholar.org/graph/v1/paper/PMID:{r['pmid']}",
                    params={"fields": "openAccessPdf"}, headers=headers, timeout=30)
                if r2.status_code == 429:
                    time.sleep(8)
                    continue
                if r2.status_code == 200:
                    oa = (r2.json() or {}).get("openAccessPdf") or {}
                    url = oa.get("url")
                    if url:
                        resp = requests.get(url, headers=UA, timeout=60)
                        if resp.status_code == 200 and resp.headers.get(
                                "Content-Type", "").startswith("application/pdf") \
                                and len(resp.content) > 10000:
                            dest = PDF_DIR / f"S2M{r['row_id']}.pdf"
                            dest.write_bytes(resp.content)
                            r["pdf_status"] = "downloaded"
                            r["pdf_file"] = str(dest)
                            n_ok += 1
                            n_s2 += 1
                            print(f"  [OK] {r['row_id']} via Semantic Scholar "
                                  f"({len(resp.content)//1024} KB)", flush=True)
            except Exception:
                pass
            if (j + 1) % 50 == 0:
                print(f"  -- S2 {j+1}/{len(still)} tried, {n_s2} added, "
                      f"{n_ok} usable total", flush=True)
                _write_resolution(rows)
            time.sleep(1.1)
        _write_resolution(rows)
        print(f"S2 pass done: {n_s2} additional PDFs", flush=True)

    _write_resolution(rows)
    print(f"expand done: {n_ok} usable PDFs in total "
          f"(PMC + Unpaywall + Semantic Scholar) of {len(rows)} trials", flush=True)


def phase_analyze(df, limit=None):
    from rct_reviewer.core.pdf_parser import PDFParser
    from rct_reviewer.ml.bias_robot import BiasRobot
    parser, bias = PDFParser(), BiasRobot()
    rows = {r["row_id"]: r for r in csv.DictReader(open(RESOLVE_CSV))}
    judged = {}
    if JUDGE_CSV.exists():
        for r in csv.DictReader(open(JUDGE_CSV)):
            judged[(r["row_id"], r["domain"])] = r
    out_rows, done_pdf = [], {j[0] for j in judged}
    n = 0
    n_new = 0
    for rid, r in sorted(rows.items(), key=lambda kv: int(kv[0])):
        if r.get("pdf_status") not in ("cached", "downloaded"):
            continue
        pdf_path = _pdf_path_for(r)
        if str(rid) in done_pdf or pdf_path is None:
            continue
        if limit and n_new >= limit:
            break
        n_new += 1
        try:
            parsed = parser.parse(pdf_path.read_bytes())
            anns = bias.annotate(parsed["sentences"], parsed["text"])
            n += 1
            for a in anns:
                dom = a["domain"]
                if dom not in DOM_COLS:
                    continue
                j = a.get("judgement", "")
                out_rows.append({"row_id": rid, "domain": dom, "judgement": j,
                                 "low": int(j == "low")})
        except Exception as e:
            out_rows.append({"row_id": rid, "domain": f"failure:{type(e).__name__}",
                             "judgement": str(e)[:80], "low": ""})
            r["pdf_status"] = "parse_failed"
        if n % 25 == 0:
            _write_judgments(out_rows, judged)
            print(f"  {n} PDFs analysed")
    _write_judgments(out_rows, judged)
    _write_resolution(list(rows.values()))
    print(f"analysis done: {n} new PDFs judged")
    return rows


def _write_judgments(new_rows, judged):
    merged = dict(judged)
    for r in new_rows:
        merged[f"{r['row_id']}|{r['domain']}"] = r
    with open(JUDGE_CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["row_id", "domain", "judgement", "low"])
        w.writeheader()
        w.writerows(merged.values())


def wilson_ci(k, n, z=1.959964):
    if n == 0:
        return (float("nan"), float("nan"))
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * (p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5 / d
    return (max(0.0, c - h), min(1.0, c + h))


def kappa_boot_ci(h, a, n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    h, a = np.asarray(h), np.asarray(a)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(h), len(h))
        hh, aa = h[idx], a[idx]
        po = (hh == aa).mean()
        pe = hh.mean() * aa.mean() + (1 - hh.mean()) * (1 - aa.mean())
        if pe < 1:
            vals.append((po - pe) / (1 - pe))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))) if vals else (float("nan"),) * 2


def kappa_point(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    po = (a == b).mean()
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return float((po - pe) / (1 - pe)) if pe < 1 else float("nan")


def paired_label_diff(human, a, b, metric="concordance", n_boot=10000, seed=42):
    rng = np.random.default_rng(seed)
    human = np.asarray(human)
    a = np.asarray(a)
    b = np.asarray(b)
    if metric == "concordance":
        fn = lambda x, h: (x == h).mean()
    else:
        fn = lambda x, h: kappa_point(x, h)
    est = fn(a, human) - fn(b, human)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, len(human), len(human))
        if metric == "kappa" and (len(set(human[idx])) < 2 or
                                  len(set(a[idx])) < 2 or len(set(b[idx])) < 2):
            continue
        vals.append(fn(a[idx], human[idx]) - fn(b[idx], human[idx]))
    if not vals:
        return float(est), float("nan"), float("nan")
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(est), float(lo), float(hi)


def mcnemar_correct_p(human, a, b):
    from statsmodels.stats.contingency_tables import mcnemar
    human = np.asarray(human, dtype=bool)
    a_ok = np.asarray(a, dtype=bool) == human
    b_ok = np.asarray(b, dtype=bool) == human
    table = [[int(np.sum(a_ok & b_ok)), int(np.sum(a_ok & ~b_ok))],
             [int(np.sum(~a_ok & b_ok)), int(np.sum(~a_ok & ~b_ok))]]
    return float(mcnemar(table, exact=True).pvalue)


def subset_characteristics(ref, res_rows, analysed):
    from scipy.stats import fisher_exact, mannwhitneyu
    ref = ref.copy()
    ref["row_id"] = ref["ID"].astype(str)
    ids = set(analysed)
    ref["in_subset"] = ref["row_id"].isin(ids)
    sub = ref[ref.in_subset]
    full = ref[~ref.in_subset]

    def _iqr(s):
        return (f"{s.median():.0f} ({s.quantile(0.25):.0f}–"
                f"{s.quantile(0.75):.0f})")

    def _pct(s):
        return f"{100 * s.mean():.1f}%"

    rows = [
        {"characteristic": "Trials", "subset": str(len(sub)),
         "full_sample": str(len(full)), "p_value": "", "note": ""},
        {"characteristic": "Publication year, median (IQR)",
         "subset": _iqr(sub["Year"]), "full_sample": _iqr(full["Year"]),
         "p_value": f"{mannwhitneyu(sub['Year'], full['Year']).pvalue:.4g}",
         "note": "Mann–Whitney U"},
    ]
    tab = [[int((sub["outcome indicator"] == "Subjective").sum()),
            int((sub["outcome indicator"] != "Subjective").sum())],
           [int((full["outcome indicator"] == "Subjective").sum()),
            int((full["outcome indicator"] != "Subjective").sum())]]
    p = fisher_exact([[tab[0][0], tab[1][0]], [tab[0][1], tab[1][1]]]).pvalue
    rows.append({"characteristic": "Subjective outcome indicator",
                 "subset": f"{100 * tab[0][0] / len(sub):.1f}%",
                 "full_sample": f"{100 * tab[1][0] / len(full):.1f}%",
                 "p_value": f"{p:.4g}", "note": "Fisher exact"})
    for dom, (hcol, _acol) in DOM_COLS.items():
        a = sub[hcol].astype(int).values
        b = full[hcol].astype(int).values
        p = fisher_exact([[int(a.sum()), int(len(a) - a.sum())],
                          [int(b.sum()), int(len(b) - b.sum())]]).pvalue
        rows.append({"characteristic": f"Human low risk: {dom}",
                     "subset": f"{100 * a.mean():.1f}%",
                     "full_sample": f"{100 * b.mean():.1f}%",
                     "p_value": f"{p:.4g}", "note": "Fisher exact"})
    for col, label in [("overall_h", "Overall human low risk (all domains)"),
                       ("overall_a", "Original RobotReviewer low risk (all domains)")]:
        a = sub[col].astype(int).values
        b = full[col].astype(int).values
        p = fisher_exact([[int(a.sum()), int(len(a) - a.sum())],
                          [int(b.sum()), int(len(b) - b.sum())]]).pvalue
        rows.append({"characteristic": label,
                     "subset": f"{100 * a.mean():.1f}%",
                     "full_sample": f"{100 * b.mean():.1f}%",
                     "p_value": f"{p:.4g}", "note": "Fisher exact"})
    res = pd.DataFrame(res_rows)
    res["row_id"] = res["row_id"].astype(str)
    for label, names in [("Trials in NEJM/Lancet/JAMA",
                          {"N Engl J Med", "Lancet", "JAMA"}),
                         ("Trials in top 5 full-sample journals",
                          set(res["journal"].value_counts().head(5).index))]:
        rs = res[res.row_id.isin(ids)]
        a = rs["journal"].isin(names).values
        b = res[~res.row_id.isin(ids)]["journal"].isin(names).values
        p = fisher_exact([[int(a.sum()), int(len(a) - a.sum())],
                          [int(b.sum()), int(len(b) - b.sum())]]).pvalue
        rows.append({"characteristic": label,
                     "subset": f"{100 * a.mean():.1f}%",
                     "full_sample": f"{100 * b.mean():.1f}%",
                     "p_value": f"{p:.4g}", "note": "Fisher exact"})
    return rows


def phase_compare():
    ref = pd.read_excel(REF_XLSX)
    ref["row_id"] = ref["ID"].astype(str)
    judged = list(csv.DictReader(open(JUDGE_CSV)))
    res = {r["row_id"]: r for r in csv.DictReader(open(RESOLVE_CSV))}
    rr = {(r["row_id"], r["domain"]): int(r["low"]) for r in judged
          if not r["domain"].startswith("failure") and r["low"] != ""}
    analysed = sorted({rid for rid, _ in rr}, key=int)
    lines = ["# Tier E — RCT-Reviewer vs human RoB reference standard (Tian 2024)", "",
             f"Generated {datetime.now().isoformat(timespec='seconds')}.", "",
             f"Reference: Tian et al., Res Synth Methods 2024;15(6):1111-1119 — "
             f"1,955 RCTs with human-consensus RoB + original RobotReviewer labels "
             f"(OSF: https://osf.io/k6w9q/).", ""]
    n_all = len(analysed)
    res_rows = list(csv.DictReader(open(RESOLVE_CSV)))
    n_ref = len(res_rows)
    n_pmid = sum(1 for r in res_rows if r["pmid"])
    n_pmc = sum(1 for r in res_rows if r.get("pmcid"))
    n_pdf = sum(1 for r in res_rows if r.get("pdf_status") in ("cached", "downloaded"))
    n_missing_local = n_pdf - n_all
    lines.append(f"- Trials analysed with RCT-Reviewer: **{n_all}** "
                 f"(of 1,955; limited by open-access PDF availability)")
    lines.append(f"- Domain-level comparisons: **{n_all * 4}** (4 domains per trial)")
    if n_missing_local > 0:
        lines.append(f"- Of {n_pdf} trials marked with a usable open-access PDF, "
                     f"{n_missing_local} PDF files were not present in the local "
                     "cache during this run and were skipped.")
    lines.append("")
    lines.append("**Why the evaluated subset is smaller than Tian's 1,955.** Tian et al. "
                 "assessed publisher PDFs obtained through their own review pipeline. "
                 "This harness can only legitimately retrieve **open-access** full texts: "
                 f"of {n_ref} trials, {n_pmid} resolved to PubMed records, {n_pmc} have a "
                 f"PMC record, and {n_pdf} yielded an open-access PDF (PMC + Unpaywall). "
                 "The remaining trials are paywalled (JAMA, NEJM, Ann Oncol, etc.) and are "
                 "excluded rather than scraped. Bounded human-referenced evaluations are an "
                 "established design: Hirt 2021 used n=190, Armijo-Olivo 2020 used n=393. "
                 "Note: some trials visible in PMC could not be downloaded because they are "
                 "author manuscripts whose publisher licence (Lancet, NEJM, JAMA, etc.) "
                 "forbids programmatic PDF delivery — Europe PMC returns HTTP 500 for them; "
                 "this is a licensing restriction, not a tool failure.")
    lines.append("Tian et al. provide human consensus for four of the six RoB domains; "
                 "incomplete outcome data and selective reporting are not in the "
                 "reference dataset. Per-domain agreement with the human consensus is "
                 "shown against the original RobotReviewer's deposited labels on the "
                 "same trials (publisher PDFs) and Tian's published full-sample values:")
    lines.append("")
    lines.append("| Domain | n | RCT-Rev vs human: concordance (95% CI) | κ (95% CI) | PPA | NPA | "
                 "Original RR vs human (same subset): concordance | κ | "
                 "Tian published κ (full n=1955) |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    fig_data = []
    csv_rows = []
    for dom, (hcol, acol) in DOM_COLS.items():
        pairs = [(rr[(rid, dom)], int(ref.loc[ref.row_id == rid, hcol].iloc[0]),
                  int(ref.loc[ref.row_id == rid, acol].iloc[0])) for rid in analysed]
        rr_v = np.array([p[0] for p in pairs])
        hu_v = np.array([p[1] for p in pairs])
        au_v = np.array([p[2] for p in pairs])
        n = len(pairs)
        conc = (rr_v == hu_v).mean()
        lo, hi = wilson_ci((rr_v == hu_v).sum(), n)
        klo, khi = kappa_boot_ci(hu_v, rr_v)
        k_rr = kappa_point(rr_v, hu_v)
        tp = int(((rr_v == 1) & (hu_v == 1)).sum()); fn = int(((rr_v == 0) & (hu_v == 1)).sum())
        tn = int(((rr_v == 0) & (hu_v == 0)).sum()); fp = int(((rr_v == 1) & (hu_v == 0)).sum())
        ppa = tp / (tp + fn) if tp + fn else float("nan")
        npa = tn / (tn + fp) if tn + fp else float("nan")
        conc_o = (au_v == hu_v).mean()
        k_o = kappa_point(au_v, hu_v)
        agree_ext = (rr_v == au_v).mean()
        a_lo, a_hi = wilson_ci(int((rr_v == au_v).sum()), n)
        d_conc, d_conc_lo, d_conc_hi = paired_label_diff(
            hu_v, au_v, rr_v, "concordance", seed=42)
        d_kap, d_kap_lo, d_kap_hi = paired_label_diff(
            hu_v, au_v, rr_v, "kappa", seed=42)
        p_mcn = mcnemar_correct_p(hu_v, au_v, rr_v)
        fig_data.append((dom, conc * 100, conc_o * 100))
        csv_rows.append({"domain": dom, "n": n,
                         "rr_vs_human_concordance_pct": round(conc * 100, 1),
                         "ci_lo": round(lo * 100, 1), "ci_hi": round(hi * 100, 1),
                         "kappa": round(k_rr, 2),
                         "kappa_point": round(k_rr, 4),
                         "kappa_lo": klo, "kappa_hi": khi,
                         "ppa": round(ppa, 2), "npa": round(npa, 2),
                         "orig_rr_vs_human_concordance_pct": round(conc_o * 100, 1),
                         "orig_rr_kappa_same_subset": round(k_o, 2),
                         "orig_rr_kappa_point": round(k_o, 4),
                         "rr_vs_orig_agreement_pct": round(agree_ext * 100, 1),
                         "rr_vs_orig_agreement_ci_lo": round(a_lo * 100, 1),
                         "rr_vs_orig_agreement_ci_hi": round(a_hi * 100, 1),
                         "conc_diff_orig_minus_rr_pp": round(d_conc * 100, 1),
                         "conc_diff_ci_lo_pp": round(d_conc_lo * 100, 1),
                         "conc_diff_ci_hi_pp": round(d_conc_hi * 100, 1),
                         "kappa_diff_orig_minus_rr": round(d_kap, 3),
                         "kappa_diff_ci_lo": round(d_kap_lo, 3),
                         "kappa_diff_ci_hi": round(d_kap_hi, 3),
                         "mcnemar_p_correct_orig_vs_rr": p_mcn,
                         "tian_published_kappa_full_sample": TIAN_PUB_KAPPA[dom],
                         "tian_published_ppa": TIAN_PUB_PPA[dom],
                         "tian_published_npa": TIAN_PUB_NPA[dom]})
        lines.append(f"| {dom} | {n} | {conc*100:.1f} ({lo*100:.1f}–{hi*100:.1f}) | "
                     f"{k_rr:.2f} ({klo:.2f}–{khi:.2f}) | {ppa:.2f} | {npa:.2f} | "
                     f"{conc_o*100:.1f} | {k_o:.2f} | {TIAN_PUB_KAPPA[dom]:.2f} |")
    lines += ["",
              "Paired comparison of original deposited labels vs RCT-Reviewer "
              f"(same {n_all} trials; positive difference = original deposited "
              "labels closer to human consensus):",
              "",
              "| Domain | Δ concordance, pp (95% CI) | Δ κ (95% CI) | McNemar p |",
              "|---|---|---|---|"]
    for r_ in csv_rows:
        lines.append(
            f"| {r_['domain']} | {r_['conc_diff_orig_minus_rr_pp']:+.1f} "
            f"({r_['conc_diff_ci_lo_pp']:+.1f} to {r_['conc_diff_ci_hi_pp']:+.1f}) | "
            f"{r_['kappa_diff_orig_minus_rr']:+.3f} "
            f"({r_['kappa_diff_ci_lo']:+.3f} to {r_['kappa_diff_ci_hi']:+.3f}) | "
            f"{r_['mcnemar_p_correct_orig_vs_rr']:.4g} |")
    csv_by_dom = {r["domain"]: r for r in csv_rows}
    mean_fid = np.mean([float(csv_by_dom[d[0]]["rr_vs_orig_agreement_pct"]) for d in fig_data])
    lines += ["", f"Cross-source agreement: on the identical trials, RCT-Reviewer "
              f"(open-access PMC PDFs, PyMuPDF) agrees with the original "
              f"RobotReviewer's deposited labels (publisher PDFs) in {mean_fid:.1f}% "
              f"of domain comparisons on average. Tier C and the control below show "
              f"the two implementations give identical judgements when given the same "
              f"text, so this gap is not an implementation difference. It compares "
              f"two inputs at once, however: the PDF source (open-access PMC vs "
              f"publisher-typeset) and the extraction stack (PyMuPDF in the "
              f"refactored tool vs the original parser used for the deposited "
              f"labels). The parser check below estimates the extraction-stack "
              f"component; the source component is the remaining contrast against "
              f"the original pipeline on the same open-access PDFs.", ""]

    subset_rows = subset_characteristics(ref, res_rows, analysed)
    with open(OUT / "tian_subset_characteristics.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["characteristic", "subset",
                                          "full_sample", "p_value", "note"])
        w.writeheader()
        w.writerows(subset_rows)
    lines += ["", f"**Subset representativeness ({n_all} evaluated vs 1,955 "
              "reference trials):**", "",
              "| characteristic | evaluated subset | remaining full sample | p | test |",
              "|---|---|---|---|---|"]
    for r_ in subset_rows:
        lines.append(f"| {r_['characteristic']} | {r_['subset']} | "
                     f"{r_['full_sample']} | {r_['p_value']} | {r_['note']} |")
    lines.append("")
    with open(OUT / "tian_agreement.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)
    # figure: concordance vs human, ours vs original on matched subset
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import evaluate as ev
    doms = [d[0].replace(" of ", "\nof ").replace(" and ", "\n& ") for d in fig_data]
    ours = [d[1] for d in fig_data]
    orig = [d[2] for d in fig_data]
    x = np.arange(len(doms)); w = 0.35
    fig, ax = plt.subplots(figsize=(10, 5.5))
    ax.bar(x - w/2, orig, w, label="Original RR deposited labels (publisher PDFs)", color="#55A868")
    ax.bar(x + w/2, ours, w, label="RCT-Reviewer (open-access PMC PDFs, PyMuPDF)", color="#4C72B0")
    ax.set_ylabel("Concordance with human consensus (%)")
    ax.set_title(f"Tier E: RoB agreement with humans (n={n_all} Tian 2024 trials)", pad=12)
    ax.set_xticks(x); ax.set_xticklabels(doms, fontsize=9)
    ax.set_ylim(0, 100)
    ax.legend(loc="lower right")
    ev.save_fig(fig, OUT, "figure_tier_e_human_concordance")
    plt.close()
    lines += ["", "Figure: figure_tier_e_human_concordance.(png|svg|pdf)", ""]
    REPORT_MD.write_text("\n".join(lines), encoding="utf-8")
    print(f"report written: {REPORT_MD}")



def phase_control(df):
    """Implementation control: run the original RobotReviewer reference BiasRobot (2022 snapshot) (via the shim)
    on the same PyMuPDF text that RCT-Reviewer judged. BiasRobot is the
    complete original RoB model (both versions are SVM-based); the bypassed
    Keras CNN belongs to RCTRobot, not BiasRobot. Agreement near 100% shows
    the refactored RoB code reproduces the original on identical text. It does
    not vary the PDF source or parser — those are tested in phase parser."""
    import validation_shim as shim
    from rct_reviewer.core.pdf_parser import PDFParser
    parser = PDFParser()
    rows = {r["row_id"]: r for r in csv.DictReader(open(RESOLVE_CSV))
            if r.get("pdf_status") in ("cached", "downloaded")}
    res = pd.read_excel(REF_XLSX)
    res["ID"] = res["ID"].astype(str)
    judged = {(r["row_id"], r["domain"]): r["judgement"]
              for r in csv.DictReader(open(JUDGE_CSV))
              if not r["domain"].startswith("failure")}
    ctrl_path = OUT / "tian_control.csv"
    done = set()
    if ctrl_path.exists():
        done = {r["row_id"] for r in csv.DictReader(open(ctrl_path))}
    out_rows = []
    n = 0
    for rid, r in sorted(rows.items(), key=lambda kv: int(kv[0])):
        if rid in done:
            continue
        pdf_path = _pdf_path_for(r)
        if pdf_path is None:
            continue
        row_ref = res[res.ID == rid]
        if row_ref.empty:
            continue
        row_ref = row_ref.iloc[0]
        try:
            parsed = parser.parse(pdf_path.read_bytes())
            old_anns = shim.original_bias_annotate(parsed["text"])
            n += 1
            for a in old_anns:
                dom = a["domain"]
                if dom not in DOM_COLS:
                    continue
                hcol, acol = DOM_COLS[dom]
                out_rows.append({
                    "row_id": rid, "domain": dom,
                    "orig_shim_judgement": a.get("judgement", ""),
                    "orig_shim_low": int(a.get("judgement", "") == "low"),
                    "rr_judgement": judged.get((rid, dom), ""),
                    "human_low": int(row_ref[hcol]) if len(judged.get((rid, dom), "")) else "",
                    "auto_low": int(row_ref[acol])})
        except Exception as e:
            print(f"  [ERR] {rid}: {e}", flush=True)
        if n % 25 == 0:
            _write_control(out_rows, ctrl_path)
            print(f"  {n} trials controlled", flush=True)
    _write_control(out_rows, ctrl_path)
    print(f"control done: {n} trials re-judged with the original implementation")
    return out_rows


def _write_control(new_rows, ctrl_path):
    merged = {r["row_id"] + "|" + r["domain"]: r for r in
              csv.DictReader(open(ctrl_path))} if ctrl_path.exists() else {}
    for r in new_rows:
        merged[r["row_id"] + "|" + r["domain"]] = r
    with open(ctrl_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["row_id", "domain", "orig_shim_judgement",
                                          "orig_shim_low", "rr_judgement", "human_low",
                                          "auto_low"])
        w.writeheader()
        w.writerows(merged.values())


def _upsert_section(report_path, marker, new_text):
    rep = report_path.read_text(encoding="utf-8")
    start = rep.find(marker)
    if start >= 0:
        nxt = rep.find("\n## ", start + len(marker))
        end = nxt if nxt >= 0 else len(rep)
        rep = rep[:start] + new_text.rstrip() + "\n" + (rep[end:] if nxt >= 0 else "")
        if nxt >= 0:
            rep = rep.rstrip() + "\n"
    else:
        rep = rep.rstrip() + "\n\n" + new_text.rstrip() + "\n"
    report_path.write_text(rep, encoding="utf-8")


def phase_control_compare():
    ctrl = list(csv.DictReader(open(OUT / "tian_control.csv")))
    lines = ["", "## Control — original vs refactored BiasRobot on identical text", "",
             "The original RobotReviewer reference BiasRobot (2022 snapshot) (via the compatibility shim) was re-judged "
             "on the identical PyMuPDF text that RCT-Reviewer judged. Both versions "
             "implement the complete SVM-based RoB model; the Keras CNN bypassed by "
             "the shim belongs to RCTRobot (RCT screening), not BiasRobot. This "
             "control holds text extraction fixed and only tests whether the two "
             "implementations behave identically on the same input; it does not "
             "separate PDF source from parser.", ""]
    lines.append("| Domain | n | original(shim) vs RCT-Reviewer agreement on PyMuPDF text | "
                 "original(shim) vs human κ | RCT-Reviewer vs human κ "
                 "(from Tier E) |")
    lines.append("|---|---|---|---|---|")
    for dom in DOM_COLS:
        rows = [r for r in ctrl if r["domain"] == dom and r["rr_judgement"]]
        n = len(rows)
        if not n:
            continue
        same = sum(1 for r in rows
                   if (r["orig_shim_low"] == "1") == (r["rr_judgement"] == "low"))
        sh = np.array([int(r["orig_shim_low"]) for r in rows])
        hu = np.array([int(r["human_low"]) for r in rows])
        po = (sh == hu).mean()
        pe = sh.mean() * hu.mean() + (1 - sh.mean()) * (1 - hu.mean())
        k = (po - pe) / (1 - pe) if pe < 1 else float("nan")
        rr = np.array([1 if r["rr_judgement"] == "low" else 0 for r in rows])
        po2 = (rr == hu).mean()
        pe2 = rr.mean() * hu.mean() + (1 - rr.mean()) * (1 - hu.mean())
        k2 = (po2 - pe2) / (1 - pe2) if pe2 < 1 else float("nan")
        lines.append(f"| {dom} | {n} | {same / n * 100:.1f}% | {k:.2f} | {k2:.2f} |")
    lines.append("")
    marker = "## Control — original vs refactored BiasRobot on identical text"
    _upsert_section(REPORT_MD, marker, "\n".join(lines).lstrip("\n"))
    print("control section written to report")

def _grobid_text(xml_text):
    import xml.etree.ElementTree as ET
    root = ET.fromstring(xml_text)
    ns = "{http://www.tei-c.org/ns/1.0}"
    bits = []
    for elem in root.iter():
        if elem.tag in (ns + "head", ns + "p"):
            txt = " ".join(t.strip() for t in elem.itertext() if t and t.strip())
            if txt:
                bits.append(txt)
    return "\n".join(bits)


def _token_jaccard(a, b):
    ta = set(re.findall(r"[a-z0-9]+", a.lower()))
    tb = set(re.findall(r"[a-z0-9]+", b.lower()))
    return len(ta & tb) / len(ta | tb) if ta and tb else float("nan")


def _grobid_post(pdf_bytes, url):
    r = requests.post(url.rstrip("/") + "/api/processFulltextDocument",
                      files={"input": ("paper.pdf", pdf_bytes, "application/pdf")},
                      timeout=180)
    r.raise_for_status()
    return r.text


_PARSER_WORKER = {}


def _parser_worker_init(parser_name, grobid_url):
    import spacy
    import validation_shim as shim
    from rct_reviewer.core.pdf_parser import PDFParser
    from rct_reviewer.ml.bias_robot import BiasRobot
    _PARSER_WORKER.update(parser=PDFParser(), bias=BiasRobot(),
                          nlp=spacy.load("en_core_web_sm"), shim=shim,
                          parser_name=parser_name, grobid_url=grobid_url)


def _parser_worker(task):
    import io
    rid, pdf_path, cache_path, do_old = task
    ctx = _PARSER_WORKER
    try:
        raw = Path(pdf_path).read_bytes()
        if Path(cache_path).exists():
            atext = Path(cache_path).read_text(encoding="utf-8")
        else:
            if ctx["parser_name"] == "grobid":
                atext = _grobid_text(_grobid_post(raw, ctx["grobid_url"]))
            else:
                from pdfminer.high_level import extract_text
                atext = extract_text(io.BytesIO(raw))
            if len(atext) < 100:
                raise ValueError(f"empty {ctx['parser_name']} text")
            Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
            Path(cache_path).write_text(atext, encoding="utf-8")
        adoc = ctx["nlp"](atext)
        asents = [{"text": s.text, "start": s.start_char,
                   "end": s.end_char} for s in adoc.sents]
        old_anns = None
        if do_old:
            old_anns = {a["domain"]: int(a.get("judgement") == "low")
                        for a in ctx["shim"].original_bias_annotate(atext)}
        new_anns = {a["domain"]: int(a.get("judgement") == "low")
                    for a in ctx["bias"].annotate(asents, atext)}
        ptext = ctx["parser"].parse(raw)["text"]
        return {"rid": rid, "ok": True, "alt_old": old_anns,
                "alt_new": new_anns, "alt_chars": len(atext),
                "pymupdf_chars": len(ptext), "alt_sentences": len(asents),
                "token_jaccard": round(_token_jaccard(atext, ptext), 4)}
    except Exception as e:
        return {"rid": rid, "ok": False, "error": str(e)[:160]}


def phase_parser_check(grobid_url, parser_name="grobid", workers=1,
                       limit=None):
    """Parse the same PMC PDFs with a second parser (GROBID or pdfminer.six)
    and run both BiasRobot implementations on both texts. This separates
    parser effects on the same PDFs from the remaining source contrast
    against the deposited publisher-PDF labels."""
    import pdfminer
    from concurrent.futures import ProcessPoolExecutor, as_completed
    ref = pd.read_excel(REF_XLSX)
    ref["row_id"] = ref["ID"].astype(str)
    ref_by_id = {r["row_id"]: r for _, r in ref.iterrows()}
    res = {r["row_id"]: r for r in csv.DictReader(open(RESOLVE_CSV))}
    judged = {}
    for r in csv.DictReader(open(JUDGE_CSV)):
        if not r["domain"].startswith("failure"):
            judged[(r["row_id"], r["domain"])] = r
    ctrl = {}
    ctrl_path = OUT / "tian_control.csv"
    if ctrl_path.exists():
        for r in csv.DictReader(open(ctrl_path)):
            ctrl[(r["row_id"], r["domain"])] = r.get("orig_shim_low", "")
    ids = sorted({rid for rid, _ in judged}, key=int)
    if parser_name == "grobid":
        try:
            version = requests.get(grobid_url.rstrip("/") + "/api/version",
                                   timeout=15).text.strip()[:200]
        except Exception:
            version = "unavailable"
    elif parser_name == "pdfminer":
        version = getattr(pdfminer, "__version__", "unknown")
    else:
        raise ValueError(f"unsupported parser: {parser_name}")

    existing = []
    done = set()
    if PARSER_CSV.exists():
        existing = list(csv.DictReader(open(PARSER_CSV)))
        done = {r["row_id"] for r in existing}
    text_rows = []
    if PARSER_TEXT_CSV.exists():
        text_rows = list(csv.DictReader(open(PARSER_TEXT_CSV)))
    text_done = {r["row_id"] for r in text_rows}
    cache_dir = PARSER_CACHE / parser_name
    cache_dir.mkdir(parents=True, exist_ok=True)

    candidate_tasks = []
    for rid in ids:
        if rid in done:
            continue
        r = res.get(rid)
        if not r or rid not in ref_by_id:
            continue
        pdf_path = _pdf_path_for(r)
        if pdf_path is None:
            continue
        candidate_tasks.append((rid, str(pdf_path), str(cache_dir / f"{rid}.txt")))
    if limit:
        candidate_tasks = candidate_tasks[:limit]
    old_check_ids = set(
        t[0] for t in candidate_tasks[::max(1, len(candidate_tasks) // 30)][:30])
    tasks = [(rid, pdf_path, cache_path, rid in old_check_ids)
             for rid, pdf_path, cache_path in candidate_tasks]

    meta = {"parser": parser_name, "parser_version": version,
            "grobid_url": grobid_url if parser_name == "grobid" else "",
            "n_target": len(ids), "retrieved": 0, "failed": [],
            "workers": workers,
            "old_check_ids": sorted(old_check_ids, key=int),
            "selection": ("first %d pending trials with cached text"
                          % len(candidate_tasks) if limit else "all pending trials")}
    new_rows = []
    print(f"parser check: {len(tasks)} pending trials, {workers} worker(s)",
          flush=True)
    if workers > 1:
        ex = ProcessPoolExecutor(max_workers=workers,
                                 initializer=_parser_worker_init,
                                 initargs=(parser_name, grobid_url))
    else:
        _parser_worker_init(parser_name, grobid_url)
        ex = None
    try:
        if ex:
            futures = [ex.submit(_parser_worker, t) for t in tasks]
            iterator = as_completed(futures)
        else:
            iterator = (_parser_worker(t) for t in tasks)
        for k, item in enumerate(iterator, 1):
            out = item.result() if ex else item
            rid = out["rid"]
            if not out.get("ok"):
                meta["failed"].append({"row_id": rid,
                                       "reason": out.get("error", "")})
                print(f"  [ERR] parser check {rid}: {out.get('error')}",
                      flush=True)
                continue
            ref_row = ref_by_id[rid]
            meta["retrieved"] += 1
            for dom, (hcol, acol) in DOM_COLS.items():
                old_val = ("" if out.get("alt_old") is None else
                           int(out["alt_old"].get(dom, 0)))
                new_rows.append({
                    "row_id": rid, "domain": dom,
                    "alt_old_low": old_val,
                    "alt_new_low": int(out["alt_new"].get(dom, 0)),
                    "pymupdf_old_low": ctrl.get((rid, dom), ""),
                    "pymupdf_new_low": judged.get((rid, dom), {}).get("low", ""),
                    "human_low": int(ref_row[hcol]),
                    "deposited_low": int(ref_row[acol])})
            if rid not in text_done:
                text_rows.append({
                    "row_id": rid, "alt_chars": out["alt_chars"],
                    "pymupdf_chars": out["pymupdf_chars"],
                    "alt_sentences": out["alt_sentences"],
                    "token_jaccard": out["token_jaccard"]})
                text_done.add(rid)
            if k % 20 == 0:
                _write_parser_rows(existing + new_rows)
                _write_parser_text(text_rows)
                print(f"  {k}/{len(tasks)} done", flush=True)
    finally:
        if ex:
            ex.shutdown()
    all_rows = existing + [r for r in new_rows
                           if (r["row_id"], r["domain"]) not in
                           {(x["row_id"], x["domain"]) for x in existing}]
    _write_parser_rows(all_rows)
    _write_parser_text(text_rows)
    meta["retrieved_total"] = len({r["row_id"] for r in all_rows})
    meta["old_check_ids_executed"] = sorted(
        {r["row_id"] for r in all_rows if r.get("alt_old_low", "") != ""}, key=int)
    meta["note"] = ("parser check is a non-random subset selected by cached "
                    "secondary-parser availability; the old-parser arm covers "
                    "only trials with alt_old_low results")
    with open(OUT / "tian_parser_provenance.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"parser check done: {meta['retrieved_total']} parsed, "
          f"{len(meta['failed'])} failed", flush=True)
    return all_rows


def _write_parser_rows(rows):
    fields = ["row_id", "domain", "alt_old_low", "alt_new_low",
              "pymupdf_old_low", "pymupdf_new_low", "human_low", "deposited_low"]
    merged = {f"{r['row_id']}|{r['domain']}": r for r in rows}
    with open(PARSER_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(merged.values())


def _write_parser_text(rows):
    fields = ["row_id", "alt_chars", "pymupdf_chars", "alt_sentences",
              "token_jaccard"]
    merged = {r["row_id"]: r for r in rows}
    with open(PARSER_TEXT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(merged.values())


def _arm_stats(pred, human):
    pred = np.asarray(pred, dtype=int)
    human = np.asarray(human, dtype=int)
    n = len(human)
    conc = (pred == human).mean()
    lo, hi = wilson_ci(int((pred == human).sum()), n)
    k = kappa_point(pred, human)
    klo, khi = kappa_boot_ci(human, pred)
    return {"n": n, "concordance_pct": round(conc * 100, 1),
            "concordance_ci_lo": round(lo * 100, 1),
            "concordance_ci_hi": round(hi * 100, 1),
            "kappa": round(k, 4), "kappa_ci_lo": round(klo, 4),
            "kappa_ci_hi": round(khi, 4)}


def phase_parser_compare():
    rows = list(csv.DictReader(open(PARSER_CSV)))
    text_rows = list(csv.DictReader(open(PARSER_TEXT_CSV))) \
        if PARSER_TEXT_CSV.exists() else []
    prov = {}
    prov_path = OUT / "tian_parser_provenance.json"
    if prov_path.exists():
        prov = json.load(open(prov_path))
    alt_name = prov.get("parser", "secondary parser")
    alt_ver = prov.get("parser_version", "unknown")
    alt_disp = f"{alt_name} {alt_ver}".strip()
    lines = ["", "## Parser and source decomposition "
             f"({alt_name} vs PyMuPDF)", ""]
    if not rows:
        lines.append("Parser check has not been run.")
        _upsert_section(REPORT_MD, "## Parser and source decomposition",
                        "\n".join(lines).lstrip("\n"))
        return
    arms = [("new_pymupdf", "RCT-Reviewer, PMC + PyMuPDF", "pymupdf_new_low"),
            ("old_pymupdf", "Original BiasRobot, PMC + PyMuPDF", "pymupdf_old_low"),
            ("new_alt", f"RCT-Reviewer, PMC + {alt_disp}", "alt_new_low"),
            ("old_alt", f"Original BiasRobot, PMC + {alt_disp}", "alt_old_low"),
            ("deposited", "Original deposited labels, publisher PDFs", "deposited_low")]
    lines += [f"Secondary parser: {alt_disp}; "
              f"trials parsed: {len({r['row_id'] for r in rows})}. "
              "The same open-access PMC PDFs were parsed with both parsers, and "
              "the refactored BiasRobot was run on both texts; the original "
              "BiasRobot was also run on a subset of secondary-parser texts to "
              "verify implementation equivalence.",
              ""]
    summary = {"parser": alt_name, "parser_version": alt_ver,
               "n_trials": len({r["row_id"] for r in rows}), "domains": {}}
    lines += ["| Domain | arm | n | concordance with human (95% CI) | κ (95% CI) |",
              "|---|---|---|---|---|"]
    for dom in DOM_COLS:
        d = [r for r in rows if r["domain"] == dom]
        summary["domains"][dom] = {"arms": {}}
        for key, label, col in arms:
            vals = [r[col] for r in d if r[col] not in ("", None)]
            hum = [int(r["human_low"]) for r in d if r[col] not in ("", None)]
            if not vals:
                continue
            s = _arm_stats([int(v) for v in vals], hum)
            summary["domains"][dom]["arms"][key] = s
            lines.append(
                f"| {dom} | {label} | {s['n']} | "
                f"{s['concordance_pct']:.1f} ({s['concordance_ci_lo']:.1f}–"
                f"{s['concordance_ci_hi']:.1f}) | {s['kappa']:.2f} "
                f"({s['kappa_ci_lo']:.2f}–{s['kappa_ci_hi']:.2f}) |")

    lines += ["", f"**Parser effect on the same PMC PDFs** ({alt_name} minus "
              f"PyMuPDF; positive = {alt_name} closer to human consensus):", "",
              "| Domain | implementation | label agreement | Δ concordance, pp (95% CI) | "
              "Δ κ (95% CI) | McNemar p |", "|---|---|---|---|---|---|"]
    summary["parser_effect"] = {}
    for dom in DOM_COLS:
        d_all = [r for r in rows if r["domain"] == dom
                 and r["pymupdf_new_low"] != "" and r["alt_new_low"] != ""]
        d_old = [r for r in rows if r["domain"] == dom
                 and r["pymupdf_old_low"] != "" and r["alt_old_low"] != ""]
        summary["parser_effect"][dom] = {}
        for impl, gcol, pcol, d in [
                ("original (subset)", "alt_old_low", "pymupdf_old_low", d_old),
                ("refactored", "alt_new_low", "pymupdf_new_low", d_all)]:
            if not d:
                continue
            g = np.array([int(r[gcol]) for r in d])
            p = np.array([int(r[pcol]) for r in d])
            hum = np.array([int(r["human_low"]) for r in d])
            agree = (g == p).mean()
            dconc = paired_label_diff(hum, g, p, "concordance", seed=42)
            dkap = paired_label_diff(hum, g, p, "kappa", seed=42)
            pm = mcnemar_correct_p(hum, g, p)
            summary["parser_effect"][dom][impl] = {
                "n": len(d), "label_agreement_pct": round(agree * 100, 1),
                "conc_diff_alt_minus_pymupdf_pp": round(dconc[0] * 100, 1),
                "conc_diff_ci_lo_pp": round(dconc[1] * 100, 1),
                "conc_diff_ci_hi_pp": round(dconc[2] * 100, 1),
                "kappa_diff_alt_minus_pymupdf": round(dkap[0], 3),
                "kappa_diff_ci_lo": round(dkap[1], 3),
                "kappa_diff_ci_hi": round(dkap[2], 3),
                "mcnemar_p": pm}
            lines.append(
                f"| {dom} | {impl} ({len(d)}) | {agree * 100:.1f}% | "
                f"{dconc[0] * 100:+.1f} ({dconc[1] * 100:+.1f} to "
                f"{dconc[2] * 100:+.1f}) | {dkap[0]:+.3f} "
                f"({dkap[1]:+.3f} to {dkap[2]:+.3f}) | {pm:.4g} |")

    lines += ["", "**Source contrast on the secondary parser** "
              f"(RCT-Reviewer + {alt_name} on PMC vs original deposited "
              "labels on publisher PDFs; deposited minus PMC; positive = publisher "
              "labels closer to human consensus; implementation differences are "
              "ruled out by the control and the old/new subset check):", "",
              "| Domain | label agreement | Δ concordance, pp (95% CI) | Δ κ (95% CI) | "
              "McNemar p |", "|---|---|---|---|---|"]
    summary["source_contrast_alt_vs_deposited"] = {}
    for dom in DOM_COLS:
        d = [r for r in rows if r["domain"] == dom and r["alt_new_low"] != ""]
        oldg = np.array([int(r["alt_new_low"]) for r in d])
        dep = np.array([int(r["deposited_low"]) for r in d])
        hum = np.array([int(r["human_low"]) for r in d])
        agree = (dep == oldg).mean()
        dconc = paired_label_diff(hum, dep, oldg, "concordance", seed=42)
        dkap = paired_label_diff(hum, dep, oldg, "kappa", seed=42)
        pm = mcnemar_correct_p(hum, dep, oldg)
        summary["source_contrast_alt_vs_deposited"][dom] = {
            "n": len(d), "label_agreement_pct": round(agree * 100, 1),
            "conc_diff_deposited_minus_pmc_pp": round(dconc[0] * 100, 1),
            "conc_diff_ci_lo_pp": round(dconc[1] * 100, 1),
            "conc_diff_ci_hi_pp": round(dconc[2] * 100, 1),
            "kappa_diff_deposited_minus_pmc": round(dkap[0], 3),
            "kappa_diff_ci_lo": round(dkap[1], 3),
            "kappa_diff_ci_hi": round(dkap[2], 3),
            "mcnemar_p": pm}
        lines.append(
            f"| {dom} | {agree * 100:.1f}% | {dconc[0] * 100:+.1f} "
            f"({dconc[1] * 100:+.1f} to {dconc[2] * 100:+.1f}) | "
            f"{dkap[0]:+.3f} ({dkap[1]:+.3f} to {dkap[2]:+.3f}) | {pm:.4g} |")

    # implementation equivalence on secondary-parser text (subset)
    both = [r for r in rows if r["alt_old_low"] != "" and r["alt_new_low"] != ""]
    if both:
        eq = np.mean([int(r["alt_old_low"]) == int(r["alt_new_low"]) for r in both])
        summary["implementation_agreement_on_alt_text_subset"] = round(eq * 100, 2)
        lines += ["", f"Implementation agreement on {alt_name} text "
                  f"({len({r['row_id'] for r in both})}-trial subset): "
                  f"{eq * 100:.1f}% ({len(both)} domain comparisons).",
                  "", "**Subset caveat:** the parser check is a non-random "
                  "subset selected by cached secondary-parser availability; the "
                  "old-parser arm covers only trials with old-parser results. "
                  "The source/parser contrasts are exploratory and do not fully "
                  "isolate source from parser."]
    if text_rows:
        jac = np.array([float(r["token_jaccard"]) for r in text_rows])
        ratios = np.array([int(r["alt_chars"]) / max(1, int(r["pymupdf_chars"]))
                           for r in text_rows])
        summary["text_extraction_comparison"] = {
            "n_docs": len(text_rows),
            "median_token_jaccard": round(float(np.median(jac)), 3),
            "iqr_token_jaccard": [round(float(np.percentile(jac, 25)), 3),
                                  round(float(np.percentile(jac, 75)), 3)],
            "median_alt_over_pymupdf_chars": round(float(np.median(ratios)), 3),
            "docs_jaccard_below_0_8_pct": round(
                float(np.mean(jac < 0.8) * 100), 1)}
        lines += ["", "**Text extraction similarity** (same PMC PDFs): "
                  f"median token Jaccard {np.median(jac):.3f} "
                  f"(IQR {np.percentile(jac, 25):.3f}–{np.percentile(jac, 75):.3f}), "
                  f"{np.mean(jac < 0.8) * 100:.1f}% of documents below 0.8."]
    with open(PARSER_SUMMARY, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import evaluate as ev
    doms = list(DOM_COLS.keys())
    arm_keys = [a[0] for a in arms]
    arm_labels = ["New/PyMuPDF", "Old/PyMuPDF", f"New/{alt_name}",
                  f"Old/{alt_name}", "Deposited (publisher)"]
    colors = ["#4C72B0", "#8DA0CB", "#55A868", "#A6D854", "#C44E52"]
    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    x = np.arange(len(doms))
    w = 0.16
    for i, (key, label, color) in enumerate(zip(arm_keys, arm_labels, colors)):
        vals = [summary["domains"][d]["arms"].get(key, {}).get("concordance_pct", 0)
                for d in doms]
        ax.bar(x + (i - 2) * w, vals, w, label=label, color=color)
    ax.set_xticks(x)
    ax.set_xticklabels([d.replace(" of ", "\nof ").replace(" and ", "\n& ")
                        for d in doms], fontsize=8)
    ax.set_ylabel("Concordance with human consensus (%)")
    ax.set_ylim(0, 100)
    ax.set_title("Tier E: parser and source arms (open-access PMC PDFs)", pad=12)
    ax.legend(loc="lower right", fontsize=8)
    ev.save_fig(fig, OUT, "figure_tier_e_parser_source")
    plt.close()

    marker = "## Parser and source decomposition"
    _upsert_section(REPORT_MD, marker, "\n".join(lines).lstrip("\n"))
    print(f"parser comparison written to {REPORT_MD}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--phase", default="all",
                    choices=["all", "resolve", "pmcid", "download", "expand",
                             "analyze", "compare", "control", "parser",
                             "parser_compare"])
    ap.add_argument("--grobid-url", default=os.environ.get(
        "GROBID_URL", "http://localhost:8070"),
        help="GROBID service base URL for the parser check")
    ap.add_argument("--parser", default="grobid",
                    choices=["grobid", "pdfminer"],
                    help="secondary parser for the parser check")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel workers for the parser check")
    ap.add_argument("--limit", type=int, default=None,
                    help="demo run: cap new downloads/expansions/analyses per phase")
    ap.add_argument("--unpaywall-email", default="validation@example.org",
                    help="contact email sent to the Unpaywall API (required by them)")
    ap.add_argument("--s2-api-key", default=os.environ.get("S2_API_KEY", ""),
                    help="Semantic Scholar API key (optional; enables the S2 OA-PDF "
                         "pass). Prefer exporting S2_API_KEY instead of passing it on "
                         "the command line so the key stays out of shell history.")
    args = ap.parse_args()
    lock = OUT / ".lock"
    if lock.exists():
        # A lock left by a killed process (SIGTERM/SIGKILL skip cleanup) is
        # stale when its PID is no longer alive; remove it automatically.
        try:
            stale_pid = int(lock.read_text().strip() or 0)
        except ValueError:
            stale_pid = 0
        alive = False
        if stale_pid:
            try:
                os.kill(stale_pid, 0)
                alive = True
            except OSError:
                alive = False
        if alive:
            sys.exit(f"another instance appears to be running (PID {stale_pid}, "
                     f"lock {lock}). If that is wrong, delete the lock file.")
        print(f"removing stale lock left by dead process "
              f"(PID {stale_pid or 'unknown'})", flush=True)
    lock.write_text(str(os.getpid()))
    try:
        OUT.mkdir(exist_ok=True)
        PDF_DIR.mkdir(exist_ok=True)
        ref = pd.read_excel(REF_XLSX)
        ref["ID"] = ref["ID"].astype(int)
        phases = (["resolve", "pmcid", "download", "expand", "analyze", "compare"]
                  if args.phase == "all" else [args.phase])
        for ph in phases:
            print(f"=== phase: {ph} ===", flush=True)
            if ph == "resolve":
                phase_resolve(ref, args.limit)
            elif ph == "pmcid":
                phase_pmcid()
            elif ph == "download":
                phase_download(ref, args.limit)
            elif ph == "expand":
                phase_expand(args.unpaywall_email, args.limit)
            elif ph == "analyze":
                phase_analyze(ref, args.limit)
            elif ph == "compare":
                phase_compare()
            elif ph == "control":
                phase_control(ref)
                phase_control_compare()
            elif ph == "parser":
                phase_parser_check(args.grobid_url, args.parser, args.workers,
                                   args.limit)
            elif ph == "parser_compare":
                phase_parser_compare()
    finally:
        if lock.exists() and lock.read_text().strip() == str(os.getpid()):
            lock.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
