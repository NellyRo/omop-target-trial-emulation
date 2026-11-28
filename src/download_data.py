"""Download the MIMIC-IV Demo in OMOP CDM format (v0.9) and verify it with SHA-256.

Sources
-------
1. **PhysioNet, MIMIC-IV demo data in the OMOP Common Data Model, v0.9** (open access,
   ODbL): https://physionet.org/content/mimic-iv-demo-omop/0.9/
   Core CDM tables are downloaded from ``1_omop_data_csv/`` and checked against the
   SHA-256 sums PhysioNet publishes for this release (pinned below).
2. **NLM RxNav NDC lookup.** The demo ships only MIMIC *source* vocabularies
   (``2b_concept.csv``); the standard OMOP vocabularies (RxNorm, SNOMED, LOINC) are not
   redistributed. 84% of ``drug_exposure`` rows identify the product only by an 11-digit
   NDC in ``drug_source_value``. Each NDC is resolved to its RxNorm name with the public
   NLM RxNav API (``/REST/ndcstatus.json``) and cached as ``data/raw/ndc_rxnav.json``.

Reproducibility
---------------
``reports/data_manifest.json`` (tracked in Git) pins the SHA-256 of every file. A normal run
downloads everything and verifies it. PhysioNet files must also match PhysioNet's published
sums. If any file differs from the manifest (for example RxNav updates a drug name), the
script stops and lists the changes. ``--accept-new-version`` accepts them and re-pins.

Usage:
    python src/download_data.py
    python src/download_data.py --accept-new-version
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import logging
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
MANIFEST = REPO_ROOT / "reports" / "data_manifest.json"

BASE = "https://physionet.org/files/mimic-iv-demo-omop/0.9/1_omop_data_csv/"
# Published by PhysioNet in https://physionet.org/files/mimic-iv-demo-omop/0.9/SHA256SUMS.txt
PHYSIONET_SHA256 = {
    "person.csv": "f816b5c57d8b13858a3c924e2cf8d30d838f2eb5e50ffcf74f0339448d0e831f",
    "visit_occurrence.csv": "ee4f46e12beef45ae0447277b291b0b6af64f3f74207cfc48a92d15bfd5c16f2",
    "visit_detail.csv": "453cc7b767e9b6755956f2b1fa2da95219a1263970014a7928468b6bc2109a69",
    "condition_occurrence.csv": "1eb2a5a62c3cc30816fa49f92910e7d63fa55910c27b26a05e3e704ebf13f4e1",
    "drug_exposure.csv": "f3805d399ec2b44ab33c49c8ed81fa03e2092275e67d6d38397573ea0d52068f",
    "measurement.csv": "c00f9e13e0fcaee304ea90da4898bd9d075912eea8b92455516df4e975387ed1",
    "death.csv": "c24291bf78df8673e4c352e01ab5ea8db6989135228c348130c54f2d3f132db4",
    "observation_period.csv": "b0c263713d3bc71059e9673a9890f855171ab94e14355afba517c96a0c4109f8",
    "care_site.csv": "b69af64540f58b3a8a52dc07bf710315b3a376af242afab7ad9d7b4cf47c92b2",
    "2b_concept.csv": "c18c0597de0d302e9677b4c7bcc56746b15dfeca3431006a60310945299595e7",
}
RXNAV = "https://rxnav.nlm.nih.gov/REST/ndcstatus.json"
NDC_FILE = "ndc_rxnav.json"

log = logging.getLogger("download_data")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, retries: int = 4) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            with requests.get(url, stream=True, timeout=300) as r:
                r.raise_for_status()
                with tmp.open("wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
            tmp.replace(dest)
            return
        except requests.RequestException as exc:
            wait = 2 ** attempt
            log.warning("Attempt %d/%d failed for %s (%s); retrying in %ds", attempt, retries, dest.name, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"Failed to download {url}")


def _rxnav_one(session: requests.Session, ndc: str) -> tuple[str, dict]:
    for attempt in range(5):
        try:
            r = session.get(RXNAV, params={"ndc": ndc}, timeout=60)
            r.raise_for_status()
            s = r.json().get("ndcStatus", {}) or {}
            return ndc, {"status": s.get("status"), "rxcui": s.get("rxcui"), "name": s.get("conceptName")}
        except (requests.RequestException, ValueError):
            time.sleep(2 ** attempt)
    raise RuntimeError(f"RxNav lookup failed for NDC {ndc}")


def build_ndc_lookup(drug_csv: Path, dest: Path) -> int:
    src = pd.read_csv(drug_csv, usecols=["drug_source_value"], dtype=str)["drug_source_value"].dropna()
    ndcs = sorted({s for s in src if re.fullmatch(r"\d{11}", s)})
    session = requests.Session()
    with cf.ThreadPoolExecutor(max_workers=8) as ex:
        lookup = dict(ex.map(lambda n: _rxnav_one(session, n), ndcs))
    dest.write_text(json.dumps(lookup, indent=1, sort_keys=True))
    return len(lookup)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=RAW_DIR)
    p.add_argument("--accept-new-version", action="store_true",
                   help="accept files whose SHA-256 differs from reports/data_manifest.json and re-pin them")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    args.out.mkdir(parents=True, exist_ok=True)

    files: dict[str, dict] = {}
    for name, published in PHYSIONET_SHA256.items():
        dest = args.out / name
        if not dest.exists() or sha256(dest) != published:
            download(BASE + name, dest)
        digest = sha256(dest)
        if digest != published:
            log.error("%s does not match PhysioNet's published SHA-256 (%s != %s)", name, digest, published)
            return 3
        files[name] = {"url": BASE + name, "sha256": digest, "bytes": dest.stat().st_size,
                       "matches_physionet_published_sha256": True}
        log.info("%-28s %9.1f KB  verified against PhysioNet SHA256SUMS", name, dest.stat().st_size / 1024)

    n = build_ndc_lookup(args.out / "drug_exposure.csv", args.out / NDC_FILE)
    ndc_path = args.out / NDC_FILE
    files[NDC_FILE] = {"url": RXNAV + "?ndc=<11-digit NDC>", "sha256": sha256(ndc_path),
                       "bytes": ndc_path.stat().st_size, "ndc_count": n}
    log.info("%-28s %9.1f KB  %d NDCs resolved via NLM RxNav", NDC_FILE, ndc_path.stat().st_size / 1024, n)

    pinned = json.loads(MANIFEST.read_text())["files"] if MANIFEST.exists() else {}
    changed = [k for k in files if k in pinned and pinned[k]["sha256"] != files[k]["sha256"]]
    new = [k for k in files if k not in pinned]
    if (changed or new) and not args.accept_new_version:
        log.error("SHA-256 differs from reports/data_manifest.json for: %s%s. Re-run with --accept-new-version "
                  "to accept and re-pin (results may differ from the committed reports).",
                  ", ".join(changed + new), "" if pinned else " (no manifest yet)")
        return 2
    if changed or new:
        MANIFEST.parent.mkdir(parents=True, exist_ok=True)
        MANIFEST.write_text(json.dumps({"pinned_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                                        "dataset": "MIMIC-IV demo data in the OMOP CDM v0.9 (PhysioNet)",
                                        "files": files}, indent=2))
        log.info("Pinned %d files in reports/data_manifest.json (%d new, %d changed)", len(files), len(new), len(changed))
    else:
        log.info("All %d files match the pinned SHA-256 manifest", len(files))
    return 0


if __name__ == "__main__":
    sys.exit(main())
