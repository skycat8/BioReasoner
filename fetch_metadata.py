"""Attach article metadata to prepared PubMedQA splits.

Two sources, because neither alone is sufficient:
  iCite  -- citation counts and the field-normalised Relative Citation Ratio
  NCBI   -- publication types (Randomized Controlled Trial, Meta-Analysis, ...)

Metadata is stored raw. Turning it into per-example training weights is a
training-time decision and lives in train.py, not here.
"""

import argparse
import json
import time
from pathlib import Path

import requests

ICITE_URL = "https://icite.od.nih.gov/api/pubs"
ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"

ICITE_FIELDS = (
    "year",
    "journal",
    "citation_count",
    "citations_per_year",
    "relative_citation_ratio",
    "nih_percentile",
    "field_citation_rate",
    "expected_citations_per_year",
    "is_research_article",
    "is_clinical",
)


def batched(items, size):
    for start in range(0, len(items), size):
        yield items[start : start + size]


def fetch_icite(pmids, session):
    out = {}
    # iCite takes pmids in the query string and returns 413 well before 500 ids.
    for batch in batched(pmids, 100):
        response = session.get(
            ICITE_URL, params={"pmids": ",".join(batch)}, timeout=90
        )
        response.raise_for_status()
        for entry in response.json()["data"]:
            out[str(entry["pmid"])] = {k: entry.get(k) for k in ICITE_FIELDS}
        print(f"  icite: {len(out)}/{len(pmids)}")
    return out


def fetch_pubtypes(pmids, session, api_key=None):
    out = {}
    for batch in batched(pmids, 200):
        params = {"db": "pubmed", "id": ",".join(batch), "retmode": "json"}
        if api_key:
            params["api_key"] = api_key
        response = session.post(ESUMMARY_URL, data=params, timeout=90)
        response.raise_for_status()
        result = response.json()["result"]
        for pmid in result.get("uids", []):
            entry = result[pmid]
            out[pmid] = {
                "pubtype": entry.get("pubtype", []),
                "pubdate": entry.get("pubdate"),
            }
        print(f"  ncbi: {len(out)}/{len(pmids)}")
        # NCBI allows 3 requests/second without an API key.
        time.sleep(0.4 if api_key else 0.4)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--splits", nargs="+", default=["train", "val", "test"])
    parser.add_argument("--api-key", help="optional NCBI API key for higher rate limits")
    args = parser.parse_args()

    paths = {name: args.data_dir / f"{name}.jsonl" for name in args.splits}
    records = {
        # split("\n") rather than splitlines(): abstracts contain \x85 and \u2028,
        # which splitlines() treats as line breaks but json.dumps leaves unescaped.
        name: [json.loads(line) for line in path.read_text().split("\n") if line]
        for name, path in paths.items()
    }

    pmids = sorted({r["pubid"] for split in records.values() for r in split})
    print(f"fetching metadata for {len(pmids)} articles")

    session = requests.Session()
    icite = fetch_icite(pmids, session)
    pubtypes = fetch_pubtypes(pmids, session, args.api_key)

    missing = 0
    for name, split in records.items():
        for record in split:
            meta = dict(icite.get(record["pubid"], {}))
            meta.update(pubtypes.get(record["pubid"], {}))
            if not meta:
                missing += 1
            record["meta"] = meta
        with paths[name].open("w") as handle:
            for record in split:
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(f"{name:5s} {len(split):4d} records updated")

    if missing:
        print(f"warning: {missing} records got no metadata from either source")


if __name__ == "__main__":
    main()
