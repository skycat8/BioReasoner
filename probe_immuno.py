"""Estimate how much immunology QA data could be mined from PubMed directly.

PubMedQA was built by finding abstracts whose title is phrased as a research
question and whose structured abstract has a CONCLUSIONS section. This probe
measures how many such articles exist for immunology.
"""

import re
import time
import xml.etree.ElementTree as ET

import requests

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
SESSION = requests.Session()

QUERY = (
    '("Allergy and Immunology"[MeSH] OR "Immune System"[MeSH] OR "Immunity"[MeSH] '
    'OR "Autoimmune Diseases"[MeSH] OR "Cytokines"[MeSH] OR "Vaccines"[MeSH] '
    'OR "T-Lymphocytes"[MeSH] OR "B-Lymphocytes"[MeSH] OR "Immunotherapy"[MeSH]) '
    'AND hasabstract AND English[lang] AND "journal article"[pt]'
)

SAMPLE_SIZE = 6000


def esearch(term, retmax):
    response = SESSION.get(
        f"{EUTILS}/esearch.fcgi",
        params={"db": "pubmed", "term": term, "retmode": "json",
                "retmax": retmax, "sort": "pub_date"},
        timeout=90,
    )
    response.raise_for_status()
    return response.json()["esearchresult"]


def esummary_titles(pmids):
    titles = {}
    for start in range(0, len(pmids), 300):
        batch = pmids[start : start + 300]
        response = SESSION.post(
            f"{EUTILS}/esummary.fcgi",
            data={"db": "pubmed", "id": ",".join(batch), "retmode": "json"},
            timeout=90,
        )
        response.raise_for_status()
        result = response.json()["result"]
        for pmid in result.get("uids", []):
            titles[pmid] = result[pmid].get("title", "")
        time.sleep(0.4)
    return titles


def efetch_conclusions(pmids):
    """Return pmids whose abstract has an explicit CONCLUSION section."""
    with_conclusion = 0
    for start in range(0, len(pmids), 200):
        batch = pmids[start : start + 200]
        response = SESSION.post(
            f"{EUTILS}/efetch.fcgi",
            data={"db": "pubmed", "id": ",".join(batch), "retmode": "xml"},
            timeout=120,
        )
        response.raise_for_status()
        root = ET.fromstring(response.content)
        for article in root.iter("PubmedArticle"):
            labels = [
                (node.get("NlmCategory") or node.get("Label") or "").upper()
                for node in article.iter("AbstractText")
            ]
            if any("CONCLUSION" in label for label in labels):
                with_conclusion += 1
        time.sleep(0.4)
    return with_conclusion


def main():
    total = int(esearch(QUERY, 0)["count"])
    print(f"immunology abstracts in PubMed: {total:,}")

    pmids = esearch(QUERY, SAMPLE_SIZE)["idlist"]
    print(f"sampled: {len(pmids)}")

    titles = esummary_titles(pmids)
    question_titled = {p: t for p, t in titles.items() if t.strip().rstrip("</i>").endswith("?")}
    rate = len(question_titled) / len(titles)
    print(f"question-form titles: {len(question_titled)}/{len(titles)} = {100 * rate:.2f}%")
    print(f"  projected across corpus: ~{int(total * rate):,}")

    ids = list(question_titled)
    with_conclusion = efetch_conclusions(ids)
    conclusion_rate = with_conclusion / len(ids) if ids else 0
    print(f"of those, structured CONCLUSION: {with_conclusion}/{len(ids)} = {100 * conclusion_rate:.1f}%")
    print(f"  projected usable corpus: ~{int(total * rate * conclusion_rate):,}")

    print("\nexample question titles:")
    for title in list(question_titled.values())[:10]:
        print("  -", re.sub(r"<[^>]+>", "", title)[:110])


if __name__ == "__main__":
    main()
