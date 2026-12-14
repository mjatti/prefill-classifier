#!/usr/bin/env python3
"""Fetch PubMed abstracts with ESearch/EFetch and save a deduplicated JSONL."""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
QUERIES = (
    "population structure AND autoencoder",
    "population structure AND PCA",
    "genotype AND deep learning",
    "clinical epidemiology",
)
DEFAULT_COUNT = 25
DEFAULT_OUT = "data/pubmed.jsonl"
TOOL = "prefill-classifier"


class RateLimiter:
    """Enforce NCBI's 3/s or 10/s request limit."""

    def __init__(self, requests_per_second: float):
        self.min_interval = 1.0 / requests_per_second
        self.last_request = 0.0

    def wait(self) -> None:
        now = time.monotonic()
        delay = self.last_request + self.min_interval - now
        if delay > 0:
            time.sleep(delay)
        self.last_request = time.monotonic()


def _request_bytes(
    endpoint: str,
    params: Dict[str, Any],
    limiter: RateLimiter,
    attempts: int = 4,
) -> bytes:
    url = f"{EUTILS}/{endpoint}?{urllib.parse.urlencode(params)}"
    request = urllib.request.Request(
        url,
        headers={
            "User-Agent": "prefill-classifier/1.0 (PubMed abstract acquisition)"
        },
    )
    last_error: Optional[BaseException] = None
    for attempt in range(attempts):
        limiter.wait()
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as exc:
            last_error = exc
            if exc.code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise
            retry_after = exc.headers.get("Retry-After")
            try:
                delay = float(retry_after) if retry_after else 2.0**attempt
            except ValueError:
                delay = 2.0**attempt
            time.sleep(max(delay, 1.0))
        except urllib.error.URLError as exc:
            last_error = exc
            if attempt == attempts - 1:
                raise
            time.sleep(2.0**attempt)
    assert last_error is not None
    raise last_error


def _common_params(api_key: Optional[str]) -> Dict[str, str]:
    params = {"tool": TOOL}
    if api_key:
        params["api_key"] = api_key
    return params


def esearch(
    query: str,
    retstart: int,
    retmax: int,
    limiter: RateLimiter,
    api_key: Optional[str],
) -> Dict[str, Any]:
    params = {
        "db": "pubmed",
        "term": query,
        "retmode": "json",
        "retstart": str(retstart),
        "retmax": str(retmax),
        "sort": "relevance",
        **_common_params(api_key),
    }
    payload = json.loads(_request_bytes("esearch.fcgi", params, limiter))
    return payload["esearchresult"]


def efetch(
    pmids: Sequence[str], limiter: RateLimiter, api_key: Optional[str]
) -> bytes:
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
        "rettype": "abstract",
        **_common_params(api_key),
    }
    return _request_bytes("efetch.fcgi", params, limiter)


def _clean_inline(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _iter_text(element: Optional[ET.Element]) -> str:
    if element is None:
        return ""
    return _clean_inline("".join(element.itertext()))


def _first_text(record: ET.Element, paths: Iterable[str]) -> str:
    for path in paths:
        text = _iter_text(record.find(path))
        if text:
            return text
    return ""


def _extract_year(record: ET.Element) -> str:
    direct = _first_text(
        record,
        (
            "./MedlineCitation/Article/Journal/JournalIssue/PubDate/Year",
            "./MedlineCitation/Article/ArticleDate/Year",
            "./PubmedData/History/PubMedPubDate[@PubStatus='pubmed']/Year",
            "./PubmedData/History/PubMedPubDate[@PubStatus='entrez']/Year",
        ),
    )
    if direct:
        return direct
    medline_date = _first_text(
        record, ("./MedlineCitation/Article/Journal/JournalIssue/PubDate/MedlineDate",)
    )
    match = re.search(r"\b(?:19|20)\d{2}\b", medline_date)
    return match.group(0) if match else ""


def _extract_abstract(article: ET.Element) -> str:
    sections: List[str] = []
    for node in article.findall("./MedlineCitation/Article/Abstract/AbstractText"):
        text = _clean_inline("".join(node.itertext()))
        if not text:
            continue
        label = (node.get("Label") or node.get("NlmCategory") or "").strip()
        if label and label.upper() != "UNASSIGNED":
            sections.append(f"{label.rstrip(':')}: {text}")
        else:
            sections.append(text)
    return "\n".join(sections).strip()


def _extract_doi(record: ET.Element) -> str:
    doi = _first_text(
        record,
        (
            "./PubmedData/ArticleIdList/ArticleId[@IdType='doi']",
            "./MedlineCitation/Article/ELocationID[@EIdType='doi']",
        ),
    )
    return doi


def parse_pubmed_xml(xml_bytes: bytes) -> List[Dict[str, str]]:
    root = ET.fromstring(xml_bytes)
    records = []
    for record in root.findall(".//PubmedArticle"):
        pmid = _first_text(record, ("./MedlineCitation/PMID",))
        if not pmid:
            continue
        records.append(
            {
                "id": pmid,
                "title": _first_text(
                    record, ("./MedlineCitation/Article/ArticleTitle",)
                ),
                "abstract": _extract_abstract(record),
                "year": _extract_year(record),
                "journal": _first_text(
                    record,
                    (
                        "./MedlineCitation/Article/Journal/Title",
                        "./MedlineCitation/Article/Journal/ISOAbbreviation",
                    ),
                ),
                "doi": _extract_doi(record),
            }
        )
    return records


def _chunks(items: Sequence[str], size: int) -> Iterable[Sequence[str]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def fetch_query(
    query: str,
    count: int,
    limiter: RateLimiter,
    api_key: Optional[str],
    records: Dict[str, Dict[str, Any]],
    seen_pmids: Set[str],
    missing_pmids: Set[str],
) -> Dict[str, int]:
    """Fetch until ``count`` non-empty abstracts are seen for this query."""
    query_seen: Set[str] = set()
    query_valid = 0
    fetched = 0
    missing = 0
    duplicates = 0
    retstart = 0
    batch_size = min(max(count * 2, 50), 200)
    total: Optional[int] = None

    while query_valid < count:
        result = esearch(query, retstart, batch_size, limiter, api_key)
        total = int(result.get("count", 0))
        pmids = [str(pmid) for pmid in result.get("idlist", [])]
        if not pmids:
            break

        for batch in _chunks(pmids, 100):
            for article in parse_pubmed_xml(efetch(batch, limiter, api_key)):
                pmid = article["id"]
                if pmid in query_seen:
                    continue
                query_seen.add(pmid)
                fetched += 1
                is_duplicate = pmid in seen_pmids
                if is_duplicate:
                    duplicates += 1
                else:
                    seen_pmids.add(pmid)

                abstract = article["abstract"]
                if abstract:
                    query_valid += 1
                    if pmid not in records:
                        records[pmid] = {
                            **article,
                            "source_queries": [query],
                        }
                    elif query not in records[pmid]["source_queries"]:
                        records[pmid]["source_queries"].append(query)
                else:
                    missing += 1
                    missing_pmids.add(pmid)
                    if pmid in records and query not in records[pmid]["source_queries"]:
                        records[pmid]["source_queries"].append(query)

                if query_valid >= count:
                    break
            if query_valid >= count:
                break

        retstart += len(pmids)
        if retstart >= total:
            break

    return {
        "fetched": fetched,
        "valid": query_valid,
        "missing": missing,
        "duplicates": duplicates,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--count",
        type=int,
        default=DEFAULT_COUNT,
        help="Articles with non-empty abstracts to retrieve per query.",
    )
    parser.add_argument(
        "--out",
        default=DEFAULT_OUT,
        help="Output JSONL path.",
    )
    args = parser.parse_args(argv)
    if args.count < 1:
        parser.error("--count must be at least 1")
    return args


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    api_key = os.environ.get("NCBI_API_KEY") or None
    requests_per_second = 10.0 if api_key else 3.0
    limiter = RateLimiter(requests_per_second)

    records: Dict[str, Dict[str, Any]] = {}
    seen_pmids: Set[str] = set()
    missing_pmids: Set[str] = set()
    query_stats: List[Dict[str, Any]] = []
    total_fetched = 0
    total_valid = 0
    total_missing = 0
    total_duplicates = 0

    print(
        f"NCBI rate: {requests_per_second:g} requests/s "
        f"({'API key' if api_key else 'no API key'})"
    )

    for query in QUERIES:
        stats = fetch_query(
            query,
            args.count,
            limiter,
            api_key,
            records,
            seen_pmids,
            missing_pmids,
        )
        query_stats.append({"query": query, **stats})
        total_fetched += stats["fetched"]
        total_valid += stats["valid"]
        total_missing += stats["missing"]
        total_duplicates += stats["duplicates"]
        print(
            f"  {query!r}: valid={stats['valid']} fetched={stats['fetched']} "
            f"missing={stats['missing']} duplicates={stats['duplicates']}"
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        for record in records.values():
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print()
    print(f"Retrieved candidate records: {total_fetched}")
    print(f"Valid abstracts (including duplicates): {total_valid}")
    print(f"Duplicate PMID occurrences: {total_duplicates}")
    print(f"Missing abstracts: {total_missing} records ({len(missing_pmids)} unique PMIDs)")
    print(f"Final unique records: {len(records)}")
    print(f"Wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
