#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import duckdb

DATASET = "Nikity/Epstein-Files"
DATASET_API = f"https://huggingface.co/api/datasets/{DATASET}"
SHARD_URL = f"https://huggingface.co/datasets/{DATASET}/resolve/main/{{rfilename}}"
PROJECTED_COLUMNS = ("dataset_id", "doc_id", "file_name", "file_type", "text_content")
MAX_EXCERPTS_PER_DOC = 3
EXCERPT_CHARS = 450
EXCERPT_LEAD_CHARS = 110
HTTP_ATTEMPTS = 3
BACKOFF_BASE_SECONDS = 1.0
REQUEST_TIMEOUT_SECONDS = 60.0
RETRYABLE_HTTP_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})
RETRYABLE_MARKERS = (
    "timed out",
    "Timeout",
    "TimeoutException",
    "Connection reset",
    "Connection aborted",
    "Could not establish connection",
    "Temporary failure in name resolution",
    "SSL",
    "socket",
)
USER_AGENT = "epstein-library-nikity-text-scan/1.0"
STATUS_IN_MESSAGE = re.compile(r"HTTP(?: Error)? (\d{3})\b")

ISBN13 = re.compile(r"(?<![\d-])97[89](?:[-\s]?\d){10}(?![\d-])")
ISBN10_LABELLED = re.compile(
    r"\bisbn(?:[-\s]?(?:10|13))?[:\s#-]{0,4}(?:\d[-\s]?){9}[\dxX]\b",
    re.IGNORECASE,
)
BOOK_URL = re.compile(
    r"(?:https?://)?(?:www\.)?(?:"
    r"amazon\.[a-z]{2,4}(?:\.[a-z]{2})?/(?:dp/|gp/product/|exec/obidos/(?:ASIN|ISBN)[=/])"
    r"|goodreads\.[a-z]{2,4}/book/"
    r"|audible\.[a-z]{2,4}(?:\.[a-z]{2})?/pd/"
    r"|abebooks\.[a-z]{2,4}(?:\.[a-z]{2})?/"
    r"|barnesandnoble\.com/w/"
    r"|openlibrary\.org/works/"
    r"|books\.google\.[a-z]{2,4}/books"
    r")",
    re.IGNORECASE,
)
BOOK_PHRASES = (
    "just finished reading",
    "currently reading",
    "am reading",
    "been reading",
    "loved reading",
    "read the book",
    "reading a book",
    "reading the book",
    "great book",
    "good book",
    "new book",
    "his book",
    "her book",
    "my book",
    "your book",
    "the book titled",
    "book called",
    "book by",
    "recommend the book",
    "recommended reading",
    "copy of the book",
    "first edition",
    "hardcover",
    "paperback",
    "kindle edition",
    "audiobook",
    "manuscript",
    "bookshelf",
)
PHRASE = re.compile(
    r"\b(?:" + "|".join(re.escape(phrase) for phrase in sorted(BOOK_PHRASES, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)
MATCHERS = (
    ("isbn", ISBN13),
    ("isbn", ISBN10_LABELLED),
    ("url", BOOK_URL),
    ("phrase", PHRASE),
)


def is_transient(exc: BaseException) -> bool:
    message = str(exc)
    status = STATUS_IN_MESSAGE.search(message)
    if status:
        return int(status.group(1)) in RETRYABLE_HTTP_STATUS
    return any(marker in message for marker in RETRYABLE_MARKERS)


def backoff(attempt: int) -> None:
    time.sleep(BACKOFF_BASE_SECONDS * (2**attempt))


def fetch_bytes(url: str) -> bytes:
    last: BaseException | None = None
    for attempt in range(HTTP_ATTEMPTS):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
                return response.read()
        except OSError as exc:
            last = exc
            if not is_transient(exc) or attempt == HTTP_ATTEMPTS - 1:
                break
            backoff(attempt)
    raise RuntimeError(f"failed to fetch {url}: {last}") from last


def discover_shards() -> list[str]:
    payload = json.loads(fetch_bytes(DATASET_API))
    return [
        sibling["rfilename"]
        for sibling in payload.get("siblings", [])
        if str(sibling.get("rfilename", "")).endswith(".parquet")
    ]


_connection = threading.local()


def thread_connection() -> Any:
    connection = getattr(_connection, "handle", None)
    if connection is None:
        connection = duckdb.connect()
        connection.execute("INSTALL httpfs")
        connection.execute("LOAD httpfs")
        connection.execute("SET force_download=false")
        _connection.handle = connection
    return connection


def drop_connection() -> None:
    connection = getattr(_connection, "handle", None)
    if connection is not None:
        connection.close()
        _connection.handle = None


def query_shard(url: str) -> list[tuple[Any, ...]]:
    sql = f"SELECT {', '.join(PROJECTED_COLUMNS)} FROM read_parquet('{url}')"
    try:
        return thread_connection().execute(sql).fetchall()
    except Exception:
        drop_connection()
        raise


def fetch_rows(url: str) -> list[tuple[Any, ...]]:
    last: BaseException | None = None
    for attempt in range(HTTP_ATTEMPTS):
        try:
            return query_shard(url)
        except Exception as exc:
            last = exc
            if not is_transient(exc) or attempt == HTTP_ATTEMPTS - 1:
                break
            backoff(attempt)
    raise RuntimeError(f"shard read failed for {url}: {last}") from last


def find_match_spans(text: str) -> list[tuple[int, str]]:
    spans = [(match.start(), kind) for kind, pattern in MATCHERS for match in pattern.finditer(text)]
    spans.sort(key=lambda span: span[0])
    return spans


def select_excerpts(text: str, spans: Sequence[tuple[int, str]]) -> list[tuple[str, str]]:
    chosen: list[tuple[str, str]] = []
    covered_until = 0
    for start, kind in spans:
        if len(chosen) >= MAX_EXCERPTS_PER_DOC:
            break
        window_start = max(0, start - EXCERPT_LEAD_CHARS)
        if window_start < covered_until:
            continue
        window_end = min(len(text), window_start + EXCERPT_CHARS)
        chosen.append((kind, " ".join(text[window_start:window_end].split())))
        covered_until = window_end
    return chosen


class ExcerptBudget:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._used: dict[str, int] = {}

    def claim(self, doc_id: str, count: int) -> int:
        with self._lock:
            used = self._used.get(doc_id, 0)
            granted = min(count, max(0, MAX_EXCERPTS_PER_DOC - used))
            if granted:
                self._used[doc_id] = used + granted
            return granted


@dataclass
class ShardResult:
    rfilename: str
    rows_scanned: int = 0
    rows_skipped_empty_text: int = 0
    rows_skipped_seen_ids: int = 0
    rows_skipped_missing_doc_id: int = 0
    docs_with_text: int = 0
    docs_matched: int = 0
    images: int = 0
    elapsed_seconds: float = 0.0
    error: str | None = None
    records: list[dict[str, Any]] = field(default_factory=list)
    by_dataset_id: dict[str, int] = field(default_factory=dict)
    by_file_type: dict[str, int] = field(default_factory=dict)
    by_match_kind: dict[str, int] = field(default_factory=dict)


def scan_shard(rfilename: str, seen_ids: set[str], budget: ExcerptBudget) -> ShardResult:
    started = time.monotonic()
    result = ShardResult(rfilename=rfilename)
    try:
        rows = fetch_rows(SHARD_URL.format(rfilename=rfilename))
    except Exception as exc:
        result.error = str(exc)
        result.elapsed_seconds = time.monotonic() - started
        return result

    texts: dict[str, list[str]] = {}
    sources: dict[str, tuple[Any, Any]] = {}
    for dataset_id, doc_id, file_name, file_type, text_content in rows:
        result.rows_scanned += 1
        dataset_key = str(dataset_id)
        file_type_key = str(file_type)
        result.by_dataset_id[dataset_key] = result.by_dataset_id.get(dataset_key, 0) + 1
        result.by_file_type[file_type_key] = result.by_file_type.get(file_type_key, 0) + 1
        if file_type_key == "image":
            result.images += 1
        if not text_content or not text_content.strip():
            result.rows_skipped_empty_text += 1
            continue
        if not doc_id:
            result.rows_skipped_missing_doc_id += 1
            continue
        if doc_id in seen_ids:
            result.rows_skipped_seen_ids += 1
            continue
        texts.setdefault(doc_id, []).append(text_content)
        sources.setdefault(doc_id, (dataset_id, file_name))

    result.docs_with_text = len(texts)
    for doc_id, parts in texts.items():
        text = "\n".join(parts)
        spans = find_match_spans(text)
        if not spans:
            continue
        result.docs_matched += 1
        excerpts = select_excerpts(text, spans)
        dataset_id, file_name = sources[doc_id]
        for kind, excerpt in excerpts[: budget.claim(doc_id, len(excerpts))]:
            result.records.append(
                {
                    "doc_id": doc_id,
                    "dataset_id": dataset_id,
                    "file_name": file_name,
                    "match_kind": kind,
                    "excerpt": excerpt,
                }
            )
            result.by_match_kind[kind] = result.by_match_kind.get(kind, 0) + 1
    result.elapsed_seconds = time.monotonic() - started
    return result


def merge_counts(target: dict[str, int], source: dict[str, int]) -> None:
    for key, value in source.items():
        target[key] = target.get(key, 0) + value


@dataclass
class Totals:
    shards_attempted: int = 0
    rows_scanned: int = 0
    rows_skipped_empty_text: int = 0
    rows_skipped_seen_ids: int = 0
    rows_skipped_missing_doc_id: int = 0
    docs_with_text: int = 0
    docs_matched: int = 0
    images: int = 0
    excerpts_written: int = 0
    by_dataset_id: dict[str, int] = field(default_factory=dict)
    by_file_type: dict[str, int] = field(default_factory=dict)
    by_match_kind: dict[str, int] = field(default_factory=dict)
    images_per_shard: dict[str, int] = field(default_factory=dict)
    failed_shards: list[dict[str, str]] = field(default_factory=list)

    def absorb(self, result: ShardResult) -> None:
        self.shards_attempted += 1
        self.rows_scanned += result.rows_scanned
        self.rows_skipped_empty_text += result.rows_skipped_empty_text
        self.rows_skipped_seen_ids += result.rows_skipped_seen_ids
        self.rows_skipped_missing_doc_id += result.rows_skipped_missing_doc_id
        self.docs_with_text += result.docs_with_text
        self.docs_matched += result.docs_matched
        self.images += result.images
        self.excerpts_written += len(result.records)
        self.images_per_shard[result.rfilename] = result.images
        merge_counts(self.by_dataset_id, result.by_dataset_id)
        merge_counts(self.by_file_type, result.by_file_type)
        merge_counts(self.by_match_kind, result.by_match_kind)
        if result.error:
            self.failed_shards.append({"rfilename": result.rfilename, "error": result.error})


def load_seen_ids(path: Path | None) -> set[str]:
    if path is None:
        return set()
    if not path.is_file():
        raise SystemExit(f"--seen-ids not found: {path}")
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()}


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan Nikity/Epstein-Files text columns for book triggers.")
    parser.add_argument("--output-jsonl", required=True)
    parser.add_argument("--stats-json", required=True)
    parser.add_argument("--seen-ids", default=None)
    parser.add_argument("--max-shards", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    started_at = time.time()
    started = time.monotonic()
    seen_ids = load_seen_ids(Path(args.seen_ids) if args.seen_ids else None)
    shards = discover_shards()
    if args.max_shards > 0:
        shards = shards[: args.max_shards]
    if not shards:
        raise SystemExit(f"no parquet shards listed by {DATASET_API}")
    workers = max(1, args.workers)
    print(
        f"shards={len(shards)} seen_ids={len(seen_ids)} workers={workers} columns={','.join(PROJECTED_COLUMNS)}",
        file=sys.stderr,
        flush=True,
    )

    totals = Totals()
    budget = ExcerptBudget()
    output_path = Path(args.output_jsonl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as sink:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {pool.submit(scan_shard, rfilename, seen_ids, budget): rfilename for rfilename in shards}
            for index, future in enumerate(as_completed(futures), start=1):
                result = future.result()
                for record in result.records:
                    sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                sink.flush()
                totals.absorb(result)
                status = f"FAILED {result.error}" if result.error else f"matches={len(result.records)} images={result.images}"
                print(
                    f"[{index}/{len(shards)}] {result.rfilename} rows={result.rows_scanned} {status} "
                    f"{result.elapsed_seconds:.1f}s",
                    file=sys.stderr,
                    flush=True,
                )

    elapsed = time.monotonic() - started
    stats = {
        "dataset": DATASET,
        "output_jsonl": str(output_path),
        "projected_columns": list(PROJECTED_COLUMNS),
        "workers": workers,
        "max_shards": args.max_shards,
        "seen_ids_loaded": len(seen_ids),
        "shards_discovered": len(shards),
        "shards_attempted": totals.shards_attempted,
        "shards_failed": len(totals.failed_shards),
        "rows_scanned": totals.rows_scanned,
        "rows_skipped_empty_text": totals.rows_skipped_empty_text,
        "rows_skipped_seen_ids": totals.rows_skipped_seen_ids,
        "rows_skipped_missing_doc_id": totals.rows_skipped_missing_doc_id,
        "docs_with_text": totals.docs_with_text,
        "docs_matched": totals.docs_matched,
        "images_seen": totals.images,
        "excerpts_written": totals.excerpts_written,
        "by_dataset_id": totals.by_dataset_id,
        "by_file_type": totals.by_file_type,
        "by_match_kind": totals.by_match_kind,
        "images_per_shard": totals.images_per_shard,
        "failed_shards": totals.failed_shards,
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(started_at)),
        "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_seconds": round(elapsed, 3),
    }
    write_json_atomic(Path(args.stats_json), stats)
    print(
        f"rows={totals.rows_scanned} docs_matched={totals.docs_matched} "
        f"excerpts={totals.excerpts_written} failed_shards={len(totals.failed_shards)} elapsed={elapsed:.1f}s",
        file=sys.stderr,
        flush=True,
    )
    print("NIKITY_TEXT_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
