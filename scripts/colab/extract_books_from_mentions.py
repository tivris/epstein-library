#!/usr/bin/env python3
"""Classify RawMention rows as real books with a local instruct model.

The script reads RawMention JSONL, passes rows with a valid ISBN-13 through
unchanged, classifies each unique (raw_title, excerpt) pair once with a
transformers causal LM, and appends the accepted rows as RawMention JSONL that
src/common/jsonl.cpp can deserialize. A sidecar checkpoint next to --output
keeps the per-query decisions, so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Sequence

RELATIONS = (
    "shelf_photo",
    "amazon_order",
    "rare_book_invoice",
    "shipping_manifest",
    "email_mention",
    "email_recommendation",
    "memo",
    "manuscript",
    "other",
)
DEFAULT_RELATION = "other"
MAX_EXCERPT_CHARS = 1200
MAX_INPUT_TOKENS = 512
MAX_NEW_TOKENS = 120
MAX_WARNINGS = 20

SYSTEM_PROMPT = (
    "You classify bibliographic mentions found in emails, receipts, invoices and scanned documents.\n"
    "Decide whether the supplied title and excerpt refer to a real published book, monograph, or book manuscript.\n"
    "Return ONLY compact JSON on a single line, with no prose and no code fence:\n"
    '{"is_book": true, "title": "canonical book title", "author": "author name or null", '
    '"relation": "email_mention", "confidence": 0.0}\n'
    "Rules:\n"
    "- Return is_book=false for legal disclaimers, banking or financial agreements, person names, companies, "
    "government agencies, email headers, phone numbers, and non-book products such as bug zappers or diving boots.\n"
    "- Return is_book=true ONLY for a real published book, monograph, or book manuscript.\n"
    "- Set title to the canonical book title, or null when the excerpt names no book.\n"
    "- Set author to the author named in the excerpt, or null.\n"
    "- Set relation to exactly one of: amazon_order, rare_book_invoice, email_recommendation, email_mention, manuscript.\n"
    "- Set confidence to a number from 0.0 to 1.0.\n"
    "Never add keys, markdown, or explanation."
)

STRICT_SUFFIX = "\nYour previous reply was not valid JSON. Return one JSON object and nothing else."

USER_TEMPLATE = "Title: {title}\nExcerpt:\n{excerpt}"


@dataclass(frozen=True)
class Decision:
    is_book: bool
    title: str | None
    author: str | None
    relation: str
    confidence: float

    def to_checkpoint_line(self, model: str, key: str) -> str:
        return json.dumps(
            {
                "model": model,
                "key": key,
                "is_book": self.is_book,
                "title": self.title,
                "author": self.author,
                "relation": self.relation,
                "confidence": round(self.confidence, 6),
            },
            ensure_ascii=False,
        )


@dataclass
class Stats:
    loaded: int = 0
    resumed: int = 0
    passthrough: int = 0
    empty: int = 0
    unique_queries: int = 0
    retries: int = 0
    model_accepted: int = 0
    written: int = 0


def _text(value: object) -> str:
    return value if isinstance(value, str) else ""


def _optional_text(value: object) -> str | None:
    text = _text(value).strip()
    return text or None


def _model_text(value: object) -> str | None:
    text = _optional_text(value)
    if text is None:
        return None
    if text.casefold() in {"null", "none", "unknown", "n/a", "na", "not specified"}:
        return None
    return text


def _relation(value: object) -> str:
    text = _text(value).strip().lower()
    return text if text in RELATIONS else DEFAULT_RELATION


def _confidence(value: object, fallback: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return fallback
    number = float(value)
    if not math.isfinite(number):
        return fallback
    return min(1.0, max(0.0, number))


def _offset(value: object) -> int:
    if isinstance(value, bool):
        return 0
    if isinstance(value, int):
        return max(0, value)
    if isinstance(value, float) and value.is_integer():
        return max(0, int(value))
    if isinstance(value, str) and value.strip().isdigit():
        return int(value.strip())
    return 0


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()


def _query_key(title: str, excerpt: str) -> str | None:
    normalized_title = _normalize(title)
    normalized_excerpt = _normalize(excerpt)
    if not normalized_title and not normalized_excerpt:
        return None
    digest = hashlib.sha256(f"{normalized_title}\x1f{normalized_excerpt}".encode("utf-8")).hexdigest()
    return digest[:32]


def _mention_key(record: dict) -> tuple[str, int]:
    return (_text(record.get("document_id")), _offset(record.get("char_offset")))


def _isbn13(value: object) -> str | None:
    digits = re.sub(r"[^0-9]", "", _text(value))
    if len(digits) != 13 or not digits.startswith(("978", "979")):
        return None
    weighted = sum(int(digit) * (1 if index % 2 == 0 else 3) for index, digit in enumerate(digits))
    return digits if weighted % 10 == 0 else None


def _duration(seconds: float) -> str:
    total = int(seconds)
    return f"{total // 60:02d}:{total % 60:02d}"


def _line(label: str, text: str) -> None:
    print(f"{label:<9}: {text}", flush=True)


def _warn(seen: int, message: str) -> int:
    if seen < MAX_WARNINGS:
        print(f"warning: {message}", file=sys.stderr, flush=True)
    elif seen == MAX_WARNINGS:
        print("warning: further input warnings suppressed", file=sys.stderr, flush=True)
    return seen + 1


def _iter_mentions(path: Path, limit: int) -> Iterator[dict]:
    seen = 0
    warnings = 0
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for number, line in enumerate(handle, 1):
            if limit > 0 and seen >= limit:
                return
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                warnings = _warn(warnings, f"line {number} is not valid json")
                continue
            if not isinstance(record, dict):
                warnings = _warn(warnings, f"line {number} is not a json object")
                continue
            if not _text(record.get("source_dataset")).strip() or not _text(record.get("document_id")).strip():
                warnings = _warn(warnings, f"line {number} has no source_dataset or document_id")
                continue
            seen += 1
            yield record


def _repair_tail(path: Path) -> int:
    if not path.is_file():
        return 0
    size = path.stat().st_size
    if size == 0:
        return 0
    with path.open("rb+") as handle:
        handle.seek(size - 1)
        if handle.read(1) == b"\n":
            return 0
        cut = 0
        position = size
        while position > 0:
            start = max(0, position - 65536)
            handle.seek(start)
            index = handle.read(position - start).rfind(b"\n")
            if index >= 0:
                cut = start + index + 1
                break
            position = start
        handle.seek(cut)
        handle.truncate()
        return size - cut


def _load_checkpoint(path: Path, model: str) -> dict[str, Decision]:
    decisions: dict[str, Decision] = {}
    if not path.is_file():
        return decisions
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(item, dict) or item.get("model") != model:
                continue
            key = item.get("key")
            if not isinstance(key, str) or not key or not isinstance(item.get("is_book"), bool):
                continue
            decisions[key] = Decision(
                is_book=item["is_book"],
                title=_model_text(item.get("title")),
                author=_model_text(item.get("author")),
                relation=_relation(item.get("relation")),
                confidence=_confidence(item.get("confidence")),
            )
    return decisions


def _load_emitted(path: Path) -> set[tuple[str, int]]:
    emitted: set[tuple[str, int]] = set()
    if not path.is_file():
        return emitted
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and _text(record.get("document_id")).strip():
                emitted.add(_mention_key(record))
    return emitted


def _passthrough_record(record: dict) -> dict:
    row = dict(record)
    row["relation"] = _relation(record.get("relation"))
    row["raw_title"] = _optional_text(record.get("raw_title"))
    row["raw_author"] = _optional_text(record.get("raw_author"))
    row["isbn13"] = _optional_text(record.get("isbn13"))
    row["isbn10"] = _optional_text(record.get("isbn10"))
    row["excerpt"] = _text(record.get("excerpt"))
    row["char_offset"] = _offset(record.get("char_offset"))
    row["confidence"] = _confidence(record.get("confidence"))
    return row


def _accepted_record(record: dict, decision: Decision) -> dict:
    return {
        "source_dataset": _text(record.get("source_dataset")),
        "document_id": _text(record.get("document_id")),
        "relation": decision.relation,
        "raw_title": decision.title or _optional_text(record.get("raw_title")),
        "raw_author": decision.author or _optional_text(record.get("raw_author")),
        "isbn13": _optional_text(record.get("isbn13")),
        "isbn10": _optional_text(record.get("isbn10")),
        "excerpt": _text(record.get("excerpt")),
        "char_offset": _offset(record.get("char_offset")),
        "confidence": decision.confidence,
    }


def _extract_object(text: str) -> dict | None:
    decoder = json.JSONDecoder()
    for index, character in enumerate(text):
        if character != "{":
            continue
        try:
            candidate, _ = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, dict):
            return candidate
    return None


def _flag(value: object) -> bool | None:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "yes", "1"}:
            return True
        if text in {"false", "no", "0"}:
            return False
    return None


def _parse_decision(text: str, fallback_relation: str) -> Decision | None:
    payload = _extract_object(text)
    if payload is None:
        return None
    is_book = _flag(payload.get("is_book"))
    if is_book is None:
        return None
    relation = _text(payload.get("relation")).strip().lower()
    if relation not in RELATIONS:
        relation = fallback_relation if fallback_relation in RELATIONS else DEFAULT_RELATION
    return Decision(
        is_book=is_book,
        title=_model_text(payload.get("title")),
        author=_model_text(payload.get("author")),
        relation=relation,
        confidence=_confidence(payload.get("confidence")),
    )


class Classifier:
    def __init__(self, model: str) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left")
        if self._tokenizer.pad_token_id is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        self._model = AutoModelForCausalLM.from_pretrained(
            model,
            torch_dtype=torch.bfloat16,
            device_map="auto",
        )
        self._model.eval()
        self._device = self._model.device
        self._chat_template = bool(getattr(self._tokenizer, "chat_template", None))
        _line("device", f"{self._device} as {self._model.dtype}")

    def classify(self, items: Sequence[tuple[str, str]], strict: bool = False) -> list[str]:
        prompts = [self._render(title, excerpt, strict) for title, excerpt in items]
        encoded = self._tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=MAX_INPUT_TOKENS,
        )
        encoded = {name: tensor.to(self._device) for name, tensor in encoded.items()}
        with self._torch.inference_mode():
            generated = self._model.generate(
                **encoded,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                num_beams=1,
                pad_token_id=self._tokenizer.pad_token_id,
            )
        completion = generated[:, encoded["input_ids"].shape[1] :]
        return self._tokenizer.batch_decode(completion, skip_special_tokens=True)

    def _render(self, title: str, excerpt: str, strict: bool) -> str:
        system = SYSTEM_PROMPT + STRICT_SUFFIX if strict else SYSTEM_PROMPT
        user = USER_TEMPLATE.format(
            title=title.strip() or "(none)",
            excerpt=excerpt.strip()[:MAX_EXCERPT_CHARS] or "(none)",
        )
        messages = [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        if self._chat_template:
            return self._tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return (
            f"<|im_start|>system\n{system}<|im_end|>\n"
            f"<|im_start|>user\n{user}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )


def _collect_pending(
    path: Path,
    limit: int,
    decisions: dict[str, Decision],
    emitted: set[tuple[str, int]],
    stats: Stats,
) -> dict[str, tuple[str, str, str]]:
    pending: dict[str, tuple[str, str, str]] = {}
    for record in _iter_mentions(path, limit):
        stats.loaded += 1
        if _mention_key(record) in emitted:
            stats.resumed += 1
            continue
        if _isbn13(record.get("isbn13")):
            stats.passthrough += 1
            continue
        title = _text(record.get("raw_title"))
        excerpt = _text(record.get("excerpt"))
        key = _query_key(title, excerpt)
        if key is None:
            stats.empty += 1
            continue
        if key not in pending and key not in decisions:
            pending[key] = (title, excerpt, _relation(record.get("relation")))
    stats.unique_queries = len(pending)
    return pending


def _append_decision(handle, model: str, key: str, decision: Decision) -> None:
    handle.write(decision.to_checkpoint_line(model, key) + "\n")
    handle.flush()
    os.fsync(handle.fileno())


def _classify_pending(
    classifier: Classifier,
    pending: dict[str, tuple[str, str, str]],
    decisions: dict[str, Decision],
    checkpoint_path: Path,
    model: str,
    batch_size: int,
    stats: Stats,
) -> None:
    order = sorted(pending, key=lambda key: (len(pending[key][0]) + len(pending[key][1]), key))
    batches = [order[index : index + batch_size] for index in range(0, len(order), batch_size)]
    started = time.monotonic()
    completed = 0
    accepted = 0
    with checkpoint_path.open("a", encoding="utf-8") as checkpoint:
        for number, batch in enumerate(batches, 1):
            outputs = classifier.classify([(pending[key][0], pending[key][1]) for key in batch])
            unresolved: list[str] = []
            for key, output in zip(batch, outputs):
                decision = _parse_decision(output, pending[key][2])
                if decision is None:
                    unresolved.append(key)
                    continue
                decisions[key] = decision
                _append_decision(checkpoint, model, key, decision)
            if unresolved:
                stats.retries += len(unresolved)
                prompts = [(pending[key][0], pending[key][1]) for key in unresolved]
                for key, output in zip(unresolved, classifier.classify(prompts, strict=True)):
                    decision = _parse_decision(output, pending[key][2])
                    if decision is None:
                        decision = Decision(False, None, None, pending[key][2], 0.0)
                    decisions[key] = decision
                    _append_decision(checkpoint, model, key, decision)
            completed += len(batch)
            accepted += sum(1 for key in batch if decisions[key].is_book)
            _line(
                "run",
                f"batch {number}/{len(batches)}  queries {completed}/{len(order)}  books {accepted}  "
                f"{_duration(time.monotonic() - started)}",
            )


def _emit(
    path: Path,
    limit: int,
    decisions: dict[str, Decision],
    emitted: set[tuple[str, int]],
    stats: Stats,
    output_path: Path,
) -> None:
    with output_path.open("a", encoding="utf-8") as handle:
        for record in _iter_mentions(path, limit):
            key = _mention_key(record)
            if key in emitted:
                continue
            if _isbn13(record.get("isbn13")):
                row = _passthrough_record(record)
            else:
                query = _query_key(_text(record.get("raw_title")), _text(record.get("excerpt")))
                decision = decisions.get(query) if query else None
                if decision is None or not decision.is_book:
                    continue
                row = _accepted_record(record, decision)
                stats.model_accepted += 1
            handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            emitted.add(key)
            stats.written += 1
            if stats.written % 5000 == 0:
                handle.flush()
        handle.flush()


def _report(stats: Stats, checkpoint_path: Path, elapsed: float) -> None:
    print("", flush=True)
    print("summary", flush=True)
    values = (
        ("loaded", stats.loaded),
        ("already written", stats.resumed),
        ("isbn13 kept", stats.passthrough),
        ("empty skipped", stats.empty),
        ("unique queries", stats.unique_queries),
        ("parse retries", stats.retries),
        ("books accepted", stats.model_accepted),
        ("rows written", stats.written),
    )
    for label, value in values:
        print(f"  {label:<18}{value}", flush=True)
    print(f"  {'checkpoint':<18}{checkpoint_path}", flush=True)
    print(f"  {'elapsed':<18}{_duration(elapsed)}", flush=True)


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify RawMention JSONL rows into verified book mentions with a local instruct model.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", required=True, type=Path, help="RawMention JSONL to read.")
    parser.add_argument("--output", required=True, type=Path, help="RawMention JSONL to append accepted rows to.")
    parser.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct", help="Hugging Face causal LM id.")
    parser.add_argument("--batch-size", type=int, default=32, help="Prompts per generation batch.")
    parser.add_argument("--limit", type=int, default=0, help="Maximum input rows to read; 0 means all.")
    args = parser.parse_args(argv)
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if args.limit < 0:
        parser.error("--limit must be 0 or greater")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if not args.input.is_file():
        print(f"error: input file not found: {args.input}", file=sys.stderr, flush=True)
        return 2
    if args.output.exists() and not args.output.is_file():
        print(f"error: output path is not a file: {args.output}", file=sys.stderr, flush=True)
        return 2
    if args.output.exists() and args.output.resolve() == args.input.resolve():
        print("error: --output must differ from --input", file=sys.stderr, flush=True)
        return 2

    args.output.parent.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output.parent / f"{args.output.name}.checkpoint.jsonl"
    started = time.monotonic()

    _line("input", str(args.input))
    _line("output", str(args.output))
    _line("model", args.model)
    repaired = _repair_tail(args.output)
    if repaired:
        _line("repair", f"dropped {repaired} bytes of a partial trailing line")

    decisions = _load_checkpoint(checkpoint_path, args.model)
    emitted = _load_emitted(args.output)
    stats = Stats()
    pending = _collect_pending(args.input, args.limit, decisions, emitted, stats)
    _line(
        "read",
        f"{stats.loaded} rows  {stats.passthrough} isbn13  {stats.resumed} written  "
        f"{stats.empty} empty  {len(pending)} new queries  {len(decisions)} cached",
    )

    status = 0
    try:
        if pending:
            _line("load", args.model)
            classifier = Classifier(args.model)
            _classify_pending(
                classifier,
                pending,
                decisions,
                checkpoint_path,
                args.model,
                args.batch_size,
                stats,
            )
        else:
            _line("load", "skipped, no new queries")
        _emit(args.input, args.limit, decisions, emitted, stats, args.output)
    except KeyboardInterrupt:
        print("interrupted: rerun the same command to resume", file=sys.stderr, flush=True)
        status = 130

    _line("write", f"{stats.written} rows")
    _report(stats, checkpoint_path, time.monotonic() - started)
    return status


if __name__ == "__main__":
    sys.exit(main())
