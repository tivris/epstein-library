#!/usr/bin/env python3
from __future__ import annotations

import argparse
import ctypes
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import time
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

if TYPE_CHECKING:
    from PIL.Image import Image

DATASET = "public-records-research/epstractor-raw"
DEFAULT_CONFIG = "epstein_estate_2025_11"
SPLIT = "train"
IMAGE_EXTENSIONS = frozenset({"jpg", "jpeg", "png", "webp", "tif", "tiff"})
BOOK_CLASS_ID = 73
SPINE_MIN_WIDTH = 24
SPINE_MIN_HEIGHT = 64
SPINE_MIN_LAPLACIAN = 60.0
SPINE_MIN_TENENGRAD = 200.0
SHARPNESS_LIBRARY = Path("/tmp/libel_sharpness.so")
BRIDGE_SOURCE = Path("/tmp/el_sharpness_bridge.cpp")
MANIFEST_NAME = "manifest.json"
REF_MAX_CHARS = 400
CONTROL_CHARS = re.compile(r"[\x00-\x1f\x7f]")
UNSAFE_REF_CHARS = re.compile(r"[^A-Za-z0-9._-]+")
VLM_MAX_NEW_TOKENS = 192
VLM_MIN_PIXELS = 4 * 28 * 28
VLM_MAX_PIXELS = 1280 * 28 * 28
PROGRESS_EVERY_IMAGES = 50
REQUIRED_PACKAGES = ("torch", "ultralytics", "datasets", "PIL")
VLM_PACKAGES = ("transformers", "accelerate")

PROMPT = (
    'Read any clearly legible book title and author on this book spine or cover. '
    'If the text is blurred, too small, or unreadable, return {"readable": false, "books": []}. '
    'NEVER guess or invent a title. '
    'Output ONLY JSON: {"readable": true/false, "books": [{"title": "...", "author": "..." or null, "confidence": 0.0-1.0}]}'
)

BRIDGE_CPP = """#include "epstein_library/sharpness.hpp"

#include <cstddef>
#include <cstdint>

extern "C" {

int el_compute_sharpness(const std::uint8_t* gray, int width, int height,
                         std::size_t row_stride_px, int* out_width, int* out_height,
                         double* out_laplacian_variance, double* out_tenengrad_mean) {
  if (out_width == nullptr || out_height == nullptr || out_laplacian_variance == nullptr ||
      out_tenengrad_mean == nullptr) {
    return 2;
  }
  const el::vision::SharpnessMetrics metrics =
      el::vision::compute_sharpness(gray, width, height, row_stride_px);
  *out_width = metrics.width;
  *out_height = metrics.height;
  *out_laplacian_variance = metrics.laplacian_variance;
  *out_tenengrad_mean = metrics.tenengrad_mean;
  return 0;
}

int el_passes_spine_gate(int width, int height, double laplacian_variance, double tenengrad_mean,
                         int min_width_px, int min_height_px, double min_laplacian_variance,
                         double min_tenengrad_mean) {
  const el::vision::SharpnessMetrics metrics{width, height, laplacian_variance, tenengrad_mean};
  const el::vision::SpineGateConfig config{min_width_px, min_height_px, min_laplacian_variance,
                                           min_tenengrad_mean};
  return el::vision::passes_spine_gate(metrics, config) ? 1 : 0;
}

}
"""


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Estate photo shelf scan: stream public-records-research/epstractor-raw, run Ultralytics YOLO "
            "book detection, the C++23 sharpness spine gate, and Qwen2.5-VL spine reading."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--dataset", default=DATASET, help="Hugging Face dataset streamed with streaming=True")
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Dataset configuration passed as name=")
    parser.add_argument("--start-index", type=int, default=0, help="Dataset rows to skip before scanning")
    parser.add_argument("--max-images", type=int, default=5000, help="Maximum decodable images to scan")
    parser.add_argument(
        "--output-jsonl",
        default="/content/epstractor_vision_mentions.jsonl",
        help="RawMention JSONL appended per extracted book",
    )
    parser.add_argument(
        "--crops-tar", default="/content/passing_spine_crops.tar", help="Tar of passing crops plus the manifest"
    )
    parser.add_argument("--sharpness-src", default="/content/sharpness.cpp", help="Path to src/vision/sharpness.cpp")
    parser.add_argument(
        "--include-dir", default="/content/include", help="Include root holding epstein_library/sharpness.hpp"
    )
    parser.add_argument("--yolo-model", default="yolov8m.pt", help="Ultralytics COCO checkpoint whose class 73 is book")
    parser.add_argument(
        "--vlm-model", default="Qwen/Qwen2.5-VL-7B-Instruct", help="Hugging Face VLM used for spine reading"
    )
    parser.add_argument("--yolo-conf", type=float, default=0.30, help="Minimum YOLO book confidence")
    parser.add_argument("--batch-size", type=int, default=8, help="Images per YOLO forward pass")
    parser.add_argument("--skip-vlm", action="store_true", help="Run YOLO and the C++ sharpness gate only")
    args = parser.parse_args(argv)
    if args.start_index < 0:
        parser.error("--start-index must be zero or greater")
    if args.max_images < 1:
        parser.error("--max-images must be at least 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")
    if not 0.0 <= args.yolo_conf <= 1.0:
        parser.error("--yolo-conf must be between 0.0 and 1.0")
    return args


def missing_packages(skip_vlm: bool) -> list[str]:
    required = REQUIRED_PACKAGES if skip_vlm else (*REQUIRED_PACKAGES, *VLM_PACKAGES)
    return [name for name in required if importlib.util.find_spec(name) is None]


def include_root(header_path: Path) -> Path:
    if header_path.is_file():
        return header_path.parent.parent if header_path.parent.name == "epstein_library" else header_path.parent
    return header_path


def build_sharpness_library(cpp_path: Path, include_dir: Path) -> Path:
    if not cpp_path.is_file():
        raise SystemExit(f"sharpness source not found: {cpp_path}")
    include_dirs = [include_root(include_dir)]
    sibling = cpp_path.resolve().parent.parent / "include"
    if sibling.is_dir() and sibling not in include_dirs:
        include_dirs.append(sibling)
    if not any((directory / "epstein_library" / "sharpness.hpp").is_file() for directory in include_dirs):
        searched = ", ".join(str(directory) for directory in include_dirs)
        raise SystemExit(f"epstein_library/sharpness.hpp not found under {searched}; pass --include-dir")
    compiler = shutil.which("g++")
    if compiler is None:
        raise SystemExit("g++ not found; install build-essential or g++ 13 before running")
    BRIDGE_SOURCE.write_text(BRIDGE_CPP, encoding="utf-8")
    SHARPNESS_LIBRARY.unlink(missing_ok=True)
    last_error = ""
    for standard in ("-std=c++23", "-std=c++2b"):
        command = [
            compiler,
            "-O3",
            standard,
            "-shared",
            "-fPIC",
            "-o",
            str(SHARPNESS_LIBRARY),
            *[f"-I{directory}" for directory in include_dirs],
            str(BRIDGE_SOURCE),
            str(cpp_path),
        ]
        print("$", " ".join(command), flush=True)
        result = subprocess.run(command, capture_output=True, text=True)
        if result.returncode == 0:
            return SHARPNESS_LIBRARY
        last_error = result.stderr.strip() or result.stdout.strip()
        option_markers = ("unrecognized command line option", "unrecognised command line option")
        if not any(marker in last_error for marker in option_markers):
            break
    raise SystemExit(f"sharpness build failed:\n{last_error}")


@dataclass(frozen=True)
class SharpnessMetrics:
    width: int
    height: int
    laplacian_variance: float
    tenengrad_mean: float


class SharpnessGate:
    def __init__(self, library_path: Path) -> None:
        self._library = ctypes.CDLL(str(library_path))
        self._compute = self._library.el_compute_sharpness
        self._compute.argtypes = [
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_double),
        ]
        self._compute.restype = ctypes.c_int
        self._passes = self._library.el_passes_spine_gate
        self._passes.argtypes = [
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_double,
            ctypes.c_double,
        ]
        self._passes.restype = ctypes.c_int

    def score(self, gray: bytes, width: int, height: int) -> SharpnessMetrics:
        if width < 1 or height < 1:
            raise ValueError("crop dimensions must be positive")
        if len(gray) != width * height:
            raise ValueError(f"gray payload is {len(gray)} bytes, expected {width * height}")
        buffer = (ctypes.c_uint8 * len(gray)).from_buffer_copy(gray)
        out_width = ctypes.c_int(0)
        out_height = ctypes.c_int(0)
        laplacian = ctypes.c_double(0.0)
        tenengrad = ctypes.c_double(0.0)
        code = self._compute(
            buffer,
            width,
            height,
            width,
            ctypes.byref(out_width),
            ctypes.byref(out_height),
            ctypes.byref(laplacian),
            ctypes.byref(tenengrad),
        )
        if code != 0:
            raise RuntimeError(f"el_compute_sharpness returned {code}")
        return SharpnessMetrics(out_width.value, out_height.value, laplacian.value, tenengrad.value)

    def passes(self, metrics: SharpnessMetrics) -> bool:
        return bool(
            self._passes(
                metrics.width,
                metrics.height,
                metrics.laplacian_variance,
                metrics.tenengrad_mean,
                SPINE_MIN_WIDTH,
                SPINE_MIN_HEIGHT,
                SPINE_MIN_LAPLACIAN,
                SPINE_MIN_TENENGRAD,
            )
        )


def verify_gate_binding(gate: SharpnessGate) -> None:
    width, height = 32, 96
    probe = bytes((x * 29 + y * 17) % 256 for y in range(height) for x in range(width))
    metrics = gate.score(probe, width, height)
    if (metrics.width, metrics.height) != (width, height):
        raise SystemExit("sharpness binding returned unexpected dimensions")


@dataclass
class RunStats:
    rows_seen: int = 0
    rows_skipped: int = 0
    images_scanned: int = 0
    yolo_book_boxes: int = 0
    crops_passed_sharpness: int = 0
    vlm_readable_books: int = 0
    images_failed: int = 0


def sanitize_source_ref(path: str) -> str:
    text = CONTROL_CHARS.sub("", str(path).replace("\\", "/")).strip()
    parts = [
        UNSAFE_REF_CHARS.sub("_", part).strip("._")
        for part in text.split("/")
        if part.strip() and part not in (".", "..")
    ]
    cleaned = "/".join(part for part in parts if part)[:REF_MAX_CHARS].strip("/")
    return cleaned or "unknown"


def normalized_extension(row: dict[str, Any]) -> str:
    extension = str(row.get("extension") or "").strip().lower().lstrip(".")
    if not extension:
        extension = Path(str(row.get("path") or "")).suffix.lower().lstrip(".")
    return extension


def row_is_image_candidate(row: dict[str, Any]) -> bool:
    if not row.get("content_available"):
        return False
    if row.get("content") is None:
        return False
    if str(row.get("file_type") or "").strip().lower() != "image":
        return False
    return normalized_extension(row) in IMAGE_EXTENSIONS


def decode_image_bytes(payload: Any) -> Image | None:
    from PIL import Image as PilImage

    if isinstance(payload, dict):
        payload = payload.get("bytes")
    if isinstance(payload, memoryview):
        payload = payload.tobytes()
    if not isinstance(payload, (bytes, bytearray)) or not payload:
        return None
    try:
        with PilImage.open(io.BytesIO(bytes(payload))) as image:
            image.load()
            return image.convert("RGB")
    except (OSError, SyntaxError, ValueError, PilImage.DecompressionBombError):
        return None


def image_ref_from_row(row: dict[str, Any], config: str, ordinal: int) -> str:
    path = row.get("path")
    if isinstance(path, str) and path.strip():
        return sanitize_source_ref(path)
    return f"{config}/{ordinal:06d}"


def iter_estate_images(
    dataset: str, config: str, start_index: int, limit: int, stats: RunStats
) -> Iterator[tuple[str, Image]]:
    from datasets import load_dataset

    stream = load_dataset(dataset, name=config, split=SPLIT, streaming=True)
    emitted = 0
    for ordinal, row in enumerate(stream):
        if ordinal < start_index:
            continue
        if emitted >= limit:
            return
        stats.rows_seen += 1
        if not row_is_image_candidate(row):
            stats.rows_skipped += 1
            continue
        image = decode_image_bytes(row.get("content"))
        if image is None:
            stats.images_failed += 1
            print(f"warning: undecodable image row={ordinal} path={row.get('path')!r}", file=sys.stderr, flush=True)
            continue
        emitted += 1
        yield image_ref_from_row(row, config, ordinal), image


class BookBox(NamedTuple):
    x1: int
    y1: int
    x2: int
    y2: int
    confidence: float

    @property
    def bounds(self) -> tuple[int, int, int, int]:
        return (self.x1, self.y1, self.x2, self.y2)


def load_detector(weights: str) -> Any:
    from ultralytics import YOLO

    model = YOLO(weights)
    label = model.names.get(BOOK_CLASS_ID)
    if label != "book":
        raise SystemExit(
            f"{weights} maps class {BOOK_CLASS_ID} to {label!r}, not 'book'; "
            "pass a COCO checkpoint such as yolov8m.pt"
        )
    return model


def resolved_device() -> str:
    import torch

    if torch.cuda.is_available():
        print(f"gpu: {torch.cuda.get_device_name(0)}", flush=True)
        return "cuda:0"
    print("warning: no CUDA device; running on CPU, which is far slower", file=sys.stderr, flush=True)
    return "cpu"


def detect_book_boxes(model: Any, images: Sequence[Image], min_conf: float, device: str) -> list[list[BookBox]]:
    results = model.predict(source=list(images), conf=min_conf, classes=[BOOK_CLASS_ID], device=device, verbose=False)
    detections: list[list[BookBox]] = []
    for result in results:
        frame_height, frame_width = result.orig_shape
        if result.boxes is None:
            detections.append([])
            continue
        boxes: list[BookBox] = []
        for coordinates, confidence in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist()):
            x1 = max(0, min(int(round(coordinates[0])), frame_width - 1))
            y1 = max(0, min(int(round(coordinates[1])), frame_height - 1))
            x2 = max(x1 + 1, min(int(round(coordinates[2])), frame_width))
            y2 = max(y1 + 1, min(int(round(coordinates[3])), frame_height))
            boxes.append(BookBox(x1, y1, x2, y2, float(confidence)))
        detections.append(boxes)
    return detections


@dataclass(frozen=True)
class BookRead:
    title: str
    author: str | None
    confidence: float


def parse_json_payload(answer: str) -> dict[str, Any] | None:
    text = answer.strip()
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        return None
    try:
        payload = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def books_from_answer(answer: str) -> list[BookRead]:
    payload = parse_json_payload(answer)
    if payload is None or payload.get("readable") is not True:
        return []
    items = payload.get("books")
    if not isinstance(items, list):
        return []
    books: list[BookRead] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        title = " ".join(str(item.get("title") or "").split())
        if len(title) < 2:
            continue
        author_value = item.get("author")
        author = " ".join(author_value.split()) if isinstance(author_value, str) else ""
        try:
            confidence = float(item.get("confidence", 0.0))
        except (TypeError, ValueError):
            confidence = 0.0
        books.append(BookRead(title[:300], author[:200] or None, min(1.0, max(0.0, confidence))))
    return books


class QwenReader:
    def __init__(self, model_id: str) -> None:
        import torch
        from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

        self._torch = torch
        self._model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_id, torch_dtype=torch.bfloat16, device_map="auto"
        )
        self._model.eval()
        try:
            self._processor = AutoProcessor.from_pretrained(
                model_id, min_pixels=VLM_MIN_PIXELS, max_pixels=VLM_MAX_PIXELS
            )
        except Exception:
            self._processor = AutoProcessor.from_pretrained(model_id)

    def read(self, crop: Image) -> list[BookRead]:
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PROMPT}]}]
        prompt = self._processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self._processor(text=[prompt], images=[crop.convert("RGB")], return_tensors="pt")
        inputs = inputs.to(self._model.device)
        with self._torch.inference_mode():
            generated = self._model.generate(**inputs, max_new_tokens=VLM_MAX_NEW_TOKENS, do_sample=False)
        answer = self._processor.batch_decode(generated[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True)[0]
        return books_from_answer(answer)


def png_bytes(image: Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def add_bytes_member(archive: tarfile.TarFile, member_name: str, payload: bytes) -> None:
    info = tarfile.TarInfo(member_name)
    info.size = len(payload)
    info.mtime = int(time.time())
    info.mode = 0o644
    archive.addfile(info, io.BytesIO(payload))


def add_json_member(archive: tarfile.TarFile, member_name: str, payload: dict[str, Any]) -> None:
    add_bytes_member(archive, member_name, json.dumps(payload, ensure_ascii=False, indent=2).encode("utf-8"))


def slug(text: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return cleaned[:80].strip("-") or "image"


def iso_timestamp(seconds: float) -> str:
    return datetime.fromtimestamp(seconds, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def build_mention_record(
    source_dataset: str, source_ref: str, box: BookBox, metrics: SharpnessMetrics, book: BookRead
) -> dict[str, Any]:
    return {
        "modality": "vision",
        "source_dataset": source_dataset,
        "source_ref": source_ref,
        "document_id": source_ref,
        "relation": "shelf_photo",
        "raw_title": book.title,
        "raw_author": book.author,
        "isbn13": None,
        "isbn10": None,
        "excerpt": (
            f"bbox=[{box.x1},{box.y1},{box.x2},{box.y2}] "
            f"lap={metrics.laplacian_variance:.1f} ten={metrics.tenengrad_mean:.1f}"
        ),
        "char_offset": 0,
        "confidence": round(book.confidence, 4),
    }


@dataclass
class EstateVisionRunner:
    args: argparse.Namespace
    gate: SharpnessGate
    detector: Any
    reader: QwenReader | None
    archive: tarfile.TarFile
    mentions: Any
    device: str
    stats: RunStats
    crops: list[dict[str, Any]] = field(default_factory=list)
    seen: set[tuple[str, str, tuple[int, int, int, int]]] = field(default_factory=set)
    member_names: set[str] = field(default_factory=set)
    reported_at: int = 0

    def run(self) -> None:
        pending: list[tuple[str, Image]] = []
        for item in iter_estate_images(
            self.args.dataset, self.args.config, self.args.start_index, self.args.max_images, self.stats
        ):
            pending.append(item)
            if len(pending) == self.args.batch_size:
                self.consume(pending)
                pending = []
        if pending:
            self.consume(pending)

    def consume(self, batch: list[tuple[str, Image]]) -> None:
        identifiers = [identifier for identifier, _ in batch]
        images = [image for _, image in batch]
        detections = detect_book_boxes(self.detector, images, self.args.yolo_conf, self.device)
        for identifier, image, boxes in zip(identifiers, images, detections):
            self.stats.images_scanned += 1
            try:
                self.process_image(identifier, image, boxes)
            except Exception as error:
                self.stats.images_failed += 1
                print(f"warning: {identifier}: {error}", file=sys.stderr, flush=True)
        self.report_progress()

    def report_progress(self) -> None:
        if self.stats.images_scanned - self.reported_at < PROGRESS_EVERY_IMAGES:
            return
        self.reported_at = self.stats.images_scanned
        print(
            f"scanned={self.stats.images_scanned} boxes={self.stats.yolo_book_boxes} "
            f"passed={self.stats.crops_passed_sharpness} books={self.stats.vlm_readable_books}",
            flush=True,
        )

    def process_image(self, identifier: str, image: Image, boxes: Sequence[BookBox]) -> None:
        for index, box in enumerate(boxes):
            self.stats.yolo_book_boxes += 1
            crop = image.crop(box.bounds)
            metrics = self.gate.score(crop.convert("L").tobytes(), crop.width, crop.height)
            if not self.gate.passes(metrics):
                continue
            self.stats.crops_passed_sharpness += 1
            crop_id = f"{slug(identifier)}-{index:02d}"
            member_name = self.unique_member_name(crop_id)
            add_bytes_member(self.archive, member_name, png_bytes(crop))
            books = self.read_books(crop_id, crop)
            for book in books:
                self.emit_mention(identifier, box, metrics, book)
            self.crops.append(
                {
                    "crop_id": crop_id,
                    "image_id": identifier,
                    "member": member_name,
                    "bbox": list(box.bounds),
                    "yolo_confidence": round(box.confidence, 4),
                    "width": crop.width,
                    "height": crop.height,
                    "laplacian_variance": round(metrics.laplacian_variance, 4),
                    "tenengrad_mean": round(metrics.tenengrad_mean, 4),
                    "books": [
                        {"title": book.title, "author": book.author, "confidence": round(book.confidence, 4)}
                        for book in books
                    ],
                }
            )

    def unique_member_name(self, crop_id: str) -> str:
        member_name = f"crops/{crop_id}.png"
        suffix = 1
        while member_name in self.member_names:
            suffix += 1
            member_name = f"crops/{crop_id}-{suffix}.png"
        self.member_names.add(member_name)
        return member_name

    def read_books(self, crop_id: str, crop: Image) -> list[BookRead]:
        if self.reader is None:
            return []
        try:
            return self.reader.read(crop)
        except Exception as error:
            print(f"warning: vlm {crop_id}: {error}", file=sys.stderr, flush=True)
            return []

    def emit_mention(self, identifier: str, box: BookBox, metrics: SharpnessMetrics, book: BookRead) -> None:
        key = (identifier, book.title.casefold(), box.bounds)
        if key in self.seen:
            return
        record = build_mention_record(self.args.dataset, identifier, box, metrics, book)
        self.mentions.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.mentions.flush()
        os.fsync(self.mentions.fileno())
        self.seen.add(key)
        self.stats.vlm_readable_books += 1

    def manifest(self, started_at: float) -> dict[str, Any]:
        return {
            "dataset": self.args.dataset,
            "config": self.args.config,
            "split": SPLIT,
            "yolo_model": self.args.yolo_model,
            "vlm_model": None if self.args.skip_vlm else self.args.vlm_model,
            "relation": "shelf_photo",
            "modality": "vision",
            "gate": {
                "min_width_px": SPINE_MIN_WIDTH,
                "min_height_px": SPINE_MIN_HEIGHT,
                "min_laplacian_variance": SPINE_MIN_LAPLACIAN,
                "min_tenengrad_mean": SPINE_MIN_TENENGRAD,
            },
            "yolo_min_confidence": self.args.yolo_conf,
            "started_at": iso_timestamp(started_at),
            "finished_at": iso_timestamp(time.time()),
            "stats": {
                "rows_seen": self.stats.rows_seen,
                "rows_skipped": self.stats.rows_skipped,
                "images_scanned": self.stats.images_scanned,
                "yolo_book_boxes": self.stats.yolo_book_boxes,
                "crops_passed_sharpness": self.stats.crops_passed_sharpness,
                "vlm_readable_books": self.stats.vlm_readable_books,
                "images_failed": self.stats.images_failed,
            },
            "crops": self.crops,
        }


def print_summary(stats: RunStats, elapsed_sec: float) -> None:
    print()
    print(f"rows_seen: {stats.rows_seen}")
    print(f"rows_skipped: {stats.rows_skipped}")
    print(f"images_scanned: {stats.images_scanned}")
    print(f"yolo_book_boxes: {stats.yolo_book_boxes}")
    print(f"crops_passed_sharpness: {stats.crops_passed_sharpness}")
    print(f"vlm_readable_books: {stats.vlm_readable_books}")
    print(f"images_failed: {stats.images_failed}")
    print(f"elapsed_sec: {elapsed_sec:.1f}")
    print(
        f"EPSTRACTOR_VISION_DONE rows_seen={stats.rows_seen} rows_skipped={stats.rows_skipped} "
        f"images_scanned={stats.images_scanned} yolo_book_boxes={stats.yolo_book_boxes} "
        f"crops_passed_sharpness={stats.crops_passed_sharpness} "
        f"vlm_readable_books={stats.vlm_readable_books} images_failed={stats.images_failed} "
        f"elapsed_sec={elapsed_sec:.1f}",
        flush=True,
    )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    absent = missing_packages(args.skip_vlm)
    if absent:
        raise SystemExit(
            "missing Python packages: "
            + ", ".join(absent)
            + "; install with pip install datasets ultralytics transformers accelerate pillow"
        )
    started_at = time.time()
    print(f"dataset: {args.dataset} config={args.config} split={SPLIT}", flush=True)
    library = build_sharpness_library(Path(args.sharpness_src), Path(args.include_dir))
    gate = SharpnessGate(library)
    verify_gate_binding(gate)
    print(f"sharpness library: {library}", flush=True)
    device = resolved_device()
    detector = load_detector(args.yolo_model)
    print(f"yolo: {args.yolo_model} conf={args.yolo_conf}", flush=True)
    reader: QwenReader | None = None
    if not args.skip_vlm:
        print(f"vlm: loading {args.vlm_model}", flush=True)
        reader = QwenReader(args.vlm_model)
    for path in (Path(args.output_jsonl), Path(args.crops_tar)):
        path.parent.mkdir(parents=True, exist_ok=True)
    stats = RunStats()
    with tarfile.open(args.crops_tar, "w") as archive, open(args.output_jsonl, "a", encoding="utf-8") as mentions:
        runner = EstateVisionRunner(
            args=args,
            gate=gate,
            detector=detector,
            reader=reader,
            archive=archive,
            mentions=mentions,
            device=device,
            stats=stats,
        )
        try:
            runner.run()
        finally:
            add_json_member(archive, MANIFEST_NAME, runner.manifest(started_at))
            stats = runner.stats
    print_summary(stats, time.time() - started_at)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
