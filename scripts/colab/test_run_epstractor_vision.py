#!/usr/bin/env python3
from __future__ import annotations

import importlib.util
import io
import json
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

SPEC = importlib.util.spec_from_file_location(
    "run_epstractor_vision", Path(__file__).with_name("run_epstractor_vision.py")
)
assert SPEC is not None and SPEC.loader is not None
vision = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = vision
SPEC.loader.exec_module(vision)

DATASET = "public-records-research/epstractor-raw"
CONFIG = "epstein_estate_2025_11"


def encode_png(image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def fake_rows(payload: bytes, count: int) -> list[dict]:
    return [
        {
            "path": f"photos/{index:02d}.jpg",
            "source": "house_oversight",
            "file_type": "image",
            "file_size": len(payload),
            "extension": ".jpg",
            "content": payload,
            "content_available": True,
        }
        for index in range(count)
    ]


def stream_refs(rows: list[dict], start_index: int = 0, limit: int = 100):
    captured: dict[str, object] = {}

    def load_dataset(dataset, name=None, split=None, streaming=None):
        captured.update(dataset=dataset, name=name, split=split, streaming=streaming)
        return iter(rows)

    module = types.ModuleType("datasets")
    module.load_dataset = load_dataset
    stats = vision.RunStats()
    with mock.patch.dict(sys.modules, {"datasets": module}):
        images = list(vision.iter_estate_images(DATASET, CONFIG, start_index, limit, stats))
    return images, stats, captured


class DecodeImageBytesTest(unittest.TestCase):
    def test_png_bytes_become_rgb_image(self) -> None:
        from PIL import Image

        payload = encode_png(Image.new("RGBA", (16, 12), (10, 20, 30, 255)))
        image = vision.decode_image_bytes(payload)
        self.assertIsNotNone(image)
        self.assertEqual(image.mode, "RGB")
        self.assertEqual(image.size, (16, 12))
        self.assertEqual(image.getpixel((0, 0)), (10, 20, 30))

    def test_truncated_payload_is_rejected(self) -> None:
        from PIL import Image

        payload = encode_png(Image.new("RGB", (128, 128), (200, 100, 50)))
        self.assertIsNone(vision.decode_image_bytes(payload[:64]))
        self.assertIsNone(vision.decode_image_bytes(payload[: len(payload) // 3]))

    def test_garbage_and_empty_payloads_are_rejected(self) -> None:
        for payload in (None, b"", b"not an image", {"bytes": None}, b"\xff\xd8\xff"):
            with self.subTest(payload=payload):
                self.assertIsNone(vision.decode_image_bytes(payload))


class SanitizeSourceRefTest(unittest.TestCase):
    def test_traversal_and_separators_are_normalized(self) -> None:
        self.assertEqual(vision.sanitize_source_ref(r"..\..\2025\IMG_01.JPG"), "2025/IMG_01.JPG")
        self.assertEqual(vision.sanitize_source_ref("../../etc/passwd"), "etc/passwd")

    def test_unsafe_characters_and_controls_are_replaced(self) -> None:
        self.assertEqual(vision.sanitize_source_ref("a b/c?.jpg"), "a_b/c_.jpg")
        self.assertEqual(vision.sanitize_source_ref("x\x00y/z\n.jpg"), "xy/z.jpg")

    def test_missing_path_falls_back(self) -> None:
        self.assertEqual(vision.sanitize_source_ref("   "), "unknown")


class RowFilterTest(unittest.TestCase):
    def test_only_available_images_are_candidates(self) -> None:
        payload = b"payload"
        good = fake_rows(payload, 1)[0]
        self.assertTrue(vision.row_is_image_candidate(good))
        self.assertTrue(vision.row_is_image_candidate({**good, "extension": "JPEG"}))
        self.assertFalse(vision.row_is_image_candidate({**good, "content_available": False}))
        self.assertFalse(vision.row_is_image_candidate({**good, "content": None}))
        self.assertFalse(vision.row_is_image_candidate({**good, "file_type": "pdf"}))
        self.assertFalse(vision.row_is_image_candidate({**good, "extension": ".jfif"}))


class StreamIngestTest(unittest.TestCase):
    def test_stream_filters_rows_and_counts_failures(self) -> None:
        from PIL import Image

        payload = encode_png(Image.new("RGB", (8, 8), (1, 2, 3)))
        rows = [
            {**fake_rows(payload, 1)[0], "path": "photos/one.jpg"},
            {**fake_rows(b"%PDF", 1)[0], "path": "docs/letter.pdf", "file_type": "pdf", "extension": ".pdf"},
            {**fake_rows(b"truncated", 1)[0], "path": "photos/two.jpg"},
            {**fake_rows(payload, 1)[0], "path": "photos/three.jpg", "content_available": False},
            {**fake_rows(payload, 1)[0], "path": "../photos/four.png", "extension": ".png"},
        ]
        images, stats, captured = stream_refs(rows)
        self.assertEqual([reference for reference, _ in images], ["photos/one.jpg", "photos/four.png"])
        self.assertEqual([image.size for _, image in images], [(8, 8), (8, 8)])
        self.assertEqual(captured, {"dataset": DATASET, "name": CONFIG, "split": "train", "streaming": True})
        self.assertEqual((stats.rows_seen, stats.rows_skipped, stats.images_failed), (5, 2, 1))

    def test_start_index_and_limit_apply_to_rows(self) -> None:
        from PIL import Image

        payload = encode_png(Image.new("RGB", (4, 4), (9, 9, 9)))
        images, stats, _ = stream_refs(fake_rows(payload, 6), start_index=2, limit=3)
        self.assertEqual([reference for reference, _ in images], ["photos/02.jpg", "photos/03.jpg", "photos/04.jpg"])
        self.assertEqual(stats.rows_seen, 3)


class MentionRecordTest(unittest.TestCase):
    def record(self) -> dict:
        box = vision.BookBox(10, 20, 40, 120, 0.81234)
        metrics = vision.SharpnessMetrics(30, 100, 123.456, 789.01)
        book = vision.BookRead("The Plague", "Albert Camus", 0.73456)
        return vision.build_mention_record(DATASET, "2025/IMG_0001.JPG", box, metrics, book)

    def test_record_matches_raw_mention_schema(self) -> None:
        record = self.record()
        self.assertEqual(record["modality"], "vision")
        self.assertEqual(record["relation"], "shelf_photo")
        self.assertEqual(record["source_dataset"], DATASET)
        self.assertEqual(record["document_id"], "2025/IMG_0001.JPG")
        self.assertEqual(record["source_ref"], "2025/IMG_0001.JPG")
        self.assertEqual(record["raw_title"], "The Plague")
        self.assertEqual(record["raw_author"], "Albert Camus")
        self.assertIsNone(record["isbn13"])
        self.assertIsNone(record["isbn10"])
        self.assertEqual(record["char_offset"], 0)
        self.assertEqual(record["confidence"], 0.7346)
        self.assertTrue(0.0 <= record["confidence"] <= 1.0)
        self.assertEqual(record["excerpt"], "bbox=[10,20,40,120] lap=123.5 ten=789.0")
        self.assertEqual(
            list(record),
            [
                "modality",
                "source_dataset",
                "source_ref",
                "document_id",
                "relation",
                "raw_title",
                "raw_author",
                "isbn13",
                "isbn10",
                "excerpt",
                "char_offset",
                "confidence",
            ],
        )

    def test_record_serializes_to_one_jsonl_line(self) -> None:
        line = json.dumps(self.record(), ensure_ascii=False)
        self.assertNotIn(chr(10), line)
        self.assertEqual(json.loads(line), self.record())
        self.assertIn("shelf_photo", line)


if __name__ == "__main__":
    unittest.main()
