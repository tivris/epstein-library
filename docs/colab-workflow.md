# Colab workflow for Stage 2 bookshelf triage

This guide covers `notebooks/stage2_bookshelf_triage.ipynb`, the GPU notebook that turns bookshelf photographs into vision mentions for the catalog. It explains the Drive layout, shard sizing, checkpoint resume, moving outputs back with `rclone`, and running `reconcile` on the merged text and vision JSONL.

## What the notebook produces

The notebook writes three kinds of output to `MyDrive/epstein-library/processed/`:

- `spine_crops_shard_XXXX.tar` contains only crops that passed the C++ sharpness gate, plus a `manifest.jsonl` with crop provenance and metrics.
- `vlm_extractions.jsonl` contains one row per crop, including empty answers, for audit.
- `vision_mentions.jsonl` contains `RawMention` rows that Stage 4 `reconcile` reads next to the Stage 1 text mentions.

## Drive layout

```
MyDrive/epstein-library/
  raw/
    images/
      shard_0000/
      shard_0001/
    manifests/
      images.jsonl              optional URL manifest
  processed/
    image_index.jsonl           cached list of images and shards
    vision_checkpoint.jsonl     one row per attempted image
    spine_crops_index.jsonl     tar inventory, digests, crop ids
    spine_crops_shard_0000.tar
    spine_crops_shard_0001.tar
    vlm_checkpoint.jsonl        one row per attempted crop
    vlm_extractions.jsonl       model answers, including empty ones
    vision_mentions.jsonl       RawMention rows for reconcile
```

Each directory directly under `raw/images/` is a shard. Flat files in `raw/images/` are treated as `shard_0000`. Images may be JPEG, PNG, WebP, BMP, or TIFF.

To use URLs instead of Drive files, create `raw/manifests/images.jsonl` with one object per line:

```json
{"image_id": "doj-photo-000123", "url": "https://example.org/000123.jpg", "shard": "shard_0000"}
```

Set `INDEX_MODE=url` before running cell 4. Downloads are cached in `/content/work/image_cache` and verified with Pillow. The URL manifest is the source of truth for image ids in this mode.

## Shard size and tar size

Keep one Drive shard small enough to finish in a single Colab session. For this corpus, 2,000 to 5,000 images per shard is a practical range. Smaller shards make retries cheap and keep the image index fast to rebuild.

Crops are packed into tar files of 512 crops by default. Set `CROPS_PER_TAR` to change it. A 512 crop tar is usually 10 to 30 MB, which is small enough to re-read after a disconnect and large enough that Drive latency is amortized. Tars are append-only: a rerun packs only crops that are not in an existing tar. Existing tars are never rewritten, and changing `CROPS_PER_TAR` only affects tars created later.

## Checkpoint and resume behavior

Both checkpoints are append-only JSONL. Every append is flushed and fsynced before the next item starts, so a disconnect loses at most the item in flight.

Image checkpoint, `processed/vision_checkpoint.jsonl`:

- `status: done` means the image was decoded, detected, and its passing crops were recorded. It is skipped when those crops are still available, as described below.
- `status: error` means the image failed. It is retried until `MAX_IMAGE_ATTEMPTS` (default 3) failed attempts, then skipped.
- Delete individual lines, or the whole file, to force reprocessing. Existing crops and tars are not deleted.

A done image is skipped when its passing crops are in the local crop manifest or in a packed tar. Crops live in `/content/work` until cell 6 packs them. If the runtime dies before packing, the next detection pass reprocesses those images instead of losing their crops. Run cell 6 in the same session when you can.

Crop checkpoint, `processed/vlm_checkpoint.jsonl`:

- `done` and `empty` are terminal. `empty` is a valid answer: the model saw no legible text and returned an empty list.
- `invalid_json` is terminal by default. Set `RETRY_INVALID=1` to retry those crops.
- `error` is retried until `VLM_MAX_ATTEMPTS` (default 2) attempts.

The image index at `processed/image_index.jsonl` is reused for 24 hours. After adding images to Drive, set `REFRESH_INDEX=1` for one run, or delete the index file.

A crash between writing crops and writing the image checkpoint can repeat a few crops. Crop ids are deterministic, so repeats carry the same `crop_id` and the mention writer deduplicates them by dataset, document id, and title.

## Environment variables

Set these at the top of a cell before the relevant step, or use `os.environ`. The defaults are safe for a first run.

| Variable | Meaning | Default |
| --- | --- | --- |
| `SHARD` | Process one shard only | all shards |
| `INDEX_MODE` | `drive` or `url` | `drive` |
| `RUN_STAGE2` | Run detection in cell 5 | `1` |
| `RUN_VLM` | Run packing and inference in cell 6 | `1` |
| `YOLO_WEIGHTS` | Ultralytics checkpoint | `yolov8x.pt` |
| `VLM_BACKEND` | `transformers` or `vllm` | `transformers` |
| `VLM_MODEL_ID` | Hugging Face model id | `Qwen/Qwen2.5-VL-7B-Instruct` |
| `CROPS_PER_TAR` | Crops per tar shard | `512` |
| `DETECT_CONFIDENCE` | YOLO book confidence floor | `0.15` |
| `MAX_IMAGES_PER_SHARD` | Cap images per shard per run | `0` (no cap) |
| `MAX_CROPS_PER_RUN` | Cap crops sent to the VLM | `0` (no cap) |

## Moving outputs back to the workstation

The notebook already writes to Drive, so the transfer is a pull from Drive to the repository on the workstation. Install and configure rclone once:

```sh
brew install rclone
rclone config
```

Create a remote named `gdrive` of type `drive` and grant access. Then pull the small text outputs first:

```sh
rclone copy gdrive:epstein-library/processed ./data/processed \
  --include "vision_mentions.jsonl" \
  --include "vlm_extractions.jsonl" \
  --include "vlm_checkpoint.jsonl" \
  --progress
```

Pull the tar shards only if you want the crops on the workstation. They are not needed for `reconcile`:

```sh
rclone copy gdrive:epstein-library/processed ./data/processed \
  --include "spine_crops_shard_*.tar" \
  --progress --transfers 4
```

Verify the copy with checksums after either transfer:

```sh
rclone check gdrive:epstein-library/processed ./data/processed --checksum
```

Google Drive rate limits can return `403 rateLimitExceeded` during large pulls. Add `--tpslimit 8 --transfers 4` and rerun. `rclone copy` is resumable and skips files that already match.

## Running reconcile on text plus vision

Merge the Stage 1 and Stage 2 mention files:

```sh
cat data/processed/text_mentions.jsonl data/processed/vision_mentions.jsonl \
  > data/processed/merged_mentions.jsonl
```

Then run the Stage 4 command from the repository root:

```sh
./build/epstein-library reconcile \
  --input data/processed/merged_mentions.jsonl \
  --output data/catalog/catalog.json \
  --min-confidence 0.4
```

Add `--offline` to skip Open Library lookups, or `--cache-dir data/processed/openlibrary-cache` to reuse responses. The command prints how many mentions were loaded and kept and how many books were emitted.

Vision rows use `relation: "shelf_photo"`. Reconcile maps that relation to `signalSummary.possession = true`, so a book seen on a shelf and mentioned in an email ends up with both possession and engagement signals on one record. Reconcile currently records mention-based evidence with `modality: "text"`, including vision rows; the relation is the field that carries the visual signal.

Sanity check the merged output before trusting it:

```sh
python3 - <<'PY'
import json
rows = [json.loads(line) for line in open('data/processed/vision_mentions.jsonl') if line.strip()]
assert all(0.0 <= row['confidence'] <= 1.0 for row in rows)
assert all(row['relation'] == 'shelf_photo' for row in rows)
print(len(rows), 'vision mentions')
PY
```

## GPU and model notes

An L4 with 24 GB or an A100 with 40 GB runs Qwen2.5-VL-7B in bfloat16. A T4 with 16 GB triggers the 4-bit path in cell 6 automatically and is slower. If the model still runs out of memory, lower `DETECT_BATCH` and `INFER_SIZE` for detection, and let the transformers path send one crop at a time.

The default backend is `transformers` because it needs no extra server. For a large run, `vllm` is faster:

```python
%pip install -q vllm
```

Then set `VLM_BACKEND=vllm` and rerun cell 6. The notebook starts the OpenAI-compatible server on port 8000 and waits up to 15 minutes. Use a fresh runtime for vLLM if the transformers install has already pulled a conflicting torch build.

## Troubleshooting

- `No GPU is visible`: set Runtime, Change runtime type, Hardware accelerator to GPU.
- `class 73 is not book`: `YOLO_WEIGHTS` is not a COCO checkpoint. Use `yolov8x.pt` or another COCO model.
- `libepstein_sharpness was not built`: check the cmake output in cell 3. The build needs a C++23 compiler; the cell installs g++-12 or g++-13 when the default compiler is older.
- Colab restarted after `%pip`: rerun cells 1 to 4. Checkpoints and the image index are on Drive.
- Drive is slow or returns 403: checkpointing makes retries safe. Reduce shard size and use rclone with `--tpslimit` when pulling.
- URL mode fills the Colab disk: each shard caches full images under `/content/work/image_cache`. Clear that folder between shards if space runs low.
- A crop is marked `empty`: that is a deliberate refusal, not a failure. Check `vlm_extractions.jsonl` for the raw answer.

## Runtime expectations

Detection dominates the first pass. A shard of a few thousand photographs takes hours on an L4, depending on resolution and the number of tiles. VLM reading is slower per crop but only sees crops that passed the gate, which is usually a small fraction of the detections in a dense shelf photograph. Run one shard first, inspect `vlm_extractions.jsonl` and the empty rate, then scale out.
