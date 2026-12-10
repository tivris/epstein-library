# epstein-library

Cross-modal C++23 and GPU pipeline to reconstruct books read, discussed, purchased, or photographed across public Epstein case records.

Start with the curated reading list: **[docs/high-signal-books.md](docs/high-signal-books.md)**

## Results

Scanned **3,027,026** documents (DOJ EFTA OCR, Data Sets 9 to 11, House Oversight estate releases, FBI/SDNY *US v. Maxwell* OCR, recovered redactions, court filings, and mirrored email archives) and **6,632** DOJ and estate photographs.

- **184** audited literary and intellectual books in [docs/high-signal-books.md](docs/high-signal-books.md) and [data/catalog/high_signal_read_catalog.json](data/catalog/high_signal_read_catalog.json) (**135** active reading/discussion, **49** purchased/requested, **99** verified via Open Library).
- **1,168** total raw reconciled entries across text and vision in [data/catalog/full_cross_modal_catalog.json](data/catalog/full_cross_modal_catalog.json).
- **110** ISBN-verified entries in [data/catalog/verified_isbn_catalog.json](data/catalog/verified_isbn_catalog.json).

Every entry links back to its source document IDs (such as `EFTA00672693` or House Oversight record IDs) and the specific reading or purchase signal.

## Pipeline

1. **Stage 1: Text and correspondence mining (`src/text/`, `scripts/colab/scan_nikity_text.py`, `scripts/colab/extract_books_from_mentions.py`)**
   Scans OCR Parquet corpora with DuckDB and RE2 heuristics for ISBNs, reading discussions, recommendations, Amazon/Kindle receipts, and rare-book invoices, then filters candidate mentions with `Qwen2.5-7B-Instruct`.
2. **Stage 2: Bookshelf and interior vision (`src/vision/`, `notebooks/stage2_bookshelf_triage.ipynb`, `scripts/colab/run_stage2_vision.py`, `scripts/colab/run_epstractor_vision.py`)**
   Runs YOLO book detection (`yolo11n`), filters blurry crops with a C++23 Laplacian-variance sharpness gate to avoid hallucinated titles, and reads passing spines with `Qwen2.5-VL-7B-Instruct`.
3. **Stage 3: Bibliographic normalization (`src/catalog/`)**
   Validates ISBN-10/13 checksums, resolves titles and authors against Open Library, and deduplicates candidates with a C++23 trigram and Levenshtein matcher.
4. **Stage 4: Cross-modal reconciliation (`src/catalog/reconcile.cpp`)**
   Merges text and vision provenance per work, scores evidence strength, and exports JSON catalogs conforming to [schemas/book-record.schema.json](schemas/book-record.schema.json).

## Build and test

Requires a C++23 compiler, CMake 3.20+, DuckDB, RE2, simdjson, nlohmann/json, and libcurl.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build --output-on-failure
./build/epstein-library
```

## Repository layout

- `docs/high-signal-books.md`: Audited 184-book reading list grouped into 6 categories with document provenance.
- `docs/pipeline.md`: Four-stage pipeline architecture.
- `docs/colab-workflow.md`: GPU Colab workflow for Stage 2 bookshelf triage.
- `data/catalog/`: Final JSON catalogs (raw datasets and intermediate caches are gitignored).
- `include/epstein_library/` and `src/`: C++23 scanner, ISBN validator, sharpness gate, fuzzy matcher, Open Library client, and reconciler.
- `scripts/colab/` and `notebooks/`: Streaming Hugging Face dataset scanners and GPU vision/LLM extraction scripts.
- `tests/`: CTest unit suite.

## License

Code in this repository is licensed under the [MIT License](LICENSE). Quoted excerpts and document identifiers come from publicly released government and court records.
