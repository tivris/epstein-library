# Pipeline Architecture

## Stage 1: Text and Correspondence Mining (`src/text/`)

Primary sources:
- Existing OCR Parquet corpora (for example, `ishumilin/epstein-files-ocr-complete` on Hugging Face).
- Email archives, assistant correspondence, memos, Amazon receipts, rare-book invoices, and shipping manifests.

Steps:
1. Filter candidate documents containing book-related signals (ISBNs, publishers, authors, reading recommendations, invoices, manuscript attachments).
2. Extract structured book mentions with surrounding context and relationship type (`discussed`, `recommended`, `purchased`, `manuscript`, `gifted`, `quoted`).
3. Store raw candidate mentions in `data/processed/` with exact document IDs and page offsets.

## Stage 2: Interior and Bookshelf Vision (`src/vision/`)

Primary sources:
- DOJ-released images and estate interior photographs.

Steps:
1. **Scene triage**: Filter images containing bookshelves, desks, nightstands, or visible book covers/spines.
2. **Spine segmentation and quality gate**: Detect individual spines/covers and score sharpness and pixel width. Discard unreadable crops early to prevent VLM hallucination.
3. **Constrained extraction**: Run OCR/VLM on passing crops to extract raw text strings, then match strictly against bibliographic ground truth with a high confidence threshold.

## Stage 3: Bibliographic Normalization (`src/catalog/`)

Steps:
1. Resolve extracted titles and authors against Open Library and WorldCat APIs/dumps.
2. Canonicalize work IDs, editions (noting notable editions such as first editions or annotated copies), ISBNs, authors, publication years, and subject tags.
3. Deduplicate across text and vision pipelines.

## Stage 4: Cross-Modal Reconciliation

Steps:
1. Merge evidence records per canonical book.
2. Score evidence strength and classify signal type (physical possession vs. active reading/discussion).
3. Export the catalog to `data/catalog/`.
