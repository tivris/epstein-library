#pragma once

#include "epstein_library/openlibrary.hpp"

#include <cstddef>
#include <filesystem>

namespace el::catalog {

struct ReconcileOptions {
  std::filesystem::path mentions_jsonl;
  std::filesystem::path output_catalog_json;
  OpenLibraryConfig openlibrary;
  double min_confidence = 0.4;
};

struct ReconcileStats {
  std::size_t mentions_loaded = 0;
  std::size_t mentions_kept = 0;
  std::size_t books_emitted = 0;
  std::size_t openlibrary_resolved = 0;
};

int run_reconcile(const ReconcileOptions& opts, ReconcileStats* stats_out = nullptr);

}
