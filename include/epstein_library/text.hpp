#pragma once

#include <cstddef>
#include <filesystem>
#include <string>

namespace el::text {

struct ScanOptions {
  std::string input_parquet;
  std::filesystem::path output_path;
  std::string source_dataset = "ishumilin/epstein-files-ocr-complete";
  std::size_t max_rows = 0;
  std::size_t threads = 0;
};

struct ScanStats {
  std::size_t documents_scanned = 0;
  std::size_t documents_with_hits = 0;
  std::size_t mentions_extracted = 0;
};

int run_scan(const ScanOptions& opts, ScanStats* stats_out = nullptr);

}
