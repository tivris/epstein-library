#include "epstein_library/text.hpp"

#include "epstein_library/heuristics.hpp"
#include "epstein_library/jsonl.hpp"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <duckdb.hpp>
#pragma GCC diagnostic pop

#include <algorithm>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace el::text {
namespace {

constexpr std::size_t kFlushInterval = 1000;
constexpr int kInputFailure = 1;
constexpr int kQueryFailure = 2;
constexpr int kOutputFailure = 3;
constexpr int kScanFailure = 4;

bool is_remote_path(std::string_view path) {
  return path.starts_with("http://") || path.starts_with("https://");
}

bool is_glob_pattern(std::string_view path) {
  return path.find_first_of("*?[") != std::string_view::npos;
}

std::string escape_sql_literal(std::string_view value) {
  std::string escaped;
  escaped.reserve(value.size() + 2);
  for (const char character : value) {
    if (character == '\'') {
      escaped.push_back('\'');
    }
    escaped.push_back(character);
  }
  return escaped;
}

std::string sql_string(std::string_view value) {
  return "'" + escape_sql_literal(value) + "'";
}

struct ScanRow {
  std::string document_id;
  std::string content;
};

bool execute(duckdb::Connection& connection, const std::string& sql, std::string& error) {
  const auto result = connection.Query(sql);
  if (!result) {
    error = "query produced no result";
    return false;
  }
  if (result->HasError()) {
    error = result->GetError();
    return false;
  }
  return true;
}

std::vector<ScanRow> collect_rows(const duckdb::DataChunk& chunk) {
  std::vector<ScanRow> rows;
  rows.reserve(static_cast<std::size_t>(chunk.size()));
  for (duckdb::idx_t index = 0; index < chunk.size(); ++index) {
    const auto document_id = chunk.GetValue(0, index);
    const auto content = chunk.GetValue(1, index);
    if (document_id.IsNull() || content.IsNull()) {
      continue;
    }
    rows.push_back({document_id.ToString(), content.ToString()});
  }
  return rows;
}

std::vector<std::vector<RawMention>> scan_rows(const BookSignalScanner& scanner,
                                               const ScanOptions& opts,
                                               const std::vector<ScanRow>& rows,
                                               std::size_t threads) {
  std::vector<std::vector<RawMention>> mentions(rows.size());
  const unsigned int hardware = std::thread::hardware_concurrency();
  const std::size_t limit = hardware == 0 ? 1 : hardware;
  const std::size_t requested = threads == 0 ? limit : threads;
  if (requested <= 1 || rows.size() <= 1) {
    for (std::size_t index = 0; index < rows.size(); ++index) {
      mentions[index] =
          scanner.scan_document(opts.source_dataset, rows[index].document_id, rows[index].content);
    }
    return mentions;
  }
  const std::size_t worker_count = std::min({requested, rows.size(), limit});
  std::exception_ptr failure;
  std::mutex failure_mutex;
  std::vector<std::thread> workers;
  workers.reserve(worker_count);
  try {
    for (std::size_t worker = 0; worker < worker_count; ++worker) {
      workers.emplace_back([&scanner, &opts, &rows, &mentions, &failure, &failure_mutex, worker,
                            worker_count] {
        try {
          for (std::size_t index = worker; index < rows.size(); index += worker_count) {
            mentions[index] = scanner.scan_document(opts.source_dataset, rows[index].document_id,
                                                    rows[index].content);
          }
        } catch (...) {
          const std::lock_guard<std::mutex> lock(failure_mutex);
          if (!failure) {
            failure = std::current_exception();
          }
        }
      });
    }
  } catch (...) {
    for (auto& worker : workers) {
      worker.join();
    }
    throw;
  }
  for (auto& worker : workers) {
    worker.join();
  }
  if (failure) {
    std::rethrow_exception(failure);
  }
  return mentions;
}

class MentionWriter {
 public:
  explicit MentionWriter(std::filesystem::path path)
      : path_(std::move(path)), temp_path_(path_.string() + ".tmp") {}

  bool open(std::string& error) {
    const auto parent = path_.parent_path();
    if (!parent.empty()) {
      std::error_code code;
      std::filesystem::create_directories(parent, code);
      if (code) {
        error = "cannot create output directory " + parent.string() + ": " + code.message();
        return false;
      }
    }
    stream_.open(temp_path_, std::ios::binary | std::ios::trunc);
    if (!stream_.is_open()) {
      error = "cannot open output file " + temp_path_.string();
      return false;
    }
    return true;
  }

  bool write(const std::vector<RawMention>& mentions, std::string& error) {
    for (const auto& mention : mentions) {
      std::string line = el::jsonl::serialize_mention(mention);
      if (line.empty() || line.back() != '\n') {
        line.push_back('\n');
      }
      stream_.write(line.data(), static_cast<std::streamsize>(line.size()));
      if (!stream_) {
        error = "cannot write output file " + temp_path_.string();
        return false;
      }
      ++written_;
      if (written_ % kFlushInterval == 0 && !flush(error)) {
        return false;
      }
    }
    return true;
  }

  bool flush(std::string& error) {
    stream_.flush();
    if (!stream_) {
      error = "cannot flush output file " + temp_path_.string();
      return false;
    }
    return true;
  }

  bool commit(std::string& error) {
    if (!close(error)) {
      return false;
    }
    std::error_code code;
    std::filesystem::rename(temp_path_, path_, code);
    if (code) {
      error = "cannot replace output file " + path_.string() + ": " + code.message();
      return false;
    }
    return true;
  }

  void discard() {
    stream_.close();
    std::error_code code;
    std::filesystem::remove(temp_path_, code);
  }

 private:
  bool close(std::string& error) {
    stream_.flush();
    stream_.close();
    if (!stream_.good()) {
      error = "cannot close output file " + temp_path_.string();
      return false;
    }
    return true;
  }

  std::filesystem::path path_;
  std::filesystem::path temp_path_;
  std::ofstream stream_;
  std::size_t written_ = 0;
};

int stream_documents(duckdb::Connection& connection,
                     const ScanOptions& opts,
                     const BookSignalScanner& scanner,
                     MentionWriter& writer,
                     ScanStats& stats) {
  std::string sql =
      "SELECT CAST(d.document_id AS VARCHAR) AS document_id, "
      "CAST(d.content AS VARCHAR) AS content FROM read_parquet(" +
      sql_string(opts.input_parquet) + ") AS d";
  if (opts.max_rows > 0) {
    sql += " LIMIT " + std::to_string(opts.max_rows);
  }

  auto pending = connection.Submit(sql);
  if (!pending) {
    std::cerr << "run_scan: DuckDB returned no result handle\n";
    return kQueryFailure;
  }
  if (pending->HasError()) {
    std::cerr << "run_scan: query failed: " << pending->GetError() << '\n';
    return kQueryFailure;
  }

  duckdb::QueryResultStream<duckdb::ChunkFormat> stream(std::move(pending));
  std::string error;
  while (auto chunk = stream.Fetch()) {
    if (chunk->ColumnCount() < 2) {
      std::cerr << "run_scan: query returned " << chunk->ColumnCount()
                << " columns, expected document_id and content\n";
      return kQueryFailure;
    }
    const auto rows = collect_rows(*chunk);
    const auto found = scan_rows(scanner, opts, rows, opts.threads);
    for (std::size_t index = 0; index < rows.size(); ++index) {
      ++stats.documents_scanned;
      if (!found[index].empty()) {
        ++stats.documents_with_hits;
      }
      stats.mentions_extracted += found[index].size();
      if (!writer.write(found[index], error)) {
        std::cerr << "run_scan: " << error << '\n';
        return kOutputFailure;
      }
    }
    if (!writer.flush(error)) {
      std::cerr << "run_scan: " << error << '\n';
      return kOutputFailure;
    }
  }
  if (stream.HasError()) {
    std::cerr << "run_scan: query failed: " << stream.GetError() << '\n';
    return kQueryFailure;
  }
  return 0;
}

}

int run_scan(const ScanOptions& opts, ScanStats* stats_out) {
  if (stats_out) {
    *stats_out = ScanStats{};
  }
  if (opts.input_parquet.empty()) {
    std::cerr << "run_scan: input parquet path is empty\n";
    return kInputFailure;
  }
  if (!is_remote_path(opts.input_parquet) && !is_glob_pattern(opts.input_parquet)) {
    std::error_code code;
    const bool exists = std::filesystem::exists(opts.input_parquet, code);
    if (code || !exists) {
      std::cerr << "run_scan: input parquet not found: " << opts.input_parquet << '\n';
      return kInputFailure;
    }
  }

  MentionWriter writer(opts.output_path);
  std::string error;
  if (!writer.open(error)) {
    std::cerr << "run_scan: " << error << '\n';
    return kOutputFailure;
  }

  ScanStats stats;
  int status = 0;
  try {
    duckdb::DuckDB database(nullptr);
    duckdb::Connection connection(database);
    if (opts.threads > 0 &&
        !execute(connection, "PRAGMA threads=" + std::to_string(opts.threads), error)) {
      std::cerr << "run_scan: cannot configure threads: " << error << '\n';
      status = kQueryFailure;
    }
    if (status == 0 && is_remote_path(opts.input_parquet) &&
        !execute(connection, "INSTALL httpfs; LOAD httpfs;", error)) {
      std::cerr << "run_scan: cannot load httpfs: " << error << '\n';
      status = kQueryFailure;
    }
    if (status == 0) {
      const BookSignalScanner scanner;
      status = stream_documents(connection, opts, scanner, writer, stats);
    }
  } catch (const std::exception& exception) {
    std::cerr << "run_scan: " << exception.what() << '\n';
    status = kScanFailure;
  } catch (...) {
    std::cerr << "run_scan: unknown failure while scanning\n";
    status = kScanFailure;
  }

  if (!writer.flush(error) && status == 0) {
    std::cerr << "run_scan: " << error << '\n';
    status = kOutputFailure;
  }
  if (status == 0 && !writer.commit(error)) {
    std::cerr << "run_scan: " << error << '\n';
    status = kOutputFailure;
  }
  if (status != 0) {
    writer.discard();
    return status;
  }
  if (stats_out) {
    *stats_out = stats;
  }
  return status;
}

}
