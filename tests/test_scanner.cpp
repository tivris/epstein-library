#include "epstein_library/text.hpp"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"
#include <duckdb.hpp>
#pragma GCC diagnostic pop

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

int g_failures = 0;
int g_checks = 0;

void check(bool condition, std::string_view message) {
  ++g_checks;
  if (!condition) {
    ++g_failures;
    std::cerr << "FAIL: " << message << '\n';
  }
}

template <typename T>
void check_equal(const T& actual, const T& expected, std::string_view message) {
  ++g_checks;
  if (!(actual == expected)) {
    ++g_failures;
    std::cerr << "FAIL: " << message << " (expected " << expected << ", got " << actual << ')'
              << '\n';
  }
}

class TempDir {
 public:
  explicit TempDir(std::string_view name) {
    static std::atomic<unsigned long> counter{0};
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    path_ = std::filesystem::temp_directory_path() /
            ("el_scanner_test_" + std::string(name) + "_" + std::to_string(stamp) + "_" +
             std::to_string(counter.fetch_add(1)));
    std::error_code code;
    std::filesystem::remove_all(path_, code);
    std::filesystem::create_directories(path_, code);
    if (code) {
      std::cerr << "FAIL: cannot create temporary directory: " << code.message() << '\n';
      std::exit(2);
    }
  }

  ~TempDir() {
    std::error_code code;
    std::filesystem::remove_all(path_, code);
  }

  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;

  std::filesystem::path operator/(std::string_view child) const {
    return path_ / std::filesystem::path(std::string(child));
  }

  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

std::string sql_literal(const std::optional<std::string>& value) {
  if (!value.has_value()) {
    return "NULL";
  }
  std::string literal = "'";
  for (const char character : *value) {
    if (character == '\'') {
      literal.push_back('\'');
    }
    literal.push_back(character);
  }
  literal.push_back('\'');
  return literal;
}

using DocumentRow = std::pair<std::optional<std::string>, std::optional<std::string>>;

struct JsonlSummary {
  std::size_t lines = 0;
  std::size_t parsed = 0;
  std::size_t named = 0;
  std::set<std::string> document_ids;
  std::set<std::string> source_datasets;
  std::string first_error;
};

bool create_parquet(const std::filesystem::path& path,
                    const std::vector<DocumentRow>& rows,
                    std::string& error) {
  try {
    duckdb::DuckDB database(nullptr);
    duckdb::Connection connection(database);
    const auto created =
        connection.Query("CREATE TABLE documents (document_id VARCHAR, content VARCHAR)");
    if (created->HasError()) {
      error = created->GetError();
      return false;
    }
    if (!rows.empty()) {
      std::string insert = "INSERT INTO documents VALUES ";
      for (std::size_t index = 0; index < rows.size(); ++index) {
        if (index > 0) {
          insert += ", ";
        }
        insert += "(" + sql_literal(rows[index].first) + ", " + sql_literal(rows[index].second) + ")";
      }
      const auto inserted = connection.Query(insert);
      if (inserted->HasError()) {
        error = inserted->GetError();
        return false;
      }
    }
    const auto copied =
        connection.Query("COPY documents TO " + sql_literal(path.string()) + " (FORMAT PARQUET)");
    if (copied->HasError()) {
      error = copied->GetError();
      return false;
    }
  } catch (const std::exception& exception) {
    error = exception.what();
    return false;
  }
  return true;
}

bool create_parquet_from_query(const std::filesystem::path& path,
                               const std::string& select,
                               std::string& error) {
  try {
    duckdb::DuckDB database(nullptr);
    duckdb::Connection connection(database);
    const auto copied = connection.Query("COPY (" + select + ") TO " + sql_literal(path.string()) +
                                         " (FORMAT PARQUET)");
    if (copied->HasError()) {
      error = copied->GetError();
      return false;
    }
  } catch (const std::exception& exception) {
    error = exception.what();
    return false;
  }
  return true;
}

JsonlSummary inspect_jsonl(const std::filesystem::path& path) {
  JsonlSummary summary;
  std::ifstream stream(path, std::ios::binary);
  std::string line;
  while (std::getline(stream, line)) {
    if (line.empty()) {
      continue;
    }
    ++summary.lines;
    try {
      const auto value = nlohmann::json::parse(line);
      if (!value.is_object()) {
        if (summary.first_error.empty()) {
          summary.first_error = "line is valid json but not an object";
        }
        continue;
      }
      ++summary.parsed;
      if (value.contains("document_id") && value["document_id"].is_string()) {
        ++summary.named;
        summary.document_ids.insert(value["document_id"].get<std::string>());
      }
      if (value.contains("source_dataset") && value["source_dataset"].is_string()) {
        summary.source_datasets.insert(value["source_dataset"].get<std::string>());
      }
    } catch (const std::exception& exception) {
      if (summary.first_error.empty()) {
        summary.first_error = exception.what();
      }
    }
  }
  return summary;
}

std::string read_file(const std::filesystem::path& path) {
  std::ifstream stream(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(stream), std::istreambuf_iterator<char>());
}

std::vector<std::string> jsonl_titles(const std::filesystem::path& path) {
  std::vector<std::string> titles;
  std::ifstream stream(path, std::ios::binary);
  std::string line;
  while (std::getline(stream, line)) {
    if (line.empty()) {
      continue;
    }
    const auto value = nlohmann::json::parse(line, nullptr, false);
    if (value.is_discarded() || !value.is_object()) {
      continue;
    }
    if (value.contains("raw_title") && value["raw_title"].is_string()) {
      titles.push_back(value["raw_title"].get<std::string>());
    }
  }
  return titles;
}

std::vector<DocumentRow> signal_documents() {
  return {
      {"doc-001",
       "Thank you for the first edition of The Great Gatsby by F. Scott Fitzgerald, "
       "ISBN 978-0-7432-7356-5."},
      {"doc-002",
       "Invoice attached for The Essays of Montaigne, shipped to the residence last week."},
      {"doc-003", "Lunch moved to Thursday and the weather should stay mild."},
      {"doc-004", "The flight landed early and the car was already waiting outside."},
      {"doc-005", std::nullopt},
  };
}

void check_jsonl_matches(const std::filesystem::path& output,
                         const el::text::ScanStats& stats,
                         const std::set<std::string>& expected_ids) {
  check(std::filesystem::exists(output), "output jsonl file exists");
  const JsonlSummary summary = inspect_jsonl(output);
  check_equal(summary.lines, stats.mentions_extracted,
              "jsonl line count equals mentions_extracted");
  check_equal(summary.parsed, summary.lines, "every jsonl line parses as a json object");
  check(summary.first_error.empty(), "jsonl parsing reported no error: " + summary.first_error);
  if (summary.named > 0) {
    check_equal(summary.document_ids.size(), stats.documents_with_hits,
                "distinct jsonl document ids equal documents_with_hits");
    for (const auto& document_id : summary.document_ids) {
      check(expected_ids.count(document_id) == 1,
            "jsonl document id was present in the parquet input: " + document_id);
    }
  }
  if (!summary.source_datasets.empty()) {
    check_equal(summary.source_datasets.size(), std::size_t{1},
                "jsonl mentions share one source dataset");
    check_equal(*summary.source_datasets.begin(), std::string("tests/scanner"),
                "jsonl mentions carry the requested source dataset");
  }
}

void test_full_scan() {
  TempDir dir("full");
  const auto parquet = dir / "documents.parquet";
  std::string error;
  check(create_parquet(parquet, signal_documents(), error), "create full parquet: " + error);

  el::text::ScanOptions opts;
  opts.input_parquet = parquet.string();
  opts.output_path = dir.path() / "nested" / "deeper" / "mentions.jsonl";
  opts.source_dataset = "tests/scanner";
  opts.threads = 2;

  el::text::ScanStats stats;
  const int status = el::text::run_scan(opts, &stats);
  check(status == 0, "full scan returns 0");
  check_equal(stats.documents_scanned, std::size_t{4},
              "full scan counts four non-null documents");
  check_equal(stats.documents_with_hits, std::size_t{1},
              "full scan finds hits in exactly one document");
  check_equal(stats.mentions_extracted, std::size_t{2}, "full scan extracts exactly two mentions");
  check_jsonl_matches(opts.output_path, stats, {"doc-001", "doc-002", "doc-003", "doc-004"});

  const auto titles = jsonl_titles(opts.output_path);
  check(std::find(titles.begin(), titles.end(), "The Great Gatsby") != titles.end(),
        "full scan writes The Great Gatsby title");
}

void test_max_rows_limit() {
  TempDir dir("limit");
  const auto parquet = dir / "documents.parquet";
  std::string error;
  check(create_parquet(parquet, signal_documents(), error), "create limit parquet: " + error);

  el::text::ScanOptions opts;
  opts.input_parquet = parquet.string();
  opts.source_dataset = "tests/scanner";
  opts.threads = 1;

  opts.output_path = dir / "limited.jsonl";
  opts.max_rows = 2;
  el::text::ScanStats limited;
  check(el::text::run_scan(opts, &limited) == 0, "limited scan returns 0");
  check_equal(limited.documents_scanned, std::size_t{2}, "max_rows 2 scans two documents");
  check_jsonl_matches(opts.output_path, limited, {"doc-001", "doc-002", "doc-003", "doc-004"});

  opts.output_path = dir / "single.jsonl";
  opts.max_rows = 1;
  el::text::ScanStats single;
  check(el::text::run_scan(opts, &single) == 0, "single row scan returns 0");
  check_equal(single.documents_scanned, std::size_t{1}, "max_rows 1 scans one document");

  opts.output_path = dir / "unlimited.jsonl";
  opts.max_rows = 0;
  opts.threads = 0;
  el::text::ScanStats unlimited;
  check(el::text::run_scan(opts, &unlimited) == 0, "default options scan returns 0");
  check_equal(unlimited.documents_scanned, std::size_t{4},
              "max_rows 0 scans every non-null document");
  check_jsonl_matches(opts.output_path, unlimited, {"doc-001", "doc-002", "doc-003", "doc-004"});

  opts.output_path = dir / "ignored.jsonl";
  opts.max_rows = 2;
  check(el::text::run_scan(opts, nullptr) == 0, "scan succeeds without a stats sink");
}

void test_streams_multiple_chunks() {
  TempDir dir("chunks");
  const auto parquet = dir / "bulk.parquet";
  std::vector<DocumentRow> rows;
  std::set<std::string> expected_ids;
  rows.reserve(2500);
  for (int index = 0; index < 2500; ++index) {
    const std::string document_id = "bulk-" + std::to_string(index);
    expected_ids.insert(document_id);
    rows.push_back({document_id,
                    "Note number " + std::to_string(index) +
                        " about travel plans, the weather, and the schedule for next week."});
  }
  std::string error;
  check(create_parquet(parquet, rows, error), "create bulk parquet: " + error);

  el::text::ScanOptions opts;
  opts.input_parquet = parquet.string();
  opts.output_path = dir / "bulk.jsonl";
  opts.source_dataset = "tests/scanner";
  opts.threads = 3;

  el::text::ScanStats stats;
  check(el::text::run_scan(opts, &stats) == 0, "multi-chunk scan returns 0");
  check_equal(stats.documents_scanned, std::size_t{2500},
              "multi-chunk scan reads every document");
  check_jsonl_matches(opts.output_path, stats, expected_ids);
}

void test_glob_reads_multiple_files() {
  TempDir dir("glob");
  std::string error;
  check(create_parquet(dir / "part-a.parquet",
                       {{"doc-a1", "Invoice for The Old Man and the Sea by Ernest Hemingway."},
                        {"doc-a2", "Lunch moved to Thursday and the weather should stay mild."}},
                       error),
        "create first glob parquet: " + error);
  check(create_parquet(dir / "part-b.parquet",
                       {{"doc-b1", "Shipping manifest lists The Sound and the Fury."}}, error),
        "create second glob parquet: " + error);

  el::text::ScanOptions opts;
  opts.input_parquet = (dir / "part-*.parquet").string();
  opts.output_path = dir / "glob.jsonl";
  opts.source_dataset = "tests/scanner";
  opts.threads = 2;

  el::text::ScanStats stats;
  check(el::text::run_scan(opts, &stats) == 0, "glob scan returns 0");
  check_equal(stats.documents_scanned, std::size_t{3}, "glob scan reads every matching file");
  check_jsonl_matches(opts.output_path, stats, {"doc-a1", "doc-a2", "doc-b1"});
}

void test_null_identifiers_are_skipped() {
  TempDir dir("nulls");
  const auto parquet = dir / "nulls.parquet";
  std::string error;
  check(create_parquet(parquet,
                       {{std::nullopt, "A note about The Great Gatsby."},
                        {"doc-ok", "A note about Moby-Dick."}},
                       error),
        "create null-identifier parquet: " + error);

  el::text::ScanOptions opts;
  opts.input_parquet = parquet.string();
  opts.output_path = dir / "nulls.jsonl";
  opts.source_dataset = "tests/scanner";
  opts.threads = 2;

  el::text::ScanStats stats;
  check(el::text::run_scan(opts, &stats) == 0, "null identifier scan returns 0");
  check_equal(stats.documents_scanned, std::size_t{1},
              "rows without a document id are not scanned");
  check_jsonl_matches(opts.output_path, stats, {"doc-ok"});
}

void test_missing_input() {
  TempDir dir("missing");
  el::text::ScanOptions opts;
  opts.input_parquet = (dir / "absent.parquet").string();
  opts.output_path = dir / "mentions.jsonl";

  el::text::ScanStats stats;
  stats.documents_scanned = 42;
  const int status = el::text::run_scan(opts, &stats);
  check(status != 0, "missing parquet returns a non-zero status");
  check_equal(stats.documents_scanned, std::size_t{0}, "missing parquet resets the stats");
  check_equal(stats.mentions_extracted, std::size_t{0}, "missing parquet extracts no mentions");
  check(!std::filesystem::exists(opts.output_path),
        "missing parquet does not create an output file");
}

void test_output_open_failure() {
  TempDir dir("output");
  const auto parquet = dir / "documents.parquet";
  std::string error;
  check(create_parquet(parquet, {{"doc-001", "Plain text without any book signal."}}, error),
        "create output parquet: " + error);

  const auto blocker = dir / "blocker";
  {
    std::ofstream stream(blocker, std::ios::binary);
    stream << "not a directory";
  }
  check(std::filesystem::is_regular_file(blocker), "blocking file was created");

  el::text::ScanOptions opts;
  opts.input_parquet = parquet.string();
  opts.output_path = blocker / "nested" / "mentions.jsonl";
  check(el::text::run_scan(opts, nullptr) != 0,
        "unusable output directory returns a non-zero status");

  const auto directory_output = dir / "existing-directory";
  std::filesystem::create_directories(directory_output);
  opts.output_path = directory_output;
  check(el::text::run_scan(opts, nullptr) != 0,
        "directory output path returns a non-zero status");
}

void test_empty_parquet() {
  TempDir dir("empty");
  const auto parquet = dir / "empty.parquet";
  std::string error;
  check(create_parquet(parquet, {}, error), "create empty parquet: " + error);

  el::text::ScanOptions opts;
  opts.input_parquet = parquet.string();
  opts.output_path = dir / "mentions.jsonl";
  opts.threads = 2;

  el::text::ScanStats stats;
  check(el::text::run_scan(opts, &stats) == 0, "empty parquet scan returns 0");
  check_equal(stats.documents_scanned, std::size_t{0}, "empty parquet scans no documents");
  check_equal(stats.documents_with_hits, std::size_t{0}, "empty parquet has no hits");
  check_equal(stats.mentions_extracted, std::size_t{0}, "empty parquet extracts no mentions");
  check(std::filesystem::exists(opts.output_path), "empty parquet still creates the output file");
  check_equal(read_file(opts.output_path).size(), std::size_t{0},
              "empty parquet produces an empty output file");
}

void test_missing_content_column() {
  TempDir dir("schema");
  const auto parquet = dir / "wrong-schema.parquet";
  std::string error;
  check(create_parquet_from_query(parquet, "SELECT 'doc-001' AS document_id, 'body' AS body",
                                  error),
        "create wrong-schema parquet: " + error);

  el::text::ScanOptions opts;
  opts.input_parquet = parquet.string();
  opts.output_path = dir / "mentions.jsonl";
  el::text::ScanStats stats;
  const int status = el::text::run_scan(opts, &stats);
  check(status != 0, "missing content column returns a non-zero status");
  check_equal(stats.documents_scanned, std::size_t{0},
              "missing content column scans no documents");
  check(!std::filesystem::exists(opts.output_path),
        "failed query leaves no output file at the final path");
  check(!std::filesystem::exists(opts.output_path.string() + ".tmp"),
        "failed query leaves no temporary output file");
}

void test_threads_produce_identical_output() {
  TempDir dir("threads");
  const auto parquet = dir / "documents.parquet";
  std::string error;
  check(create_parquet(parquet, signal_documents(), error), "create thread parquet: " + error);

  el::text::ScanOptions single;
  single.input_parquet = parquet.string();
  single.source_dataset = "tests/scanner";
  single.output_path = dir / "single.jsonl";
  single.threads = 1;

  el::text::ScanOptions parallel = single;
  parallel.output_path = dir / "parallel.jsonl";
  parallel.threads = 4;

  el::text::ScanStats single_stats;
  el::text::ScanStats parallel_stats;
  check(el::text::run_scan(single, &single_stats) == 0, "single-threaded scan returns 0");
  check(el::text::run_scan(parallel, &parallel_stats) == 0, "multi-threaded scan returns 0");
  check_equal(parallel_stats.documents_scanned, single_stats.documents_scanned,
              "thread counts scan the same documents");
  check_equal(parallel_stats.mentions_extracted, single_stats.mentions_extracted,
              "thread counts extract the same mentions");
  check_equal(read_file(parallel.output_path), read_file(single.output_path),
              "thread counts produce byte-identical jsonl");
}

void test_automatic_thread_count_matches_single_thread() {
  TempDir dir("auto-threads");
  const auto parquet = dir / "documents.parquet";
  std::string error;
  check(create_parquet(parquet, signal_documents(), error),
        "create automatic-thread parquet: " + error);

  el::text::ScanOptions automatic;
  automatic.input_parquet = parquet.string();
  automatic.source_dataset = "tests/scanner";
  automatic.output_path = dir / "automatic.jsonl";
  automatic.threads = 0;

  el::text::ScanOptions single = automatic;
  single.output_path = dir / "single.jsonl";
  single.threads = 1;

  el::text::ScanStats automatic_stats;
  el::text::ScanStats single_stats;
  check(el::text::run_scan(automatic, &automatic_stats) == 0, "automatic thread scan returns 0");
  check(el::text::run_scan(single, &single_stats) == 0, "single thread scan returns 0");
  check_equal(automatic_stats.documents_scanned, std::size_t{4},
              "automatic thread scan reads every document");
  check_equal(automatic_stats.mentions_extracted, std::size_t{2},
              "automatic thread scan extracts exactly two mentions");
  check_equal(automatic_stats.mentions_extracted, single_stats.mentions_extracted,
              "automatic and single thread scans extract the same mentions");
  check_equal(read_file(automatic.output_path), read_file(single.output_path),
              "automatic thread scan produces byte-identical jsonl");
  check_jsonl_matches(automatic.output_path, automatic_stats,
                      {"doc-001", "doc-002", "doc-003", "doc-004"});
  check(!std::filesystem::exists(automatic.output_path.string() + ".tmp"),
        "successful scan leaves no temporary output file");
}

void test_path_with_single_quote() {
  TempDir dir("quote");
  const auto parquet = dir / "odd'name.parquet";
  std::string error;
  check(create_parquet(parquet, {{"doc'007", "A first edition of Moby-Dick by Herman Melville."}},
                       error),
        "create quoted-path parquet: " + error);

  el::text::ScanOptions opts;
  opts.input_parquet = parquet.string();
  opts.output_path = dir / "quoted'output.jsonl";
  opts.source_dataset = "tests/scanner";
  opts.threads = 1;

  el::text::ScanStats stats;
  check(el::text::run_scan(opts, &stats) == 0, "apostrophe in path scans successfully");
  check_equal(stats.documents_scanned, std::size_t{1}, "apostrophe path scans one document");
  check_jsonl_matches(opts.output_path, stats, {"doc'007"});
}

}

int main() {
  test_full_scan();
  test_max_rows_limit();
  test_streams_multiple_chunks();
  test_glob_reads_multiple_files();
  test_null_identifiers_are_skipped();
  test_missing_input();
  test_output_open_failure();
  test_empty_parquet();
  test_missing_content_column();
  test_threads_produce_identical_output();
  test_automatic_thread_count_matches_single_thread();
  test_path_with_single_quote();

  if (g_failures != 0) {
    std::cerr << g_failures << " of " << g_checks << " checks failed" << '\n';
    return 1;
  }
  std::cout << "all " << g_checks << " checks passed" << '\n';
  return 0;
}
