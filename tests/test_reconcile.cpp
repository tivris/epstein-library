#include "epstein_library/catalog.hpp"
#include "epstein_library/jsonl.hpp"
#include "epstein_library/types.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void expect(bool condition, std::string_view label) {
  ++g_checks;
  if (condition) return;
  ++g_failures;
  std::cerr << "FAIL: " << label << "\n";
}

template <typename T>
void expect_equal(const T& actual, const T& expected, std::string_view label) {
  ++g_checks;
  if (actual == expected) return;
  ++g_failures;
  std::cerr << "FAIL: " << label << " (expected " << expected << ", got " << actual << ")\n";
}

void expect_close(double actual, double expected, std::string_view label) {
  ++g_checks;
  if (std::abs(actual - expected) < 1e-6) return;
  ++g_failures;
  std::cerr << "FAIL: " << label << " (expected " << expected << ", got " << actual << ")\n";
}

class TempWorkspace {
 public:
  TempWorkspace() {
    static int counter = 0;
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    root_ = std::filesystem::temp_directory_path() /
            ("el-reconcile-" + std::to_string(stamp) + '-' + std::to_string(counter++));
    std::error_code error;
    std::filesystem::create_directories(root_, error);
  }

  ~TempWorkspace() {
    std::error_code error;
    std::filesystem::remove_all(root_, error);
  }

  TempWorkspace(const TempWorkspace&) = delete;
  TempWorkspace& operator=(const TempWorkspace&) = delete;

  const std::filesystem::path& root() const { return root_; }
  std::filesystem::path file(std::string_view name) const { return root_ / std::string(name); }

 private:
  std::filesystem::path root_;
};

el::RawMention make_mention(std::string dataset, std::string document, el::Relation relation,
                            std::optional<std::string> title, std::optional<std::string> author,
                            std::optional<std::string> isbn13, std::string excerpt, double confidence) {
  el::RawMention mention;
  mention.source_dataset = std::move(dataset);
  mention.document_id = std::move(document);
  mention.relation = relation;
  mention.raw_title = std::move(title);
  mention.raw_author = std::move(author);
  mention.isbn13 = std::move(isbn13);
  mention.excerpt = std::move(excerpt);
  mention.confidence = confidence;
  return mention;
}

el::RawMention make_isbn10_mention(std::string dataset, std::string document, el::Relation relation,
                                   std::optional<std::string> title, std::optional<std::string> isbn10,
                                   std::optional<std::string> isbn13, std::string excerpt, double confidence) {
  el::RawMention mention;
  mention.source_dataset = std::move(dataset);
  mention.document_id = std::move(document);
  mention.relation = relation;
  mention.raw_title = std::move(title);
  mention.isbn10 = std::move(isbn10);
  mention.isbn13 = std::move(isbn13);
  mention.excerpt = std::move(excerpt);
  mention.confidence = confidence;
  return mention;
}

bool jsonl_round_trip_ready(const std::filesystem::path& directory) {
  const std::filesystem::path probe = directory / "jsonl-probe.jsonl";
  const el::RawMention sample =
      make_mention("probe-dataset", "probe-document", el::Relation::Memo, "Probe Title",
                   std::optional<std::string>("Probe Author"), std::optional<std::string>("9780306406157"),
                   "probe excerpt", 0.5);
  if (!el::jsonl::write_mentions_jsonl(probe, {sample})) return false;
  const std::vector<el::RawMention> loaded = el::jsonl::read_mentions_jsonl(probe);
  if (loaded.size() != 1) return false;
  const el::RawMention& restored = loaded.front();
  return restored.source_dataset == sample.source_dataset && restored.document_id == sample.document_id &&
         restored.relation == sample.relation && restored.raw_title == sample.raw_title &&
         restored.raw_author == sample.raw_author && restored.isbn13 == sample.isbn13 &&
         restored.excerpt == sample.excerpt && std::abs(restored.confidence - sample.confidence) < 1e-9;
}

bool has_temporary_file(const std::filesystem::path& directory) {
  std::error_code error;
  for (std::filesystem::directory_iterator entry(directory, error), end; !error && entry != end;
       entry.increment(error)) {
    if (entry->path().filename().string().find(".tmp") != std::string::npos) return true;
  }
  return false;
}

void test_missing_input_reports_failure(const TempWorkspace& workspace) {
  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = workspace.file("absent-mentions.jsonl");
  options.output_catalog_json = workspace.file("catalog-absent.json");
  options.openlibrary.offline = true;

  el::catalog::ReconcileStats stats;
  stats.mentions_loaded = 7;
  stats.books_emitted = 7;
  const int status = el::catalog::run_reconcile(options, &stats);

  expect(status != 0, "missing mentions file returns non-zero");
  expect_equal(stats.mentions_loaded, std::size_t{0}, "missing mentions file zeroes mentions_loaded");
  expect_equal(stats.mentions_kept, std::size_t{0}, "missing mentions file zeroes mentions_kept");
  expect_equal(stats.books_emitted, std::size_t{0}, "missing mentions file zeroes books_emitted");
  expect(!std::filesystem::exists(options.output_catalog_json), "missing mentions file writes no catalog");
}

void test_directory_input_reports_failure(const TempWorkspace& workspace) {
  const std::filesystem::path input = workspace.file("mentions-directory");
  std::error_code error;
  std::filesystem::create_directories(input, error);

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = input;
  options.output_catalog_json = workspace.file("catalog-directory.json");
  options.openlibrary.offline = true;

  const int status = el::catalog::run_reconcile(options);
  expect(status != 0, "directory as mentions input returns non-zero");
  expect(!std::filesystem::exists(options.output_catalog_json), "directory as mentions input writes no catalog");
}

void test_unwritable_catalog_reports_failure(const TempWorkspace& workspace) {
  const std::filesystem::path input = workspace.file("mentions-for-unwritable.jsonl");
  {
    std::ofstream stream(input);
    stream << "";
  }
  const std::filesystem::path blocker = workspace.file("blocker");
  {
    std::ofstream stream(blocker);
    stream << "not a directory";
  }

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = input;
  options.output_catalog_json = blocker / "catalog.json";
  options.openlibrary.offline = true;

  el::catalog::ReconcileStats stats;
  const int status = el::catalog::run_reconcile(options, &stats);
  expect(status != 0, "catalog path below a regular file returns non-zero");
  expect(!std::filesystem::exists(options.output_catalog_json), "unwritable catalog path creates no file");
  expect(!has_temporary_file(workspace.root()), "unwritable catalog path leaves no temporary file");
}

void test_invalid_min_confidence_is_rejected(const TempWorkspace& workspace) {
  const std::filesystem::path input = workspace.file("mentions-invalid-threshold.jsonl");
  const std::vector<el::RawMention> mentions{
      make_mention("memos", "memo-threshold", el::Relation::Memo, "Threshold Book", std::nullopt, std::nullopt,
                   "threshold fixture", 0.5),
  };
  expect(el::jsonl::write_mentions_jsonl(input, mentions), "invalid threshold fixture is written");

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = input;
  options.output_catalog_json = workspace.file("catalog-invalid-threshold.json");
  options.openlibrary.offline = true;

  const double invalid_thresholds[] = {-0.1, 1.5, std::numeric_limits<double>::quiet_NaN()};
  for (const double threshold : invalid_thresholds) {
    options.min_confidence = threshold;
    el::catalog::ReconcileStats stats;
    stats.mentions_loaded = 3;
    expect(el::catalog::run_reconcile(options, &stats) != 0, "out-of-range min confidence is rejected");
    expect_equal(stats.mentions_loaded, std::size_t{0}, "rejected min confidence zeroes mentions_loaded");
    expect(!std::filesystem::exists(options.output_catalog_json), "rejected min confidence writes no catalog");
  }
}

void test_catalog_write_replaces_existing_file(const TempWorkspace& workspace) {
  const std::filesystem::path first_input = workspace.file("mentions-replace-first.jsonl");
  const std::filesystem::path second_input = workspace.file("mentions-replace-second.jsonl");
  const std::filesystem::path output = workspace.file("catalog-replaced.json");
  expect(el::jsonl::write_mentions_jsonl(
             first_input,
             {make_mention("memos", "memo-replace-1", el::Relation::Memo, "First Catalog", std::nullopt,
                           std::nullopt, "first", 0.6)}),
         "first replacement fixture is written");
  expect(el::jsonl::write_mentions_jsonl(
             second_input,
             {make_mention("memos", "memo-replace-2", el::Relation::Memo, "Second Catalog", std::nullopt,
                           std::nullopt, "second", 0.6)}),
         "second replacement fixture is written");

  el::catalog::ReconcileOptions options;
  options.output_catalog_json = output;
  options.openlibrary.offline = true;

  options.mentions_jsonl = first_input;
  expect_equal(el::catalog::run_reconcile(options), 0, "first catalog write succeeds");
  options.mentions_jsonl = second_input;
  expect_equal(el::catalog::run_reconcile(options), 0, "second catalog write succeeds");

  const std::vector<el::BookRecord> records = el::jsonl::read_catalog_json(output);
  expect_equal(records.size(), std::size_t{1}, "replaced catalog holds one book");
  if (records.size() < 1) return;
  expect_equal(records[0].title, std::string("Second Catalog"), "catalog write replaces the previous contents");
  expect(!has_temporary_file(workspace.root()), "successful catalog write leaves no temporary file");
}

void test_failed_catalog_write_keeps_target_and_cleans_up(const TempWorkspace& workspace) {
  const std::filesystem::path input = workspace.file("mentions-atomic-failure.jsonl");
  expect(el::jsonl::write_mentions_jsonl(
             input,
             {make_mention("memos", "memo-atomic", el::Relation::Memo, "Atomic Book", std::nullopt, std::nullopt,
                           "atomic", 0.6)}),
         "atomic failure fixture is written");

  const std::filesystem::path output = workspace.file("catalog-atomic.json");
  std::error_code error;
  std::filesystem::create_directories(output, error);
  {
    std::ofstream marker(output / "marker.txt");
    marker << "keep";
  }

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = input;
  options.output_catalog_json = output;
  options.openlibrary.offline = true;

  expect(el::catalog::run_reconcile(options) != 0, "catalog path that is a directory returns non-zero");
  expect(std::filesystem::is_directory(output), "failed catalog write keeps the existing target");
  expect(std::filesystem::exists(output / "marker.txt"), "failed catalog write keeps the existing contents");
  expect(!has_temporary_file(workspace.root()), "failed catalog write removes its temporary file");
}

void test_empty_mentions_writes_empty_catalog(const TempWorkspace& workspace) {
  const std::filesystem::path input = workspace.file("mentions-empty.jsonl");
  {
    std::ofstream stream(input);
    stream << "";
  }

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = input;
  options.output_catalog_json = workspace.file("catalog-empty.json");
  options.openlibrary.offline = true;

  el::catalog::ReconcileStats stats;
  const int status = el::catalog::run_reconcile(options, &stats);
  expect_equal(status, 0, "empty mentions file succeeds");
  expect_equal(stats.mentions_loaded, std::size_t{0}, "empty mentions file loads nothing");
  expect_equal(stats.mentions_kept, std::size_t{0}, "empty mentions file keeps nothing");
  expect_equal(stats.books_emitted, std::size_t{0}, "empty mentions file emits no books");
  expect(std::filesystem::exists(options.output_catalog_json), "empty mentions file still writes a catalog");
  expect(el::jsonl::read_catalog_json(options.output_catalog_json).empty(), "empty catalog reads back empty");
}

void test_grouping_and_signals(const TempWorkspace& workspace) {
  const std::filesystem::path input = workspace.file("mentions-grouped.jsonl");
  const std::vector<el::RawMention> mentions{
      make_mention("amazon-orders-2020", "amz-1001", el::Relation::AmazonOrder, "The Great Gatsby",
                   "F. Scott Fitzgerald", std::optional<std::string>("9780743273565"),
                   "The Great Gatsby (Scribner paperback)", 0.92),
      make_mention("epstein-emails", "email-2011-03-14", el::Relation::EmailRecommendation, "the great gatsby",
                   "F. Scott Fitzgerald", std::optional<std::string>("9780743273565"),
                   "you have to read The Great Gatsby", 0.71),
      make_mention("memos", "memo-2014-07", el::Relation::Memo, "The Master and Margarita", "Mikhail Bulgakov",
                   std::nullopt, "quoted from The Master and Margarita", 0.66),
      make_mention("memos", "memo-2016-02", el::Relation::Memo, "A Moveable Feast", "Ernest Hemingway", std::nullopt,
                   "A Moveable Feast was on the shelf", 0.58),
      make_mention("epstein-emails", "email-2017-11", el::Relation::EmailMention, "Gatsby reading list",
                   std::nullopt, std::optional<std::string>("9780743273565"), "barely a book mention", 0.15),
  };
  expect(el::jsonl::write_mentions_jsonl(input, mentions), "grouping fixture is written");

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = input;
  options.output_catalog_json = workspace.file("catalog-grouped.json");
  options.openlibrary.offline = true;

  el::catalog::ReconcileStats stats;
  const int status = el::catalog::run_reconcile(options, &stats);
  expect_equal(status, 0, "grouping run succeeds");
  expect_equal(stats.mentions_loaded, std::size_t{5}, "all mentions are loaded");
  expect_equal(stats.mentions_kept, std::size_t{4}, "low-confidence mention is dropped before grouping");
  expect_equal(stats.books_emitted, std::size_t{3}, "three books are emitted");
  expect_equal(stats.openlibrary_resolved, std::size_t{0}, "offline run resolves no OpenLibrary work");
  expect(std::filesystem::exists(options.output_catalog_json), "grouping run writes the catalog");

  const std::vector<el::BookRecord> records = el::jsonl::read_catalog_json(options.output_catalog_json);
  expect_equal(records.size(), std::size_t{3}, "catalog reads back three books");
  if (records.size() < 3) return;

  const el::BookRecord& gatsby = records[0];
  expect_equal(gatsby.title, std::string("The Great Gatsby"), "isbn group keeps the first observed title");
  expect(gatsby.identifiers.isbn13.has_value() && *gatsby.identifiers.isbn13 == "9780743273565",
         "isbn group keeps the isbn13");
  expect_equal(gatsby.evidence.size(), std::size_t{2}, "isbn group merges both high-confidence mentions");
  expect_equal(gatsby.authors.size(), std::size_t{1}, "repeated author is stored once");

  expect(gatsby.evidence[0].relation == el::Relation::AmazonOrder, "first evidence keeps its relation");
  expect(gatsby.evidence[0].modality == el::Modality::Text, "text mentions produce text evidence");
  expect_equal(gatsby.evidence[0].source_dataset, std::string("amazon-orders-2020"),
               "evidence keeps the source dataset");
  expect_equal(gatsby.evidence[0].source_ref, std::string("amz-1001"), "document id becomes the source ref");
  expect(gatsby.evidence[0].excerpt.has_value() &&
             *gatsby.evidence[0].excerpt == "The Great Gatsby (Scribner paperback)",
         "evidence keeps the excerpt");
  expect_close(gatsby.evidence[0].confidence, 0.92, "evidence keeps its confidence");

  expect(gatsby.evidence[1].relation == el::Relation::EmailRecommendation, "second evidence keeps its relation");
  expect_equal(gatsby.evidence[1].source_ref, std::string("email-2011-03-14"), "second source ref is the email id");
  expect_close(gatsby.evidence[1].confidence, 0.71, "second evidence keeps its confidence");

  expect(gatsby.signal_summary.acquisition, "amazon order sets acquisition");
  expect(gatsby.signal_summary.engagement, "email recommendation sets engagement");
  expect(!gatsby.signal_summary.possession, "without a shelf photo possession stays false");

  expect_equal(records[1].title, std::string("A Moveable Feast"), "equal evidence counts sort by title");
  expect_equal(records[2].title, std::string("The Master and Margarita"), "remaining book sorts last");
  expect(records[1].evidence.size() == 1 && records[2].evidence.size() == 1, "memo books keep one evidence each");
  expect(records[1].signal_summary.engagement, "memo sets engagement");
  expect(!records[1].signal_summary.acquisition, "memo does not set acquisition");
  expect(!records[1].signal_summary.possession, "memo does not set possession");

  expect(records[0].id != records[1].id, "book ids are distinct");
  expect(!records[0].id.empty() && !records[2].id.empty(), "book ids are populated");
}

void test_relation_matrix_sets_signal_flags(const TempWorkspace& workspace) {
  struct Case {
    el::Relation relation;
    bool possession;
    bool acquisition;
    bool engagement;
  };
  const Case cases[] = {
      {el::Relation::ShelfPhoto, true, false, false},
      {el::Relation::AmazonOrder, false, true, false},
      {el::Relation::RareBookInvoice, false, true, false},
      {el::Relation::ShippingManifest, false, true, false},
      {el::Relation::EmailMention, false, false, true},
      {el::Relation::EmailRecommendation, false, false, true},
      {el::Relation::Memo, false, false, true},
      {el::Relation::Manuscript, false, false, true},
      {el::Relation::Other, false, false, false},
  };

  std::vector<el::RawMention> mentions;
  for (std::size_t index = 0; index < std::size(cases); ++index) {
    mentions.push_back(make_mention("signal-matrix", "doc-" + std::to_string(index), cases[index].relation,
                                    "Signal Book " + std::to_string(index), std::nullopt, std::nullopt, "excerpt",
                                    0.7));
  }
  const std::filesystem::path input = workspace.file("mentions-signals.jsonl");
  expect(el::jsonl::write_mentions_jsonl(input, mentions), "signal fixture is written");

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = input;
  options.output_catalog_json = workspace.file("catalog-signals.json");
  options.openlibrary.offline = true;

  el::catalog::ReconcileStats stats;
  expect_equal(el::catalog::run_reconcile(options, &stats), 0, "signal matrix run succeeds");
  expect_equal(stats.books_emitted, std::size(cases), "each relation gets its own book");

  const std::vector<el::BookRecord> records = el::jsonl::read_catalog_json(options.output_catalog_json);
  expect_equal(records.size(), std::size(cases), "signal catalog reads back every book");
  if (records.size() < std::size(cases)) return;

  for (std::size_t index = 0; index < std::size(cases); ++index) {
    expect_equal(records[index].title, "Signal Book " + std::to_string(index), "books sort by title");
    expect_equal(records[index].evidence.size(), std::size_t{1}, "each book keeps one evidence");
    expect(records[index].signal_summary.possession == cases[index].possession, "possession flag matches relation");
    expect(records[index].signal_summary.acquisition == cases[index].acquisition,
           "acquisition flag matches relation");
    expect(records[index].signal_summary.engagement == cases[index].engagement, "engagement flag matches relation");
  }
}

void test_title_fallback_merges_variants(const TempWorkspace& workspace) {
  const std::filesystem::path input = workspace.file("mentions-title-fallback.jsonl");
  const std::vector<el::RawMention> mentions{
      make_mention("amazon-orders-2019", "amz-2001", el::Relation::AmazonOrder, "The Great Gatsby",
                   "F. Scott Fitzgerald", std::nullopt, "paperback order", 0.81),
      make_mention("epstein-emails", "email-2001-06", el::Relation::EmailRecommendation, "  the   GREAT gatsby  ",
                   "F. Scott Fitzgerald", std::nullopt, "recommended in passing", 0.72),
  };
  expect(el::jsonl::write_mentions_jsonl(input, mentions), "title fixture is written");

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = input;
  options.output_catalog_json = workspace.file("catalog-title-fallback.json");
  options.openlibrary.offline = true;

  el::catalog::ReconcileStats stats;
  expect_equal(el::catalog::run_reconcile(options, &stats), 0, "title fallback run succeeds");
  expect_equal(stats.books_emitted, std::size_t{1}, "title variants collapse into one book");

  const std::vector<el::BookRecord> records = el::jsonl::read_catalog_json(options.output_catalog_json);
  expect_equal(records.size(), std::size_t{1}, "catalog holds the single merged book");
  if (records.size() < 1) return;

  expect_equal(records[0].evidence.size(), std::size_t{2}, "both title-only mentions merge");
  expect(records[0].signal_summary.acquisition, "amazon order still marks acquisition");
  expect(records[0].signal_summary.engagement, "email recommendation still marks engagement");
  expect(!records[0].identifiers.isbn13.has_value(), "title-only mentions invent no isbn");
}

void test_near_duplicate_titles_merge(const TempWorkspace& workspace) {
  const std::filesystem::path input = workspace.file("mentions-near-duplicate.jsonl");
  const std::vector<el::RawMention> mentions{
      make_mention("amazon-orders-2018", "amz-4100", el::Relation::AmazonOrder, "The Master and Margarita",
                   "Mikhail Bulgakov", std::nullopt, "hardcover order", 0.9),
      make_mention("memos", "memo-4101", el::Relation::Manuscript, "The Master and Margaritta", "Mikhail Bulgakov",
                   std::nullopt, "misspelled in the memo", 0.6),
  };
  expect(el::jsonl::write_mentions_jsonl(input, mentions), "near-duplicate fixture is written");

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = input;
  options.output_catalog_json = workspace.file("catalog-near-duplicate.json");
  options.openlibrary.offline = true;

  el::catalog::ReconcileStats stats;
  expect_equal(el::catalog::run_reconcile(options, &stats), 0, "near-duplicate run succeeds");
  expect_equal(stats.books_emitted, std::size_t{1}, "near-duplicate titles merge into one book");

  const std::vector<el::BookRecord> records = el::jsonl::read_catalog_json(options.output_catalog_json);
  expect_equal(records.size(), std::size_t{1}, "near-duplicate catalog holds one book");
  if (records.size() < 1) return;
  expect_equal(records[0].evidence.size(), std::size_t{2}, "near-duplicate mentions keep both evidence rows");
  expect(records[0].signal_summary.acquisition, "amazon order still marks acquisition");
  expect(records[0].signal_summary.engagement, "manuscript still marks engagement");
}

void test_similar_but_distinct_titles_stay_apart(const TempWorkspace& workspace) {
  const std::filesystem::path short_first = workspace.file("mentions-gatsby-short.jsonl");
  expect(el::jsonl::write_mentions_jsonl(
             short_first,
             {make_mention("amazon-orders-2021", "amz-5100", el::Relation::AmazonOrder, "The Great Gatsby",
                           "F. Scott Fitzgerald", std::nullopt, "novel order", 0.9),
              make_mention("memos", "memo-5100", el::Relation::Memo, "The Great Gatsby Notebook", "F. Scott Fitzgerald",
                           std::nullopt, "notebook order", 0.8)}),
         "distinct-title fixture is written");

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = short_first;
  options.output_catalog_json = workspace.file("catalog-distinct-titles.json");
  options.openlibrary.offline = true;

  el::catalog::ReconcileStats stats;
  expect_equal(el::catalog::run_reconcile(options, &stats), 0, "distinct-title run succeeds");
  expect_equal(stats.books_emitted, std::size_t{2}, "a notebook title is not merged into the novel");

  const std::vector<el::BookRecord> records = el::jsonl::read_catalog_json(options.output_catalog_json);
  expect_equal(records.size(), std::size_t{2}, "distinct-title catalog holds two books");
  if (records.size() < 2) return;
  expect_equal(records[0].title, std::string("The Great Gatsby"), "short title keeps its own book");
  expect_equal(records[1].title, std::string("The Great Gatsby Notebook"), "longer title keeps its own book");
  expect(records[0].evidence.size() == 1 && records[1].evidence.size() == 1,
         "each distinct title keeps one evidence");

  const std::filesystem::path long_first = workspace.file("mentions-gatsby-long.jsonl");
  expect(el::jsonl::write_mentions_jsonl(
             long_first,
             {make_mention("memos", "memo-5200", el::Relation::Memo, "The Great Gatsby Notebook",
                           "F. Scott Fitzgerald", std::nullopt, "notebook order", 0.8),
              make_mention("amazon-orders-2021", "amz-5200", el::Relation::AmazonOrder, "The Great Gatsby",
                           "F. Scott Fitzgerald", std::nullopt, "novel order", 0.9)}),
         "reversed distinct-title fixture is written");

  options.mentions_jsonl = long_first;
  options.output_catalog_json = workspace.file("catalog-distinct-titles-reversed.json");
  expect_equal(el::catalog::run_reconcile(options, &stats), 0, "reversed distinct-title run succeeds");
  expect_equal(stats.books_emitted, std::size_t{2}, "ordering does not merge the notebook into the novel");
}

void test_confidence_threshold(const TempWorkspace& workspace) {
  const std::filesystem::path input = workspace.file("mentions-confidence.jsonl");
  const std::vector<el::RawMention> mentions{
      make_mention("memos", "memo-boundary", el::Relation::Memo, "Boundary Book", std::nullopt, std::nullopt,
                   "exactly at the threshold", 0.5),
  };
  expect(el::jsonl::write_mentions_jsonl(input, mentions), "confidence fixture is written");

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = input;
  options.output_catalog_json = workspace.file("catalog-inclusive.json");
  options.openlibrary.offline = true;
  options.min_confidence = 0.5;

  el::catalog::ReconcileStats inclusive_stats;
  expect_equal(el::catalog::run_reconcile(options, &inclusive_stats), 0, "threshold-equal run succeeds");
  expect_equal(inclusive_stats.mentions_kept, std::size_t{1}, "confidence equal to the threshold is kept");
  expect_equal(inclusive_stats.books_emitted, std::size_t{1}, "threshold-equal mention emits a book");

  options.output_catalog_json = workspace.file("catalog-exclusive.json");
  options.min_confidence = 0.5001;
  el::catalog::ReconcileStats exclusive_stats;
  expect_equal(el::catalog::run_reconcile(options, &exclusive_stats), 0, "above-threshold run succeeds");
  expect_equal(exclusive_stats.mentions_kept, std::size_t{0}, "confidence below the threshold is dropped");
  expect_equal(exclusive_stats.books_emitted, std::size_t{0}, "no book is emitted for a dropped mention");
  expect(el::jsonl::read_catalog_json(options.output_catalog_json).empty(), "dropped mention yields an empty catalog");
}

void test_identifier_only_mention(const TempWorkspace& workspace) {
  const std::filesystem::path input = workspace.file("mentions-identifier.jsonl");
  const std::vector<el::RawMention> mentions{
      make_mention("rare-book-invoices", "invoice-889", el::Relation::RareBookInvoice, std::nullopt, std::nullopt,
                   std::optional<std::string>("9780306406157"), "invoice line item", 0.83),
  };
  expect(el::jsonl::write_mentions_jsonl(input, mentions), "identifier fixture is written");

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = input;
  options.output_catalog_json = workspace.file("catalog-identifier.json");
  options.openlibrary.offline = true;

  el::catalog::ReconcileStats stats;
  expect_equal(el::catalog::run_reconcile(options, &stats), 0, "identifier-only run succeeds");
  expect_equal(stats.books_emitted, std::size_t{1}, "identifier-only mention emits one book");

  const std::vector<el::BookRecord> records = el::jsonl::read_catalog_json(options.output_catalog_json);
  expect_equal(records.size(), std::size_t{1}, "identifier catalog reads back");
  if (records.size() < 1) return;

  expect(records[0].identifiers.isbn13.has_value() && *records[0].identifiers.isbn13 == "9780306406157",
         "identifier-only book keeps its isbn13");
  expect_equal(records[0].title, std::string("ISBN 9780306406157"), "identifier-only book is titled by its isbn");
  expect(records[0].id.rfind("isbn-", 0) == 0, "identifier-only book is keyed by isbn");
  expect(records[0].signal_summary.acquisition, "rare book invoice marks acquisition");

  const std::filesystem::path isbn10_input = workspace.file("mentions-identifier-isbn10.jsonl");
  const std::vector<el::RawMention> isbn10_mentions{
      make_isbn10_mention("rare-book-invoices", "invoice-890", el::Relation::RareBookInvoice, std::nullopt,
                          std::optional<std::string>("0306406152"), std::nullopt, "isbn10 line item", 0.83),
  };
  expect(el::jsonl::write_mentions_jsonl(isbn10_input, isbn10_mentions), "isbn10 identifier fixture is written");

  options.mentions_jsonl = isbn10_input;
  options.output_catalog_json = workspace.file("catalog-identifier-isbn10.json");
  expect_equal(el::catalog::run_reconcile(options, &stats), 0, "isbn10 identifier-only run succeeds");

  const std::vector<el::BookRecord> isbn10_records = el::jsonl::read_catalog_json(options.output_catalog_json);
  expect_equal(isbn10_records.size(), std::size_t{1}, "isbn10 identifier catalog reads back");
  if (isbn10_records.empty()) return;
  expect_equal(isbn10_records[0].title, std::string("ISBN 0306406152"), "isbn10-only book is titled by its isbn");
  expect(isbn10_records[0].id.rfind("mention", 0) == 0, "isbn10-only book keeps the pre-title fallback id");
}

void test_untitled_mention_without_identifier(const TempWorkspace& workspace) {
  const std::filesystem::path input = workspace.file("mentions-untitled.jsonl");
  const std::vector<el::RawMention> mentions{
      make_mention("manuscripts", "manuscript-12", el::Relation::Other, std::nullopt, std::nullopt, std::nullopt,
                   "untitled fragment", 0.55),
  };
  expect(el::jsonl::write_mentions_jsonl(input, mentions), "untitled fixture is written");

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = input;
  options.output_catalog_json = workspace.file("catalog-untitled.json");
  options.openlibrary.offline = true;

  el::catalog::ReconcileStats stats;
  expect_equal(el::catalog::run_reconcile(options, &stats), 0, "untitled run succeeds");
  expect_equal(stats.books_emitted, std::size_t{1}, "untitled mention still emits one book");

  const std::vector<el::BookRecord> records = el::jsonl::read_catalog_json(options.output_catalog_json);
  expect_equal(records.size(), std::size_t{1}, "untitled catalog reads back");
  if (records.size() < 1) return;

  expect_equal(records[0].title, std::string("Untitled (manuscript-12)"),
               "untitled book falls back to its first source ref");
  expect_equal(records[0].evidence.size(), std::size_t{1}, "untitled book keeps its evidence");
  expect(records[0].id.rfind("mention", 0) == 0, "untitled book gets a fallback id");
  expect(!records[0].signal_summary.acquisition && !records[0].signal_summary.engagement &&
             !records[0].signal_summary.possession,
         "relation Other sets no signal flags");
}

void test_isbn10_and_isbn13_merge(const TempWorkspace& workspace) {
  const std::filesystem::path input = workspace.file("mentions-isbn10.jsonl");
  const std::vector<el::RawMention> mentions{
      make_isbn10_mention("rare-book-invoices", "invoice-601", el::Relation::RareBookInvoice,
                          std::optional<std::string>("The C Programming Language"),
                          std::optional<std::string>("0306406152"), std::nullopt, "invoice line", 0.88),
      make_isbn10_mention("memorabilia", "note-601", el::Relation::Memo,
                          std::optional<std::string>("C Programming Language"),
                          std::optional<std::string>("0306406152"), std::nullopt, "same isbn10 in a note", 0.7),
      make_isbn10_mention("amazon-orders-2021", "amz-601", el::Relation::AmazonOrder, std::nullopt, std::nullopt,
                          std::optional<std::string>("978-0-306-40615-7"), "hyphenated isbn13 order", 0.9),
  };
  expect(el::jsonl::write_mentions_jsonl(input, mentions), "isbn10 fixture is written");

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = input;
  options.output_catalog_json = workspace.file("catalog-isbn10.json");
  options.openlibrary.offline = true;

  el::catalog::ReconcileStats stats;
  expect_equal(el::catalog::run_reconcile(options, &stats), 0, "isbn10 run succeeds");
  expect_equal(stats.books_emitted, std::size_t{1}, "isbn10 mentions merge with the matching isbn13");

  const std::vector<el::BookRecord> records = el::jsonl::read_catalog_json(options.output_catalog_json);
  expect_equal(records.size(), std::size_t{1}, "isbn10 catalog holds one book");
  if (records.size() < 1) return;

  expect_equal(records[0].evidence.size(), std::size_t{3}, "every isbn10 mention keeps one evidence");
  expect(records[0].identifiers.isbn10.has_value() && *records[0].identifiers.isbn10 == "0306406152",
         "merged book keeps the isbn10");
  expect(records[0].identifiers.isbn13.has_value(), "merged book adopts the isbn13");
  expect(records[0].signal_summary.acquisition, "invoice and order mark acquisition");
  expect(records[0].signal_summary.engagement, "memo marks engagement");

  const std::filesystem::path reversed = workspace.file("mentions-isbn13-first.jsonl");
  const std::vector<el::RawMention> reversed_mentions{
      make_mention("amazon-orders-2021", "amz-602", el::Relation::AmazonOrder, "Structure and Interpretation",
                   "Harold Abelson", std::optional<std::string>("9780262510875"), "hardcover order", 0.9),
      make_isbn10_mention("manuscripts", "manuscript-602", el::Relation::Manuscript,
                          std::optional<std::string>("Structure and Interpretation"),
                          std::optional<std::string>("0262510871"), std::nullopt, "recommended in a manuscript", 0.75),
  };
  expect(el::jsonl::write_mentions_jsonl(reversed, reversed_mentions), "reversed isbn fixture is written");

  options.mentions_jsonl = reversed;
  options.output_catalog_json = workspace.file("catalog-isbn13-first.json");
  expect_equal(el::catalog::run_reconcile(options, &stats), 0, "reversed isbn run succeeds");
  expect_equal(stats.books_emitted, std::size_t{1}, "an isbn10 mention finds the record created from the isbn13");

  const std::vector<el::BookRecord> reversed_records = el::jsonl::read_catalog_json(options.output_catalog_json);
  expect_equal(reversed_records.size(), std::size_t{1}, "reversed isbn catalog holds one book");
  if (reversed_records.size() < 1) return;
  expect_equal(reversed_records[0].evidence.size(), std::size_t{2}, "reversed isbn mentions keep both evidence rows");
  expect(reversed_records[0].identifiers.isbn10.has_value() &&
             *reversed_records[0].identifiers.isbn10 == "0262510871",
         "reversed merge adopts the isbn10");

  const std::filesystem::path invalid = workspace.file("mentions-isbn10-invalid.jsonl");
  const std::vector<el::RawMention> invalid_mentions{
      make_isbn10_mention("manuscripts", "manuscript-603", el::Relation::Manuscript, "Unchecked Digits",
                          std::optional<std::string>("1234567890"), std::nullopt, "first fragment", 0.6),
      make_isbn10_mention("memos", "memo-603", el::Relation::Memo, "Unchecked Digits",
                          std::optional<std::string>("1234567890"), std::nullopt, "second fragment", 0.6),
  };
  expect(el::jsonl::write_mentions_jsonl(invalid, invalid_mentions), "invalid isbn10 fixture is written");

  options.mentions_jsonl = invalid;
  options.output_catalog_json = workspace.file("catalog-isbn10-invalid.json");
  expect_equal(el::catalog::run_reconcile(options, &stats), 0, "invalid isbn10 run succeeds");
  expect_equal(stats.books_emitted, std::size_t{1}, "an unchecksummed isbn10 still merges by its digits");

  const std::filesystem::path x_check = workspace.file("mentions-isbn10-x.jsonl");
  const std::vector<el::RawMention> x_check_mentions{
      make_isbn10_mention("memos", "memo-604", el::Relation::Memo, "X Check Digit",
                          std::optional<std::string>("0-9752298-0-x"), std::nullopt, "ten digit with x", 0.8),
      make_mention("amazon-orders-2021", "amz-604", el::Relation::AmazonOrder, std::nullopt, std::nullopt,
                   std::optional<std::string>("9780975229804"), "thirteen digit", 0.9),
  };
  expect(el::jsonl::write_mentions_jsonl(x_check, x_check_mentions), "x check digit fixture is written");

  options.mentions_jsonl = x_check;
  options.output_catalog_json = workspace.file("catalog-isbn10-x.json");
  expect_equal(el::catalog::run_reconcile(options, &stats), 0, "x check digit run succeeds");
  expect_equal(stats.books_emitted, std::size_t{1}, "an isbn10 ending in x merges with its isbn13");
}

void test_repeated_document_evidence_is_deduplicated(const TempWorkspace& workspace) {
  const std::filesystem::path input = workspace.file("mentions-rescanned.jsonl");
  const std::vector<el::RawMention> mentions{
      make_mention("epstein-emails", "email-7701", el::Relation::EmailRecommendation, "The Great Gatsby",
                   "F. Scott Fitzgerald", std::optional<std::string>("9780743273565"), "first scan", 0.8),
      make_mention("epstein-emails", "email-7701", el::Relation::EmailRecommendation, "The Great Gatsby",
                   "F. Scott Fitzgerald", std::optional<std::string>("9780743273565"), "second scan", 0.9),
      make_mention("amazon-orders-2022", "amz-7701", el::Relation::AmazonOrder, "The Great Gatsby",
                   "F. Scott Fitzgerald", std::optional<std::string>("9780743273565"), "order line", 0.85),
  };
  expect(el::jsonl::write_mentions_jsonl(input, mentions), "rescan fixture is written");

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = input;
  options.output_catalog_json = workspace.file("catalog-rescanned.json");
  options.openlibrary.offline = true;

  el::catalog::ReconcileStats stats;
  expect_equal(el::catalog::run_reconcile(options, &stats), 0, "rescan run succeeds");
  expect_equal(stats.mentions_kept, std::size_t{3}, "all three mentions are kept");
  expect_equal(stats.books_emitted, std::size_t{1}, "rescanned mentions stay in one book");

  const std::vector<el::BookRecord> records = el::jsonl::read_catalog_json(options.output_catalog_json);
  expect_equal(records.size(), std::size_t{1}, "rescan catalog holds one book");
  if (records.size() < 1) return;

  expect_equal(records[0].evidence.size(), std::size_t{2}, "a rescanned document adds no evidence row");
  expect(records[0].evidence[0].relation == el::Relation::EmailRecommendation,
         "deduplicated evidence keeps the email relation");
  expect_close(records[0].evidence[0].confidence, 0.9, "deduplicated evidence keeps the higher confidence");
  expect(records[0].evidence[0].excerpt.has_value() && *records[0].evidence[0].excerpt == "first scan",
         "deduplicated evidence keeps the first excerpt");
  expect(records[0].signal_summary.acquisition, "order evidence still marks acquisition");
  expect(records[0].signal_summary.engagement, "email evidence still marks engagement");
}

void test_late_title_joins_the_fuzzy_index(const TempWorkspace& workspace) {
  const std::filesystem::path input = workspace.file("mentions-late-title.jsonl");
  const std::vector<el::RawMention> mentions{
      make_mention("rare-book-invoices", "invoice-3100", el::Relation::RareBookInvoice, std::nullopt, std::nullopt,
                   std::optional<std::string>("9780141180144"), "invoice with no title", 0.86),
      make_mention("amazon-orders-2020", "amz-3100", el::Relation::AmazonOrder, "The Master and Margarita",
                   "Mikhail Bulgakov", std::optional<std::string>("9780141180144"), "paperback order", 0.9),
      make_mention("memos", "memo-3100", el::Relation::Memo, "The Master and Margaritta", "Mikhail Bulgakov",
                   std::nullopt, "misspelled in the memo", 0.7),
  };
  expect(el::jsonl::write_mentions_jsonl(input, mentions), "late-title fixture is written");

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = input;
  options.output_catalog_json = workspace.file("catalog-late-title.json");
  options.openlibrary.offline = true;

  el::catalog::ReconcileStats stats;
  expect_equal(el::catalog::run_reconcile(options, &stats), 0, "late-title run succeeds");
  expect_equal(stats.books_emitted, std::size_t{1}, "a title learned after creation joins later fuzzy mentions");

  const std::vector<el::BookRecord> records = el::jsonl::read_catalog_json(options.output_catalog_json);
  expect_equal(records.size(), std::size_t{1}, "late-title catalog holds one book");
  if (records.size() < 1) return;
  expect_equal(records[0].title, std::string("The Master and Margarita"), "late title becomes the record title");
  expect_equal(records[0].evidence.size(), std::size_t{3}, "the fuzzy mention joins the titled record");
  expect(records[0].signal_summary.engagement, "memo still marks engagement");
  expect(records[0].signal_summary.acquisition, "invoice and order still mark acquisition");
}

void test_large_catalog_uses_title_postings(const TempWorkspace& workspace) {
  constexpr std::string_view kAdjectives[] = {"amber",    "basalt", "cobalt",  "dappled", "ember",  "frost",
                                              "gilded",   "hollow", "indigo",  "juniper", "kestrel", "lantern",
                                              "marble",   "nimbus", "obsidian", "pewter", "quartz", "russet",
                                              "silver",   "tallow"};
  constexpr std::string_view kNouns[] = {"atlas",   "beacon", "canyon", "diary",   "echo",    "fable",  "garden",
                                         "harbor",  "island", "journal", "kingdom", "ledger", "meadow", "notebook",
                                         "orchard", "passage", "quarry", "riddle", "summit",  "tunnel"};
  constexpr std::size_t kGeneratedTitles = 199;

  std::vector<el::RawMention> mentions;
  mentions.reserve(kGeneratedTitles + 2);
  for (std::size_t index = 0; index < kGeneratedTitles; ++index) {
    const std::string title = std::string(kAdjectives[index % std::size(kAdjectives)]) + ' ' +
                              std::string(kNouns[(index + index / std::size(kNouns)) % std::size(kNouns)]);
    mentions.push_back(make_mention("bulk-dataset", "doc-" + std::to_string(index), el::Relation::Memo, title,
                                    std::nullopt, std::nullopt, "bulk mention", 0.7));
  }
  mentions.push_back(make_mention("bulk-dataset", "doc-199", el::Relation::AmazonOrder,
                                  "The Master and Margarita", "Mikhail Bulgakov", std::nullopt, "bulk order", 0.9));
  mentions.push_back(make_mention("bulk-dataset", "doc-200", el::Relation::Manuscript,
                                  "The Master and Margaritta", "Mikhail Bulgakov", std::nullopt, "bulk typo", 0.7));

  const std::filesystem::path input = workspace.file("mentions-bulk.jsonl");
  expect(el::jsonl::write_mentions_jsonl(input, mentions), "bulk fixture is written");

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = input;
  options.output_catalog_json = workspace.file("catalog-bulk.json");
  options.openlibrary.offline = true;

  el::catalog::ReconcileStats stats;
  expect_equal(el::catalog::run_reconcile(options, &stats), 0, "bulk run succeeds");
  expect_equal(stats.mentions_kept, std::size_t{201}, "bulk run keeps every mention");
  expect_equal(stats.books_emitted, std::size_t{200}, "bulk run emits one book per distinct title");

  const std::vector<el::BookRecord> records = el::jsonl::read_catalog_json(options.output_catalog_json);
  expect_equal(records.size(), std::size_t{200}, "bulk catalog reads back every book");
  if (records.size() < 200) return;

  std::size_t evidence_rows = 0;
  std::size_t doubled_records = 0;
  for (const el::BookRecord& record : records) {
    evidence_rows += record.evidence.size();
    if (record.evidence.size() == 2) ++doubled_records;
  }
  expect_equal(evidence_rows, std::size_t{201}, "bulk catalog keeps every evidence row once");
  expect_equal(doubled_records, std::size_t{1}, "only the near-duplicate title gains a second evidence row");
  expect_equal(records[0].title, std::string("The Master and Margarita"), "the near-duplicate title sorts first");
  expect_equal(records[0].evidence.size(), std::size_t{2}, "postings find the near-duplicate after 199 titles");
}

int run_all() {
  TempWorkspace workspace;
  if (!jsonl_round_trip_ready(workspace.root())) {
    std::cerr << "FAIL: el::jsonl round trip is not ready; reconcile checks cannot run\n";
    return 1;
  }

  test_missing_input_reports_failure(workspace);
  test_directory_input_reports_failure(workspace);
  test_unwritable_catalog_reports_failure(workspace);
  test_invalid_min_confidence_is_rejected(workspace);
  test_catalog_write_replaces_existing_file(workspace);
  test_failed_catalog_write_keeps_target_and_cleans_up(workspace);
  test_empty_mentions_writes_empty_catalog(workspace);
  test_grouping_and_signals(workspace);
  test_relation_matrix_sets_signal_flags(workspace);
  test_title_fallback_merges_variants(workspace);
  test_near_duplicate_titles_merge(workspace);
  test_similar_but_distinct_titles_stay_apart(workspace);
  test_confidence_threshold(workspace);
  test_identifier_only_mention(workspace);
  test_untitled_mention_without_identifier(workspace);
  test_isbn10_and_isbn13_merge(workspace);
  test_repeated_document_evidence_is_deduplicated(workspace);
  test_late_title_joins_the_fuzzy_index(workspace);
  test_large_catalog_uses_title_postings(workspace);

  std::cout << (g_failures == 0 ? "PASS" : "FAIL") << ": " << (g_checks - g_failures) << '/' << g_checks
            << " checks passed\n";
  return g_failures == 0 ? 0 : 1;
}

}

int main() { return run_all(); }
