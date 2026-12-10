#include "epstein_library/catalog.hpp"

#include "epstein_library/fuzzy.hpp"
#include "epstein_library/isbn.hpp"
#include "epstein_library/jsonl.hpp"
#include "epstein_library/openlibrary.hpp"
#include "epstein_library/types.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace el::catalog {
namespace {

constexpr int kExitSuccess = 0;
constexpr int kExitMissingInput = 2;
constexpr int kExitWriteFailed = 3;
constexpr int kExitInvalidOptions = 4;
constexpr double kTitleMergeScore = 0.85;
constexpr std::size_t kIdentifierSlugLimit = 40;

bool has_text(const std::optional<std::string>& value) {
  return value.has_value() && !value->empty();
}

std::string ascii_lower(std::string_view text) {
  std::string lowered;
  lowered.reserve(text.size());
  for (const char character : text) {
    lowered.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(character))));
  }
  return lowered;
}

std::string collapse_spaces(std::string_view text) {
  std::string collapsed;
  collapsed.reserve(text.size());
  bool pending_space = false;
  for (const char character : text) {
    if (std::isspace(static_cast<unsigned char>(character)) != 0) {
      pending_space = !collapsed.empty();
      continue;
    }
    if (pending_space) {
      collapsed.push_back(' ');
      pending_space = false;
    }
    collapsed.push_back(character);
  }
  return collapsed;
}

std::string to_slug(std::string_view text, std::size_t limit) {
  std::string slug;
  bool pending_separator = false;
  for (const char character : text) {
    const unsigned char byte = static_cast<unsigned char>(character);
    if (std::isalnum(byte) == 0) {
      pending_separator = !slug.empty();
      continue;
    }
    if (slug.size() >= limit) break;
    if (pending_separator) slug.push_back('-');
    pending_separator = false;
    if (slug.size() < limit) slug.push_back(static_cast<char>(std::tolower(byte)));
  }
  while (!slug.empty() && slug.back() == '-') slug.pop_back();
  return slug;
}

std::string title_key_of(std::string_view raw_title) {
  const std::string normalized = normalize_bibliographic_text(raw_title);
  if (!normalized.empty()) return collapse_spaces(ascii_lower(normalized));
  return collapse_spaces(ascii_lower(raw_title));
}

std::string isbn_digits(std::string_view value) {
  std::string digits;
  digits.reserve(value.size());
  for (const char character : value) {
    const unsigned char byte = static_cast<unsigned char>(character);
    if (character == '-' || std::isspace(byte) != 0) continue;
    digits.push_back(static_cast<char>(std::toupper(byte)));
  }
  return digits;
}

std::optional<std::string> isbn_lookup_key(const RawMention& mention) {
  if (has_text(mention.isbn13)) {
    std::string digits = isbn_digits(*mention.isbn13);
    if (!digits.empty()) return digits;
  }
  if (!has_text(mention.isbn10)) return std::nullopt;
  const std::string digits = isbn_digits(*mention.isbn10);
  if (digits.empty()) return std::nullopt;
  if (auto converted = el::isbn::isbn10_to_isbn13(digits); converted.has_value()) return converted;
  return digits;
}

bool cache_available(const std::filesystem::path& directory) {
  std::error_code error;
  const std::filesystem::directory_iterator first(directory, error);
  if (error) return false;
  const std::filesystem::directory_iterator last;
  return first != last;
}

struct GroupingState {
  explicit GroupingState(const OpenLibraryConfig& config) : client(config) {}

  OpenLibraryClient client;
  bool allow_lookup = false;
  std::vector<BookRecord> records;
  std::unordered_map<std::string, std::size_t> by_isbn13;
  std::unordered_map<std::string, std::size_t> by_isbn10;
  std::unordered_map<std::string, std::size_t> by_work_id;
  std::unordered_map<std::string, std::size_t> by_title_key;
  std::unordered_set<std::string> used_ids;
  std::unordered_set<std::size_t> indexed_titles;
  BibliographicIndex title_index;
  std::vector<std::size_t> index_entries;
  std::unordered_map<std::string, std::optional<OpenLibraryWork>> isbn_lookups;
  std::unordered_map<std::string, std::optional<OpenLibraryWork>> title_lookups;
};

const std::optional<OpenLibraryWork>& lookup_isbn(GroupingState& state, const std::string& isbn) {
  const auto existing = state.isbn_lookups.find(isbn);
  if (existing != state.isbn_lookups.end()) return existing->second;
  std::optional<OpenLibraryWork> work;
  if (state.allow_lookup) work = state.client.lookup_by_isbn(isbn);
  return state.isbn_lookups.emplace(isbn, std::move(work)).first->second;
}

const std::optional<OpenLibraryWork>& lookup_title(GroupingState& state,
                                                   const std::string& title,
                                                   const std::string& author) {
  const std::string key = collapse_spaces(ascii_lower(title)) + '|' + collapse_spaces(ascii_lower(author));
  const auto existing = state.title_lookups.find(key);
  if (existing != state.title_lookups.end()) return existing->second;
  std::optional<OpenLibraryWork> work;
  if (state.allow_lookup) work = state.client.search_title_author(title, author);
  return state.title_lookups.emplace(key, std::move(work)).first->second;
}

void adopt_author(BookRecord& record, const std::string& author) {
  if (author.empty()) return;
  if (std::find(record.authors.begin(), record.authors.end(), author) == record.authors.end()) {
    record.authors.push_back(author);
  }
}

void adopt_work(BookRecord& record, const OpenLibraryWork& work) {
  if (record.title.empty()) record.title = work.title;
  if (!record.publication_year.has_value() && work.first_publish_year.has_value()) {
    record.publication_year = work.first_publish_year;
  }
  if (!has_text(record.identifiers.open_library_work_id)) {
    record.identifiers.open_library_work_id = work.work_id;
  }
  if (!has_text(record.identifiers.isbn13) && has_text(work.isbn13)) record.identifiers.isbn13 = work.isbn13;
  if (!has_text(record.identifiers.isbn10) && has_text(work.isbn10)) record.identifiers.isbn10 = work.isbn10;
  for (const std::string& author : work.authors) adopt_author(record, author);
  for (const std::string& subject : work.subjects) {
    if (std::find(record.subjects.begin(), record.subjects.end(), subject) == record.subjects.end()) {
      record.subjects.push_back(subject);
    }
  }
}

void adopt_mention(BookRecord& record, const RawMention& mention) {
  const std::string title = mention.raw_title.has_value() ? collapse_spaces(*mention.raw_title) : std::string{};
  if (record.title.empty() && !title.empty()) record.title = title;
  if (mention.raw_author.has_value()) adopt_author(record, collapse_spaces(*mention.raw_author));
  if (has_text(mention.isbn13) && !has_text(record.identifiers.isbn13)) record.identifiers.isbn13 = *mention.isbn13;
  if (has_text(mention.isbn10) && !has_text(record.identifiers.isbn10)) record.identifiers.isbn10 = *mention.isbn10;
}

bool matches_evidence_slot(const Evidence& evidence, const RawMention& mention) {
  return evidence.source_dataset == mention.source_dataset && evidence.source_ref == mention.document_id &&
         evidence.relation == mention.relation;
}

void absorb_repeated_evidence(Evidence& evidence, const RawMention& mention) {
  evidence.confidence = std::max(evidence.confidence, mention.confidence);
  if (!evidence.excerpt.has_value() && !mention.excerpt.empty()) evidence.excerpt = mention.excerpt;
}

void append_evidence(BookRecord& record, const RawMention& mention) {
  const auto existing = std::find_if(record.evidence.begin(), record.evidence.end(),
                                     [&mention](const Evidence& evidence) {
                                       return matches_evidence_slot(evidence, mention);
                                     });
  if (existing != record.evidence.end()) {
    absorb_repeated_evidence(*existing, mention);
    return;
  }
  Evidence evidence;
  evidence.modality = Modality::Text;
  evidence.source_dataset = mention.source_dataset;
  evidence.source_ref = mention.document_id;
  evidence.relation = mention.relation;
  if (!mention.excerpt.empty()) evidence.excerpt = mention.excerpt;
  evidence.confidence = mention.confidence;
  record.evidence.push_back(std::move(evidence));
}

void register_isbn_keys(GroupingState& state, std::size_t index) {
  const Identifiers& identifiers = state.records[index].identifiers;
  if (has_text(identifiers.isbn13)) {
    std::string digits = isbn_digits(*identifiers.isbn13);
    if (!digits.empty()) state.by_isbn13.try_emplace(std::move(digits), index);
  }
  if (!has_text(identifiers.isbn10)) return;
  std::string digits = isbn_digits(*identifiers.isbn10);
  if (digits.empty()) return;
  if (auto converted = el::isbn::isbn10_to_isbn13(digits); converted.has_value()) {
    state.by_isbn13.try_emplace(*converted, index);
  }
  state.by_isbn10.try_emplace(std::move(digits), index);
}

void register_keys(GroupingState& state, std::size_t index) {
  const BookRecord& record = state.records[index];
  register_isbn_keys(state, index);
  if (has_text(record.identifiers.open_library_work_id)) {
    state.by_work_id.try_emplace(*record.identifiers.open_library_work_id, index);
  }
  if (!record.title.empty()) {
    const std::string key = title_key_of(record.title);
    if (!key.empty()) state.by_title_key.try_emplace(key, index);
  }
}

void register_title_key(GroupingState& state, std::size_t index, const std::string& key) {
  if (!key.empty()) state.by_title_key.try_emplace(key, index);
}

void index_title(GroupingState& state, std::size_t index) {
  if (state.indexed_titles.contains(index)) return;
  const BookRecord& record = state.records[index];
  if (record.title.empty()) return;
  CatalogEntry entry;
  entry.id = record.id;
  entry.title = record.title;
  entry.authors = record.authors;
  entry.normalized_title = title_key_of(record.title);
  if (entry.normalized_title.empty()) return;
  state.title_index.add(std::move(entry));
  state.index_entries.push_back(index);
  state.indexed_titles.insert(index);
}

std::string unique_id(std::string base, std::unordered_set<std::string>& used) {
  if (used.insert(base).second) return base;
  for (std::size_t suffix = 2;; ++suffix) {
    std::string candidate = base + '-' + std::to_string(suffix);
    if (used.insert(candidate).second) return candidate;
  }
}

std::string identifier_base(const BookRecord& record, const std::string& fallback_key) {
  if (has_text(record.identifiers.isbn13)) {
    const std::string slug = to_slug(*record.identifiers.isbn13, kIdentifierSlugLimit);
    if (!slug.empty()) return "isbn-" + slug;
  }
  if (has_text(record.identifiers.open_library_work_id)) {
    const std::string slug = to_slug(*record.identifiers.open_library_work_id, kIdentifierSlugLimit);
    if (!slug.empty()) return "ol-" + slug;
  }
  const std::string slug = to_slug(record.title.empty() ? fallback_key : record.title, kIdentifierSlugLimit);
  if (!slug.empty()) return "title-" + slug;
  return "mention";
}

std::optional<std::size_t> find_isbn_match(const GroupingState& state, const RawMention& mention) {
  std::vector<std::string> isbn13_keys;
  if (has_text(mention.isbn13)) {
    std::string digits = isbn_digits(*mention.isbn13);
    if (!digits.empty()) isbn13_keys.push_back(std::move(digits));
  }
  std::optional<std::string> isbn10_key;
  if (has_text(mention.isbn10)) {
    std::string digits = isbn_digits(*mention.isbn10);
    if (!digits.empty()) {
      if (auto converted = el::isbn::isbn10_to_isbn13(digits); converted.has_value()) {
        isbn13_keys.push_back(*converted);
      }
      isbn10_key = std::move(digits);
    }
  }
  for (const std::string& key : isbn13_keys) {
    const auto known = state.by_isbn13.find(key);
    if (known != state.by_isbn13.end()) return known->second;
  }
  if (isbn10_key.has_value()) {
    const auto known = state.by_isbn10.find(*isbn10_key);
    if (known != state.by_isbn10.end()) return known->second;
  }
  return std::nullopt;
}

struct MatchResult {
  std::optional<std::size_t> index;
  const OpenLibraryWork* work = nullptr;
};

MatchResult find_match(GroupingState& state, const RawMention& mention, const std::string& title,
                       const std::string& title_key) {
  MatchResult result;
  if (const auto known_isbn = find_isbn_match(state, mention); known_isbn.has_value()) {
    result.index = *known_isbn;
    return result;
  }
  const std::optional<std::string> isbn_key = isbn_lookup_key(mention);
  if (state.allow_lookup) {
    const std::optional<OpenLibraryWork>* looked_up = nullptr;
    if (isbn_key.has_value()) {
      looked_up = &lookup_isbn(state, *isbn_key);
    } else if (!title.empty()) {
      const std::string author = mention.raw_author.has_value() ? collapse_spaces(*mention.raw_author) : std::string{};
      looked_up = &lookup_title(state, title, author);
    }
    if (looked_up != nullptr && looked_up->has_value()) {
      result.work = &**looked_up;
      const auto known_work = state.by_work_id.find(result.work->work_id);
      if (known_work != state.by_work_id.end()) {
        result.index = known_work->second;
        return result;
      }
    }
  }
  if (!title_key.empty()) {
    const auto known_title = state.by_title_key.find(title_key);
    if (known_title != state.by_title_key.end()) {
      result.index = known_title->second;
      return result;
    }
    const std::vector<FuzzyMatch> candidates = state.title_index.query(title_key, 1, kTitleMergeScore);
    if (!candidates.empty() && candidates.front().entry_index < state.index_entries.size()) {
      result.index = state.index_entries[candidates.front().entry_index];
      return result;
    }
  }
  return result;
}

void ingest(GroupingState& state, const RawMention& mention) {
  const std::string title = mention.raw_title.has_value() ? collapse_spaces(*mention.raw_title) : std::string{};
  const std::string key = mention.raw_title.has_value() ? title_key_of(*mention.raw_title) : std::string{};
  const MatchResult match = find_match(state, mention, title, key);

  if (match.index.has_value()) {
    const std::size_t index = *match.index;
    BookRecord& record = state.records[index];
    append_evidence(record, mention);
    adopt_mention(record, mention);
    if (match.work != nullptr) adopt_work(record, *match.work);
    register_keys(state, index);
    register_title_key(state, index, key);
    index_title(state, index);
    return;
  }

  BookRecord record;
  record.title = title;
  if (match.work != nullptr) adopt_work(record, *match.work);
  adopt_mention(record, mention);
  record.id = unique_id(identifier_base(record, key), state.used_ids);
  append_evidence(record, mention);

  state.records.push_back(std::move(record));
  const std::size_t index = state.records.size() - 1;
  register_keys(state, index);
  register_title_key(state, index, key);
  index_title(state, index);
}

void recompute_signals(BookRecord& record) {
  SignalSummary summary;
  for (const Evidence& evidence : record.evidence) {
    switch (evidence.relation) {
      case Relation::ShelfPhoto:
        summary.possession = true;
        break;
      case Relation::AmazonOrder:
      case Relation::RareBookInvoice:
      case Relation::ShippingManifest:
        summary.acquisition = true;
        break;
      case Relation::EmailMention:
      case Relation::EmailRecommendation:
      case Relation::Memo:
      case Relation::Manuscript:
        summary.engagement = true;
        break;
      case Relation::Other:
        break;
    }
  }
  record.signal_summary = summary;
}

std::string fallback_title(const BookRecord& record) {
  if (has_text(record.identifiers.isbn13)) return "ISBN " + *record.identifiers.isbn13;
  if (has_text(record.identifiers.isbn10)) return "ISBN " + *record.identifiers.isbn10;
  if (!record.evidence.empty()) return "Untitled (" + record.evidence.front().source_ref + ")";
  return "Untitled";
}

std::vector<BookRecord> finish_records(GroupingState& state) {
  for (BookRecord& record : state.records) {
    if (record.title.empty()) record.title = fallback_title(record);
    recompute_signals(record);
  }
  std::sort(state.records.begin(), state.records.end(),
            [](const BookRecord& left, const BookRecord& right) {
              if (left.evidence.size() != right.evidence.size()) {
                return left.evidence.size() > right.evidence.size();
              }
              if (left.title != right.title) return left.title < right.title;
              return left.id < right.id;
            });
  return std::move(state.records);
}

std::filesystem::path temporary_catalog_path(const std::filesystem::path& path) {
  static std::atomic<std::uint64_t> counter{0};
  const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::string suffix = ".tmp-" + std::to_string(stamp) + '-' + std::to_string(counter.fetch_add(1));
  return path.parent_path() / (path.filename().string() + suffix);
}

bool write_catalog_atomically(const std::filesystem::path& path, const std::vector<BookRecord>& records) {
  const std::filesystem::path temporary = temporary_catalog_path(path);
  bool written = false;
  try {
    written = jsonl::write_catalog_json(temporary, records);
  } catch (const std::exception&) {
    written = false;
  }
  std::error_code error;
  if (!written) {
    std::filesystem::remove(temporary, error);
    return false;
  }
  std::filesystem::rename(temporary, path, error);
  if (error) {
    std::filesystem::remove(temporary, error);
    return false;
  }
  return true;
}

}

int run_reconcile(const ReconcileOptions& opts, ReconcileStats* stats_out) {
  if (stats_out != nullptr) *stats_out = {};
  if (!(opts.min_confidence >= 0.0 && opts.min_confidence <= 1.0)) return kExitInvalidOptions;

  std::error_code exists_error;
  const bool input_exists = std::filesystem::exists(opts.mentions_jsonl, exists_error);
  if (exists_error || !input_exists) return kExitMissingInput;
  std::error_code type_error;
  if (std::filesystem::is_directory(opts.mentions_jsonl, type_error) || type_error) return kExitMissingInput;

  std::vector<RawMention> mentions;
  try {
    mentions = jsonl::read_mentions_jsonl(opts.mentions_jsonl);
  } catch (const std::exception&) {
    return kExitMissingInput;
  }

  ReconcileStats stats;
  stats.mentions_loaded = mentions.size();

  GroupingState state(opts.openlibrary);
  state.allow_lookup = !opts.openlibrary.offline || cache_available(opts.openlibrary.cache_dir);

  for (const RawMention& mention : mentions) {
    if (mention.confidence < opts.min_confidence) continue;
    ++stats.mentions_kept;
    ingest(state, mention);
  }

  std::vector<BookRecord> records = finish_records(state);
  stats.books_emitted = records.size();
  stats.openlibrary_resolved = static_cast<std::size_t>(
      std::count_if(records.begin(), records.end(), [](const BookRecord& record) {
        return has_text(record.identifiers.open_library_work_id);
      }));

  if (stats_out != nullptr) *stats_out = stats;

  const std::filesystem::path parent = opts.output_catalog_json.parent_path();
  if (!parent.empty()) {
    std::error_code directory_error;
    std::filesystem::create_directories(parent, directory_error);
  }

  if (!write_catalog_atomically(opts.output_catalog_json, records)) return kExitWriteFailed;
  return kExitSuccess;
}

}
