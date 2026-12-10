#include "epstein_library/jsonl.hpp"

#include <nlohmann/json.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace el::jsonl {
namespace {

using json = nlohmann::ordered_json;

constexpr std::array<std::pair<Modality, std::string_view>, 2> kModalityNames{{
    {Modality::Text, "text"},
    {Modality::Vision, "vision"},
}};

constexpr std::array<std::pair<Relation, std::string_view>, 9> kRelationNames{{
    {Relation::ShelfPhoto, "shelf_photo"},
    {Relation::AmazonOrder, "amazon_order"},
    {Relation::RareBookInvoice, "rare_book_invoice"},
    {Relation::ShippingManifest, "shipping_manifest"},
    {Relation::EmailMention, "email_mention"},
    {Relation::EmailRecommendation, "email_recommendation"},
    {Relation::Memo, "memo"},
    {Relation::Manuscript, "manuscript"},
    {Relation::Other, "other"},
}};

struct FieldReader {
  const json& object;
  bool& valid;

  std::optional<std::string> optional_string(const char* key) {
    const auto entry = object.find(std::string(key));
    if (entry == object.end() || entry->is_null()) {
      return std::nullopt;
    }
    if (!entry->is_string()) {
      valid = false;
      return std::nullopt;
    }
    return entry->get<std::string>();
  }

  std::string required_string(const char* key) {
    const auto value = optional_string(key);
    if (!value || value->empty()) {
      valid = false;
      return {};
    }
    return *value;
  }

  std::optional<Modality> required_modality() {
    const auto text = optional_string("modality");
    if (!text) {
      valid = false;
      return std::nullopt;
    }
    const auto modality = parse_modality(*text);
    if (!modality) {
      valid = false;
    }
    return modality;
  }

  std::optional<Relation> required_relation() {
    const auto text = optional_string("relation");
    if (!text) {
      valid = false;
      return std::nullopt;
    }
    const auto relation = parse_relation(*text);
    if (!relation) {
      valid = false;
    }
    return relation;
  }

  double confidence(const char* key, std::optional<double> fallback) {
    const auto entry = object.find(std::string(key));
    if (entry == object.end() || entry->is_null()) {
      if (!fallback) {
        valid = false;
        return 0.0;
      }
      return *fallback;
    }
    if (!entry->is_number()) {
      valid = false;
      return 0.0;
    }
    const double value = entry->get<double>();
    if (!(value >= 0.0 && value <= 1.0)) {
      valid = false;
      return 0.0;
    }
    return value;
  }

  bool optional_bool(const char* key, bool fallback) {
    const auto entry = object.find(std::string(key));
    if (entry == object.end() || entry->is_null()) {
      return fallback;
    }
    if (!entry->is_boolean()) {
      valid = false;
      return fallback;
    }
    return entry->get<bool>();
  }

  std::size_t optional_offset(const char* key, std::size_t fallback) {
    const auto entry = object.find(std::string(key));
    if (entry == object.end() || entry->is_null()) {
      return fallback;
    }
    if (!entry->is_number_integer()) {
      valid = false;
      return fallback;
    }
    if (entry->is_number_unsigned()) {
      return entry->get<std::size_t>();
    }
    const auto signed_value = entry->get<long long>();
    if (signed_value < 0) {
      valid = false;
      return fallback;
    }
    return static_cast<std::size_t>(signed_value);
  }

  std::optional<int> optional_year(const char* key) {
    const auto entry = object.find(std::string(key));
    if (entry == object.end() || entry->is_null()) {
      return std::nullopt;
    }
    if (!entry->is_number_integer()) {
      valid = false;
      return std::nullopt;
    }
    if (entry->is_number_unsigned()) {
      const auto value = entry->get<std::uint64_t>();
      if (value > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
        valid = false;
        return std::nullopt;
      }
      return static_cast<int>(value);
    }
    const auto value = entry->get<long long>();
    if (value < std::numeric_limits<int>::min() || value > std::numeric_limits<int>::max()) {
      valid = false;
      return std::nullopt;
    }
    return static_cast<int>(value);
  }

  std::vector<std::string> array_strings(const json& array) {
    std::vector<std::string> values;
    values.reserve(array.size());
    for (const auto& element : array) {
      if (!element.is_string()) {
        valid = false;
        return {};
      }
      values.push_back(element.get<std::string>());
    }
    return values;
  }

  std::vector<std::string> optional_strings(const char* key) {
    const auto entry = object.find(std::string(key));
    if (entry == object.end() || entry->is_null()) {
      return {};
    }
    if (!entry->is_array()) {
      valid = false;
      return {};
    }
    return array_strings(*entry);
  }

  std::vector<std::string> required_strings(const char* key) {
    const auto entry = object.find(std::string(key));
    if (entry == object.end() || !entry->is_array()) {
      valid = false;
      return {};
    }
    return array_strings(*entry);
  }

  std::optional<std::array<double, 4>> optional_bbox(const char* key) {
    const auto entry = object.find(std::string(key));
    if (entry == object.end() || entry->is_null()) {
      return std::nullopt;
    }
    if (!entry->is_array() || entry->size() != 4) {
      valid = false;
      return std::nullopt;
    }
    std::array<double, 4> box{};
    for (std::size_t index = 0; index < box.size(); ++index) {
      const auto& value = entry->at(index);
      if (!value.is_number()) {
        valid = false;
        return std::nullopt;
      }
      box[index] = value.get<double>();
    }
    return box;
  }

  Identifiers identifiers() {
    Identifiers result;
    const auto entry = object.find("identifiers");
    if (entry == object.end() || entry->is_null()) {
      return result;
    }
    if (!entry->is_object()) {
      valid = false;
      return result;
    }
    FieldReader nested{*entry, valid};
    result.isbn10 = nested.optional_string("isbn10");
    result.isbn13 = nested.optional_string("isbn13");
    result.open_library_work_id = nested.optional_string("openLibraryWorkId");
    result.worldcat_oclc = nested.optional_string("worldcatOclc");
    return result;
  }

  SignalSummary signal_summary() {
    SignalSummary result;
    const auto entry = object.find("signalSummary");
    if (entry == object.end() || entry->is_null()) {
      return result;
    }
    if (!entry->is_object()) {
      valid = false;
      return result;
    }
    FieldReader nested{*entry, valid};
    result.possession = nested.optional_bool("possession", false);
    result.engagement = nested.optional_bool("engagement", false);
    result.acquisition = nested.optional_bool("acquisition", false);
    return result;
  }

  std::vector<Evidence> evidence() {
    std::vector<Evidence> items;
    const auto entry = object.find("evidence");
    if (entry == object.end() || !entry->is_array() || entry->empty()) {
      valid = false;
      return items;
    }
    items.reserve(entry->size());
    for (const auto& element : *entry) {
      if (!element.is_object()) {
        valid = false;
        return {};
      }
      FieldReader nested{element, valid};
      Evidence item;
      item.modality = nested.required_modality().value_or(Modality::Text);
      item.source_dataset = nested.required_string("sourceDataset");
      item.source_ref = nested.required_string("sourceRef");
      item.relation = nested.required_relation().value_or(Relation::Other);
      item.location = nested.optional_string("location");
      item.excerpt = nested.optional_string("excerpt");
      item.bbox = nested.optional_bbox("bbox");
      item.confidence = nested.confidence("confidence", std::nullopt);
      item.verified = nested.optional_bool("verified", false);
      if (!valid) {
        return {};
      }
      items.push_back(std::move(item));
    }
    return items;
  }
};

json mention_json(const RawMention& mention) {
  json value;
  value["source_dataset"] = mention.source_dataset;
  value["document_id"] = mention.document_id;
  value["relation"] = to_string(mention.relation);
  value["raw_title"] = mention.raw_title ? json(*mention.raw_title) : json(nullptr);
  value["raw_author"] = mention.raw_author ? json(*mention.raw_author) : json(nullptr);
  value["isbn13"] = mention.isbn13 ? json(*mention.isbn13) : json(nullptr);
  value["isbn10"] = mention.isbn10 ? json(*mention.isbn10) : json(nullptr);
  value["excerpt"] = mention.excerpt;
  value["char_offset"] = mention.char_offset;
  value["confidence"] = mention.confidence;
  return value;
}

json evidence_json(const Evidence& evidence) {
  json value;
  value["modality"] = to_string(evidence.modality);
  value["sourceDataset"] = evidence.source_dataset;
  value["sourceRef"] = evidence.source_ref;
  value["relation"] = to_string(evidence.relation);
  value["location"] = evidence.location ? json(*evidence.location) : json(nullptr);
  value["excerpt"] = evidence.excerpt ? json(*evidence.excerpt) : json(nullptr);
  if (evidence.bbox) {
    value["bbox"] = json::array({
        (*evidence.bbox)[0],
        (*evidence.bbox)[1],
        (*evidence.bbox)[2],
        (*evidence.bbox)[3],
    });
  } else {
    value["bbox"] = nullptr;
  }
  value["confidence"] = evidence.confidence;
  value["verified"] = evidence.verified;
  return value;
}

json book_record_json(const BookRecord& record) {
  json value;
  value["id"] = record.id;
  value["title"] = record.title;
  value["authors"] = record.authors;
  value["publicationYear"] = record.publication_year ? json(*record.publication_year) : json(nullptr);
  value["editionNotes"] = record.edition_notes ? json(*record.edition_notes) : json(nullptr);

  json identifiers = json::object();
  if (record.identifiers.isbn10) {
    identifiers["isbn10"] = *record.identifiers.isbn10;
  }
  if (record.identifiers.isbn13) {
    identifiers["isbn13"] = *record.identifiers.isbn13;
  }
  if (record.identifiers.open_library_work_id) {
    identifiers["openLibraryWorkId"] = *record.identifiers.open_library_work_id;
  }
  if (record.identifiers.worldcat_oclc) {
    identifiers["worldcatOclc"] = *record.identifiers.worldcat_oclc;
  }
  value["identifiers"] = std::move(identifiers);

  value["subjects"] = record.subjects;

  json summary = json::object();
  summary["possession"] = record.signal_summary.possession;
  summary["engagement"] = record.signal_summary.engagement;
  summary["acquisition"] = record.signal_summary.acquisition;
  value["signalSummary"] = std::move(summary);

  json evidence = json::array();
  for (const auto& item : record.evidence) {
    evidence.push_back(evidence_json(item));
  }
  value["evidence"] = std::move(evidence);
  return value;
}

std::optional<BookRecord> book_record_from_json(const json& parsed) {
  if (!parsed.is_object()) {
    return std::nullopt;
  }
  bool valid = true;
  FieldReader fields{parsed, valid};
  BookRecord record;
  record.id = fields.required_string("id");
  record.title = fields.required_string("title");
  record.authors = fields.required_strings("authors");
  record.publication_year = fields.optional_year("publicationYear");
  record.edition_notes = fields.optional_string("editionNotes");
  record.identifiers = fields.identifiers();
  record.subjects = fields.optional_strings("subjects");
  record.signal_summary = fields.signal_summary();
  record.evidence = fields.evidence();
  if (!valid) {
    return std::nullopt;
  }
  return record;
}

std::optional<BookRecord> guarded_book_record_from_json(const json& parsed) {
  try {
    return book_record_from_json(parsed);
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

bool has_content(const std::string& line) {
  return line.find_first_not_of(" \t\r\n") != std::string::npos;
}

bool ensure_parent_directory(const std::filesystem::path& path) {
  const auto parent = path.parent_path();
  if (parent.empty()) {
    return true;
  }
  std::error_code error;
  std::filesystem::create_directories(parent, error);
  return !error;
}

std::filesystem::path temporary_path_for(const std::filesystem::path& path) {
  std::filesystem::path temporary = path;
  temporary += ".tmp";
  return temporary;
}

void discard_temporary(const std::filesystem::path& temporary) {
  std::error_code ignored;
  std::filesystem::remove(temporary, ignored);
}

bool commit_temporary(const std::filesystem::path& temporary, const std::filesystem::path& path) {
  std::error_code error;
  std::filesystem::rename(temporary, path, error);
  if (!error) {
    return true;
  }
  discard_temporary(temporary);
  return false;
}

}

std::string to_string(Modality modality) {
  for (const auto& [candidate, name] : kModalityNames) {
    if (candidate == modality) {
      return std::string(name);
    }
  }
  return "text";
}

std::optional<Modality> parse_modality(std::string_view value) {
  for (const auto& [modality, name] : kModalityNames) {
    if (name == value) {
      return modality;
    }
  }
  return std::nullopt;
}

std::string to_string(Relation relation) {
  for (const auto& [candidate, name] : kRelationNames) {
    if (candidate == relation) {
      return std::string(name);
    }
  }
  return "other";
}

std::optional<Relation> parse_relation(std::string_view value) {
  for (const auto& [relation, name] : kRelationNames) {
    if (name == value) {
      return relation;
    }
  }
  return std::nullopt;
}

std::string serialize_mention(const RawMention& mention) {
  return mention_json(mention).dump(-1, ' ', false, json::error_handler_t::replace);
}

std::optional<RawMention> deserialize_mention(std::string_view line) {
  try {
    const auto parsed = json::parse(line.begin(), line.end(), nullptr, false);
    if (parsed.is_discarded() || !parsed.is_object()) {
      return std::nullopt;
    }
    bool valid = true;
    FieldReader fields{parsed, valid};
    RawMention mention;
    mention.source_dataset = fields.required_string("source_dataset");
    mention.document_id = fields.required_string("document_id");
    mention.relation = fields.required_relation().value_or(Relation::Other);
    mention.raw_title = fields.optional_string("raw_title");
    mention.raw_author = fields.optional_string("raw_author");
    mention.isbn13 = fields.optional_string("isbn13");
    mention.isbn10 = fields.optional_string("isbn10");
    mention.excerpt = fields.optional_string("excerpt").value_or(std::string{});
    mention.char_offset = fields.optional_offset("char_offset", 0);
    mention.confidence = fields.confidence("confidence", 0.0);
    if (!valid) {
      return std::nullopt;
    }
    return mention;
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

std::string serialize_book_record(const BookRecord& record) {
  return book_record_json(record).dump(-1, ' ', false, json::error_handler_t::replace);
}

std::optional<BookRecord> deserialize_book_record(std::string_view line) {
  try {
    const auto parsed = json::parse(line.begin(), line.end(), nullptr, false);
    if (parsed.is_discarded()) {
      return std::nullopt;
    }
    return guarded_book_record_from_json(parsed);
  } catch (const std::exception&) {
    return std::nullopt;
  }
}

bool write_mentions_jsonl(const std::filesystem::path& path, const std::vector<RawMention>& mentions) {
  if (!ensure_parent_directory(path)) {
    return false;
  }
  const std::filesystem::path temporary = temporary_path_for(path);
  {
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) {
      return false;
    }
    for (const auto& mention : mentions) {
      out << serialize_mention(mention) << '\n';
    }
    out.close();
    if (!out.good()) {
      discard_temporary(temporary);
      return false;
    }
  }
  return commit_temporary(temporary, path);
}

std::vector<RawMention> read_mentions_jsonl(const std::filesystem::path& path) {
  std::vector<RawMention> mentions;
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return mentions;
  }
  std::string line;
  while (std::getline(in, line)) {
    if (!has_content(line)) {
      continue;
    }
    if (auto mention = deserialize_mention(line)) {
      mentions.push_back(std::move(*mention));
    }
  }
  return mentions;
}

bool write_catalog_json(const std::filesystem::path& path, const std::vector<BookRecord>& records) {
  if (!ensure_parent_directory(path)) {
    return false;
  }
  json array = json::array();
  for (const auto& record : records) {
    array.push_back(book_record_json(record));
  }
  const std::filesystem::path temporary = temporary_path_for(path);
  {
    std::ofstream out(temporary, std::ios::binary | std::ios::trunc);
    if (!out) {
      return false;
    }
    out << array.dump(2, ' ', false, json::error_handler_t::replace) << '\n';
    out.close();
    if (!out.good()) {
      discard_temporary(temporary);
      return false;
    }
  }
  return commit_temporary(temporary, path);
}

std::vector<BookRecord> read_catalog_json(const std::filesystem::path& path) {
  std::vector<BookRecord> records;
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    return records;
  }
  const std::string text{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
  const auto parsed = json::parse(text.begin(), text.end(), nullptr, false);
  if (parsed.is_discarded() || !parsed.is_array()) {
    return records;
  }
  records.reserve(parsed.size());
  for (const auto& element : parsed) {
    if (auto record = guarded_book_record_from_json(element)) {
      records.push_back(std::move(*record));
    }
  }
  return records;
}

}
