#include "epstein_library/jsonl.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

namespace {

int failures = 0;
int checks = 0;

void check(bool condition, const std::string& name) {
  ++checks;
  if (!condition) {
    ++failures;
    std::cerr << "FAIL " << name << '\n';
  }
}

bool close(double left, double right) {
  return std::abs(left - right) <= 1e-9;
}

el::RawMention full_mention() {
  el::RawMention mention;
  mention.source_dataset = "epstein-emails";
  mention.document_id = "EFTA-2019-0042";
  mention.relation = el::Relation::EmailRecommendation;
  mention.raw_title = "The Diving Bell and the Butterfly";
  mention.raw_author = "Jean-Dominique Bauby";
  mention.isbn13 = "9780375703413";
  mention.isbn10 = "0375703416";
  mention.excerpt = "You must read \"The Diving Bell\" - it is extraordinary.";
  mention.char_offset = 4812;
  mention.confidence = 0.91;
  return mention;
}

el::RawMention bare_mention() {
  el::RawMention mention;
  mention.source_dataset = "rare-book-invoices";
  mention.document_id = "invoice-881";
  mention.relation = el::Relation::RareBookInvoice;
  mention.excerpt = "Lot 214: Birds of the West Indies";
  mention.confidence = 0.33;
  return mention;
}

el::BookRecord full_record() {
  el::BookRecord record;
  record.id = "openlibrary:OL27448W";
  record.title = "The Diving Bell and the Butterfly";
  record.authors = {"Jean-Dominique Bauby"};
  record.publication_year = 1997;
  record.edition_notes = "First English edition";
  record.identifiers.isbn10 = "0375703416";
  record.identifiers.isbn13 = "9780375703413";
  record.identifiers.open_library_work_id = "OL27448W";
  record.identifiers.worldcat_oclc = "35945616";
  record.subjects = {"Biography", "Memoir"};
  record.signal_summary.possession = true;
  record.signal_summary.engagement = true;
  record.signal_summary.acquisition = false;

  el::Evidence shelf;
  shelf.modality = el::Modality::Vision;
  shelf.source_dataset = "shelf-photos";
  shelf.source_ref = "IMG_4471_spines.jpg";
  shelf.relation = el::Relation::ShelfPhoto;
  shelf.location = "Palm Beach";
  shelf.excerpt = "DIVING BELL BAUBY";
  shelf.bbox = std::array<double, 4>{0.125, 0.25, 0.5, 0.625};
  shelf.confidence = 0.93;
  shelf.verified = true;

  el::Evidence order;
  order.modality = el::Modality::Text;
  order.source_dataset = "amazon-orders";
  order.source_ref = "order-114-556";
  order.relation = el::Relation::AmazonOrder;
  order.excerpt = "1 The Diving Bell and the Butterfly";
  order.confidence = 0.61;
  order.verified = false;

  record.evidence = {shelf, order};
  return record;
}

el::BookRecord minimal_record() {
  el::BookRecord record;
  record.id = "local:nocturnes";
  record.title = "Nocturnes";
  record.authors = {"Kazuo Ishiguro"};

  el::Evidence memo;
  memo.modality = el::Modality::Text;
  memo.source_dataset = "memos";
  memo.source_ref = "memo-12";
  memo.relation = el::Relation::Memo;
  memo.confidence = 0.4;
  record.evidence = {memo};
  return record;
}

bool same_bbox(const std::optional<std::array<double, 4>>& left, const std::optional<std::array<double, 4>>& right) {
  if (left.has_value() != right.has_value()) {
    return false;
  }
  if (!left) {
    return true;
  }
  for (std::size_t index = 0; index < left->size(); ++index) {
    if (!close((*left)[index], (*right)[index])) {
      return false;
    }
  }
  return true;
}

bool same_mention(const el::RawMention& left, const el::RawMention& right) {
  return left.source_dataset == right.source_dataset &&
         left.document_id == right.document_id &&
         left.relation == right.relation &&
         left.raw_title == right.raw_title &&
         left.raw_author == right.raw_author &&
         left.isbn13 == right.isbn13 &&
         left.isbn10 == right.isbn10 &&
         left.excerpt == right.excerpt &&
         left.char_offset == right.char_offset &&
         close(left.confidence, right.confidence);
}

bool same_evidence(const el::Evidence& left, const el::Evidence& right) {
  return left.modality == right.modality &&
         left.source_dataset == right.source_dataset &&
         left.source_ref == right.source_ref &&
         left.relation == right.relation &&
         left.location == right.location &&
         left.excerpt == right.excerpt &&
         same_bbox(left.bbox, right.bbox) &&
         close(left.confidence, right.confidence) &&
         left.verified == right.verified;
}

bool same_identifiers(const el::Identifiers& left, const el::Identifiers& right) {
  return left.isbn10 == right.isbn10 &&
         left.isbn13 == right.isbn13 &&
         left.open_library_work_id == right.open_library_work_id &&
         left.worldcat_oclc == right.worldcat_oclc;
}

bool same_record(const el::BookRecord& left, const el::BookRecord& right) {
  if (left.id != right.id || left.title != right.title || left.authors != right.authors) {
    return false;
  }
  if (left.publication_year != right.publication_year || left.edition_notes != right.edition_notes) {
    return false;
  }
  if (!same_identifiers(left.identifiers, right.identifiers)) {
    return false;
  }
  if (left.subjects != right.subjects) {
    return false;
  }
  if (left.signal_summary.possession != right.signal_summary.possession ||
      left.signal_summary.engagement != right.signal_summary.engagement ||
      left.signal_summary.acquisition != right.signal_summary.acquisition) {
    return false;
  }
  if (left.evidence.size() != right.evidence.size()) {
    return false;
  }
  for (std::size_t index = 0; index < left.evidence.size(); ++index) {
    if (!same_evidence(left.evidence[index], right.evidence[index])) {
      return false;
    }
  }
  return true;
}

std::vector<std::string> keys_of(const nlohmann::json& object) {
  std::vector<std::string> keys;
  for (auto entry = object.begin(); entry != object.end(); ++entry) {
    keys.push_back(entry.key());
  }
  std::sort(keys.begin(), keys.end());
  return keys;
}

std::string read_text(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string{std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

void write_text(const std::filesystem::path& path, const std::string& text) {
  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  out << text;
}

std::string unique_suffix() {
  std::random_device device;
  std::mt19937_64 generator(device());
  std::uniform_int_distribution<unsigned long long> distribution;
  std::ostringstream text;
  text << std::hex << std::setw(16) << std::setfill('0') << distribution(generator);
  return text.str();
}

struct TempDirectory {
  std::filesystem::path path = std::filesystem::temp_directory_path() / ("el-jsonl-test-" + unique_suffix());

  TempDirectory() {
    std::filesystem::remove_all(path);
    std::filesystem::create_directories(path);
  }

  ~TempDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path, error);
  }

  TempDirectory(const TempDirectory&) = delete;
  TempDirectory& operator=(const TempDirectory&) = delete;
};

void test_modality_names() {
  check(el::jsonl::to_string(el::Modality::Text) == "text", "to_string(Text) is text");
  check(el::jsonl::to_string(el::Modality::Vision) == "vision", "to_string(Vision) is vision");

  const auto text = el::jsonl::parse_modality("text");
  check(text.has_value() && *text == el::Modality::Text, "parse_modality(text) is Text");
  const auto vision = el::jsonl::parse_modality("vision");
  check(vision.has_value() && *vision == el::Modality::Vision, "parse_modality(vision) is Vision");

  check(!el::jsonl::parse_modality("Text").has_value(), "parse_modality rejects Text");
  check(!el::jsonl::parse_modality("VISION").has_value(), "parse_modality rejects VISION");
  check(!el::jsonl::parse_modality("textual").has_value(), "parse_modality rejects textual");
  check(!el::jsonl::parse_modality("vision ").has_value(), "parse_modality rejects trailing space");
  check(!el::jsonl::parse_modality("").has_value(), "parse_modality rejects empty");
}

void test_relation_names() {
  const std::array<std::pair<el::Relation, std::string_view>, 9> expected{{
      {el::Relation::ShelfPhoto, "shelf_photo"},
      {el::Relation::AmazonOrder, "amazon_order"},
      {el::Relation::RareBookInvoice, "rare_book_invoice"},
      {el::Relation::ShippingManifest, "shipping_manifest"},
      {el::Relation::EmailMention, "email_mention"},
      {el::Relation::EmailRecommendation, "email_recommendation"},
      {el::Relation::Memo, "memo"},
      {el::Relation::Manuscript, "manuscript"},
      {el::Relation::Other, "other"},
  }};

  std::vector<std::string> names;
  for (const auto& [relation, name] : expected) {
    check(el::jsonl::to_string(relation) == std::string(name), "to_string matches schema for " + std::string(name));
    const auto parsed = el::jsonl::parse_relation(name);
    check(parsed.has_value() && *parsed == relation, "parse_relation round-trips " + std::string(name));
    names.push_back(std::string(name));
  }

  std::sort(names.begin(), names.end());
  check(std::adjacent_find(names.begin(), names.end()) == names.end(), "relation names are distinct");

  for (const std::string_view unknown : {"Shelf Photo", "shelf photo", "ShelfPhoto", "shelfPhoto", "OTHER", "other ", "", "receipt"}) {
    check(!el::jsonl::parse_relation(unknown).has_value(), "parse_relation rejects " + std::string(unknown));
  }
}

void test_mention_all_fields_round_trip() {
  const auto mention = full_mention();
  const std::string line = el::jsonl::serialize_mention(mention);

  check(line.find('\n') == std::string::npos, "serialize_mention stays on one line");
  check(line.find('\r') == std::string::npos, "serialize_mention has no carriage return");
  check(nlohmann::json::accept(line), "serialize_mention emits valid JSON");

  const auto parsed = nlohmann::json::parse(line);
  const std::vector<std::string> expected_keys{
      "char_offset", "confidence", "document_id", "excerpt", "isbn10", "isbn13",
      "raw_author", "raw_title", "relation", "source_dataset"};
  check(parsed.is_object(), "serialize_mention emits an object");
  check(keys_of(parsed) == expected_keys, "serialize_mention keys match the contract");
  check(parsed["source_dataset"] == "epstein-emails", "mention stores source_dataset");
  check(parsed["document_id"] == "EFTA-2019-0042", "mention stores document_id");
  check(parsed["relation"] == "email_recommendation", "mention stores relation as snake_case");
  check(parsed["raw_title"] == "The Diving Bell and the Butterfly", "mention stores raw_title");
  check(parsed["raw_author"] == "Jean-Dominique Bauby", "mention stores raw_author");
  check(parsed["isbn13"] == "9780375703413", "mention stores isbn13");
  check(parsed["isbn10"] == "0375703416", "mention stores isbn10");
  check(parsed["excerpt"] == "You must read \"The Diving Bell\" - it is extraordinary.", "mention stores excerpt");
  check(parsed["char_offset"] == 4812, "mention stores char_offset");
  check(close(parsed["confidence"].get<double>(), 0.91), "mention stores confidence");

  const auto round_trip = el::jsonl::deserialize_mention(line);
  check(round_trip.has_value(), "deserialize_mention accepts serialized output");
  check(round_trip.has_value() && same_mention(*round_trip, mention), "mention round-trips every field");
}

void test_mention_without_optionals_round_trip() {
  const auto mention = bare_mention();
  const std::string line = el::jsonl::serialize_mention(mention);
  const auto parsed = nlohmann::json::parse(line);

  check(parsed["raw_title"].is_null(), "absent raw_title serializes as null");
  check(parsed["raw_author"].is_null(), "absent raw_author serializes as null");
  check(parsed["isbn13"].is_null(), "absent isbn13 serializes as null");
  check(parsed["isbn10"].is_null(), "absent isbn10 serializes as null");

  const auto round_trip = el::jsonl::deserialize_mention(line);
  check(round_trip.has_value(), "deserialize_mention accepts output without optionals");
  check(round_trip.has_value() && same_mention(*round_trip, mention), "mention without optionals round-trips");
  check(round_trip.has_value() && !round_trip->raw_title.has_value(), "missing raw_title stays empty");
  check(round_trip.has_value() && !round_trip->raw_author.has_value(), "missing raw_author stays empty");
  check(round_trip.has_value() && !round_trip->isbn13.has_value(), "missing isbn13 stays empty");
  check(round_trip.has_value() && !round_trip->isbn10.has_value(), "missing isbn10 stays empty");
}

void test_mention_reads_required_fields_only() {
  const std::string line = R"json({"source_dataset":"receipts","document_id":"r-7","relation":"rare_book_invoice"})json";
  const auto mention = el::jsonl::deserialize_mention(line);
  check(mention.has_value(), "deserialize_mention accepts three required fields");
  check(mention.has_value() && mention->source_dataset == "receipts", "required source_dataset is read");
  check(mention.has_value() && mention->document_id == "r-7", "required document_id is read");
  check(mention.has_value() && mention->relation == el::Relation::RareBookInvoice, "required relation is read");
  check(mention.has_value() && mention->excerpt.empty(), "missing excerpt is empty");
  check(mention.has_value() && mention->char_offset == 0, "missing char_offset is zero");
  check(mention.has_value() && close(mention->confidence, 0.0), "missing confidence is zero");
}

void test_mention_accepts_unknown_keys() {
  const std::string line = R"json({"source_dataset":"memos","document_id":"m-9","relation":"memo","novel_field":{"nested":true}})json";
  const auto mention = el::jsonl::deserialize_mention(line);
  check(mention.has_value(), "deserialize_mention ignores unknown keys");
  check(mention.has_value() && mention->document_id == "m-9", "unknown keys leave required fields intact");
}

void test_mention_rejects_malformed() {
  const std::vector<std::string> lines{
      "",
      "not json",
      "{",
      "[]",
      "null",
      R"json({"document_id":"d","relation":"memo"})json",
      R"json({"source_dataset":"s","relation":"memo"})json",
      R"json({"source_dataset":"s","document_id":"d"})json",
      R"json({"source_dataset":null,"document_id":"d","relation":"memo"})json",
      R"json({"source_dataset":"s","document_id":"d","relation":"Shelf Photo"})json",
      R"json({"source_dataset":7,"document_id":"d","relation":"memo"})json",
      R"json({"source_dataset":"s","document_id":"d","relation":"memo","raw_title":42})json",
      R"json({"source_dataset":"s","document_id":"d","relation":"memo","confidence":"high"})json",
      R"json({"source_dataset":"s","document_id":"d","relation":"memo","char_offset":"later"})json",
      R"json({"source_dataset":"s","document_id":"d","relation":"memo","char_offset":-3})json",
      R"json({"source_dataset":"s","document_id":"d","relation":"memo","confidence":0.5} trailing)json",
  };

  const auto rejects = [](const std::string& line) {
    try {
      return !el::jsonl::deserialize_mention(line).has_value();
    } catch (const std::exception&) {
      return false;
    }
  };

  for (const auto& line : lines) {
    check(rejects(line), "deserialize_mention rejects " + line);
  }
}

void test_book_record_round_trip() {
  const auto record = full_record();
  const std::string line = el::jsonl::serialize_book_record(record);

  check(line.find('\n') == std::string::npos, "serialize_book_record stays on one line");
  check(nlohmann::json::accept(line), "serialize_book_record emits valid JSON");

  const auto parsed = nlohmann::json::parse(line);
  const std::vector<std::string> expected_keys{
      "authors", "editionNotes", "evidence", "id", "identifiers",
      "publicationYear", "signalSummary", "subjects", "title"};
  check(keys_of(parsed) == expected_keys, "book record keys match the schema");

  check(parsed["id"] == "openlibrary:OL27448W", "book record stores id");
  check(parsed["title"] == "The Diving Bell and the Butterfly", "book record stores title");
  check(parsed["authors"] == nlohmann::json::array({"Jean-Dominique Bauby"}), "book record stores authors");
  check(parsed["publicationYear"] == 1997, "book record stores publicationYear");
  check(parsed["editionNotes"] == "First English edition", "book record stores editionNotes");

  const std::vector<std::string> identifier_keys{"isbn10", "isbn13", "openLibraryWorkId", "worldcatOclc"};
  check(keys_of(parsed["identifiers"]) == identifier_keys, "identifiers use schema key names");
  check(parsed["identifiers"]["isbn13"] == "9780375703413", "identifiers store isbn13");
  check(parsed["identifiers"]["openLibraryWorkId"] == "OL27448W", "identifiers store openLibraryWorkId");
  check(parsed["identifiers"]["worldcatOclc"] == "35945616", "identifiers store worldcatOclc");

  check(parsed["subjects"] == nlohmann::json::array({"Biography", "Memoir"}), "book record stores subjects");
  check(parsed["signalSummary"]["possession"] == true, "signalSummary stores possession");
  check(parsed["signalSummary"]["engagement"] == true, "signalSummary stores engagement");
  check(parsed["signalSummary"]["acquisition"] == false, "signalSummary stores acquisition");

  check(parsed["evidence"].is_array() && parsed["evidence"].size() == 2, "book record stores every evidence entry");
  const std::vector<std::string> evidence_keys{
      "bbox", "confidence", "excerpt", "location", "modality",
      "relation", "sourceDataset", "sourceRef", "verified"};
  check(keys_of(parsed["evidence"][0]) == evidence_keys, "evidence uses schema key names");
  check(parsed["evidence"][0]["modality"] == "vision", "evidence stores modality as text");
  check(parsed["evidence"][0]["relation"] == "shelf_photo", "evidence stores relation as snake_case");
  check(parsed["evidence"][0]["sourceDataset"] == "shelf-photos", "evidence stores sourceDataset");
  check(parsed["evidence"][0]["sourceRef"] == "IMG_4471_spines.jpg", "evidence stores sourceRef");
  check(parsed["evidence"][0]["location"] == "Palm Beach", "evidence stores location");
  check(parsed["evidence"][0]["verified"] == true, "evidence stores verified");
  check(parsed["evidence"][0]["bbox"].is_array() && parsed["evidence"][0]["bbox"].size() == 4, "evidence stores a four value bbox");
  check(close(parsed["evidence"][0]["bbox"][0].get<double>(), 0.125), "evidence stores bbox left");
  check(close(parsed["evidence"][0]["bbox"][3].get<double>(), 0.625), "evidence stores bbox bottom");
  check(parsed["evidence"][1]["modality"] == "text", "second evidence stores modality");
  check(parsed["evidence"][1]["bbox"].is_null(), "absent bbox serializes as null");
  check(parsed["evidence"][1]["location"].is_null(), "absent location serializes as null");
  check(close(parsed["evidence"][1]["confidence"].get<double>(), 0.61), "second evidence stores confidence");

  const auto round_trip = el::jsonl::deserialize_book_record(line);
  check(round_trip.has_value(), "deserialize_book_record accepts serialized output");
  check(round_trip.has_value() && same_record(*round_trip, record), "book record round-trips every field");
}

void test_book_record_defaults() {
  const auto record = minimal_record();
  const std::string line = el::jsonl::serialize_book_record(record);
  const auto parsed = nlohmann::json::parse(line);

  check(parsed["publicationYear"].is_null(), "absent publicationYear serializes as null");
  check(parsed["editionNotes"].is_null(), "absent editionNotes serializes as null");
  check(parsed["identifiers"].is_object() && parsed["identifiers"].empty(), "absent identifiers serialize as an empty object");
  check(parsed["subjects"].is_array() && parsed["subjects"].empty(), "absent subjects serialize as an empty array");
  check(parsed["signalSummary"]["possession"] == false, "absent possession is false");

  const auto round_trip = el::jsonl::deserialize_book_record(line);
  check(round_trip.has_value(), "deserialize_book_record accepts a minimal record");
  check(round_trip.has_value() && same_record(*round_trip, record), "minimal book record round-trips");
  check(round_trip.has_value() && !round_trip->publication_year.has_value(), "missing publicationYear stays empty");
  check(round_trip.has_value() && !round_trip->identifiers.isbn13.has_value(), "missing isbn13 stays empty");
  check(round_trip.has_value() && !round_trip->evidence[0].bbox.has_value(), "missing bbox stays empty");
  check(round_trip.has_value() && !round_trip->evidence[0].verified, "missing verified is false");
}

void test_book_record_reads_schema_defaults() {
  const std::string line =
      R"json({"id":"local-1","title":"Nocturnes","authors":["Kazuo Ishiguro"],"identifiers":{"isbn13":"9780571245000"},"signalSummary":{"engagement":true},"evidence":[{"modality":"text","sourceDataset":"memos","sourceRef":"memo-12","relation":"memo","confidence":0.4}]})json";
  const auto record = el::jsonl::deserialize_book_record(line);
  check(record.has_value(), "deserialize_book_record accepts schema required fields");
  check(record.has_value() && !record->publication_year.has_value(), "omitted publicationYear is empty");
  check(record.has_value() && !record->edition_notes.has_value(), "omitted editionNotes is empty");
  check(record.has_value() && record->subjects.empty(), "omitted subjects are empty");
  check(record.has_value() && !record->signal_summary.possession, "omitted possession is false");
  check(record.has_value() && record->signal_summary.engagement, "present engagement is true");
  check(record.has_value() && !record->signal_summary.acquisition, "omitted acquisition is false");
  check(record.has_value() && record->evidence.size() == 1, "evidence entry is read");
  check(record.has_value() && record->evidence[0].bbox == std::nullopt, "omitted bbox is empty");
}

void test_book_record_rejects_malformed() {
  const std::vector<std::string> lines{
      "",
      "not json",
      "[",
      "{}",
      R"json({"title":"T","authors":[],"evidence":[]})json",
      R"json({"id":"x","authors":[],"evidence":[]})json",
      R"json({"id":"x","title":"T","evidence":[]})json",
      R"json({"id":"x","title":"T","authors":["a"]})json",
      R"json({"id":"x","title":"T","authors":[7],"evidence":[]})json",
      R"json({"id":"x","title":"T","authors":[],"publicationYear":"1997","evidence":[]})json",
      R"json({"id":"x","title":"T","authors":[],"subjects":"Memoir","evidence":[]})json",
      R"json({"id":"x","title":"T","authors":[],"evidence":[{"sourceDataset":"s","sourceRef":"r","relation":"memo","confidence":0.5}]})json",
      R"json({"id":"x","title":"T","authors":[],"evidence":[{"modality":"audio","sourceDataset":"s","sourceRef":"r","relation":"memo","confidence":0.5}]})json",
      R"json({"id":"x","title":"T","authors":[],"evidence":[{"modality":"text","sourceDataset":"s","sourceRef":"r","relation":"gift","confidence":0.5}]})json",
      R"json({"id":"x","title":"T","authors":[],"evidence":[{"modality":"text","sourceDataset":"s","sourceRef":"r","relation":"memo"}]})json",
      R"json({"id":"x","title":"T","authors":[],"evidence":[{"modality":"text","sourceDataset":"s","sourceRef":"r","relation":"memo","confidence":0.5,"bbox":[0.1,0.2,0.3]}]})json",
      R"json({"id":"x","title":"T","authors":[],"evidence":[{"modality":"text","sourceDataset":"s","sourceRef":"r","relation":"memo","confidence":0.5,"verified":"yes"}]})json",
  };

  const auto rejects = [](const std::string& line) {
    try {
      return !el::jsonl::deserialize_book_record(line).has_value();
    } catch (const std::exception&) {
      return false;
    }
  };

  for (const auto& line : lines) {
    check(rejects(line), "deserialize_book_record rejects " + line);
  }
}

void test_mention_file_round_trip() {
  TempDirectory directory;
  const auto path = directory.path / "nested" / "deeper" / "mentions.jsonl";
  const std::vector<el::RawMention> mentions{full_mention(), bare_mention()};

  check(el::jsonl::write_mentions_jsonl(path, mentions), "write_mentions_jsonl creates parent directories");
  check(std::filesystem::exists(path), "write_mentions_jsonl writes the file");

  const std::string text = read_text(path);
  std::vector<std::string> lines;
  std::istringstream stream(text);
  std::string line;
  while (std::getline(stream, line)) {
    lines.push_back(line);
  }
  check(lines.size() == 2, "write_mentions_jsonl writes one line per mention");
  check(lines.size() == 2 && nlohmann::json::accept(lines[0]) && nlohmann::json::accept(lines[1]), "each written line is JSON");

  const auto read_back = el::jsonl::read_mentions_jsonl(path);
  check(read_back.size() == 2, "read_mentions_jsonl reads every mention");
  check(read_back.size() == 2 && same_mention(read_back[0], mentions[0]), "first mention survives the file round trip");
  check(read_back.size() == 2 && same_mention(read_back[1], mentions[1]), "second mention survives the file round trip");
}

void test_mention_file_skips_blank_and_malformed_lines() {
  TempDirectory directory;
  const auto path = directory.path / "mixed.jsonl";
  write_text(path,
             "\n"
             "   \n"
             R"json({"source_dataset":"memos","document_id":"memo-1","relation":"memo"})json" "\n"
             "not json\n"
             R"json({"source_dataset":"memos","relation":"memo"})json" "\n"
             "\n");

  const auto mentions = el::jsonl::read_mentions_jsonl(path);
  check(mentions.size() == 1, "read_mentions_jsonl skips blank and malformed lines");
  check(mentions.size() == 1 && mentions[0].document_id == "memo-1", "read_mentions_jsonl keeps the valid line");
}

void test_mention_file_edges() {
  TempDirectory directory;
  const auto path = directory.path / "empty.jsonl";

  check(el::jsonl::write_mentions_jsonl(path, {}), "write_mentions_jsonl writes an empty file");
  check(read_text(path).empty(), "empty mention file has no bytes");
  check(el::jsonl::read_mentions_jsonl(path).empty(), "empty mention file reads as no mentions");
  check(el::jsonl::read_mentions_jsonl(directory.path / "absent.jsonl").empty(), "missing mention file reads as no mentions");

  const auto rewritten = directory.path / "rewritten.jsonl";
  check(el::jsonl::write_mentions_jsonl(rewritten, {full_mention()}), "write_mentions_jsonl writes a first file");
  check(el::jsonl::write_mentions_jsonl(rewritten, {bare_mention()}), "write_mentions_jsonl replaces an existing file");
  const auto rewritten_mentions = el::jsonl::read_mentions_jsonl(rewritten);
  check(rewritten_mentions.size() == 1, "rewritten file holds one mention");
  check(rewritten_mentions.size() == 1 && rewritten_mentions[0].document_id == "invoice-881", "rewritten file holds the new mention");

  const auto blocker = directory.path / "blocker";
  write_text(blocker, "x");
  check(!el::jsonl::write_mentions_jsonl(blocker / "mentions.jsonl", {full_mention()}),
        "write_mentions_jsonl refuses a parent path that is a regular file");
}

void test_catalog_file_round_trip() {
  TempDirectory directory;
  const auto path = directory.path / "catalog" / "books.json";
  const std::vector<el::BookRecord> records{full_record(), minimal_record()};

  check(el::jsonl::write_catalog_json(path, records), "write_catalog_json creates parent directories");
  check(std::filesystem::exists(path), "write_catalog_json writes the file");

  const std::string text = read_text(path);
  check(!text.empty() && text.front() == '[', "catalog is a JSON array");
  check(text.find("\n  {") != std::string::npos, "catalog objects are indented by two spaces");
  check(text.find("\n    \"id\"") != std::string::npos, "catalog keys are indented by four spaces");
  check(text.find("\n      \"isbn13\"") != std::string::npos, "nested catalog keys are indented by six spaces");

  const auto parsed = nlohmann::json::parse(text);
  check(parsed.is_array() && parsed.size() == 2, "catalog holds every record");
  check(parsed[0]["title"] == "The Diving Bell and the Butterfly", "catalog stores the first title");

  const auto read_back = el::jsonl::read_catalog_json(path);
  check(read_back.size() == 2, "read_catalog_json reads every record");
  check(read_back.size() == 2 && same_record(read_back[0], records[0]), "first record survives the catalog round trip");
  check(read_back.size() == 2 && same_record(read_back[1], records[1]), "second record survives the catalog round trip");
}

void test_catalog_file_edges() {
  TempDirectory directory;
  const auto path = directory.path / "catalog.json";

  check(el::jsonl::write_catalog_json(path, {}), "write_catalog_json writes an empty array");
  check(read_text(path) == "[]\n", "empty catalog is an empty array");
  check(el::jsonl::read_catalog_json(path).empty(), "empty catalog reads as no records");
  check(el::jsonl::read_catalog_json(directory.path / "absent.json").empty(), "missing catalog reads as no records");

  write_text(path,
             R"json([{"id":"local-2","title":"A","authors":[],"evidence":[{"modality":"text","sourceDataset":"memos","sourceRef":"memo-1","relation":"memo","confidence":0.5}]},7,{"id":"broken"}])json");
  const auto mixed = el::jsonl::read_catalog_json(path);
  check(mixed.size() == 1, "read_catalog_json skips malformed entries");
  check(mixed.size() == 1 && mixed[0].id == "local-2", "read_catalog_json keeps the valid entry");

  write_text(path,
             R"json({"id":"local-3","title":"B","authors":[],"evidence":[{"modality":"text","sourceDataset":"memos","sourceRef":"memo-1","relation":"memo","confidence":0.5}]})json");
  check(el::jsonl::read_catalog_json(path).empty(), "read_catalog_json rejects a top level object");

  write_text(path, "not json");
  check(el::jsonl::read_catalog_json(path).empty(), "read_catalog_json rejects unparseable text");

  const auto blocker = directory.path / "blocker";
  write_text(blocker, "x");
  check(!el::jsonl::write_catalog_json(blocker / "books.json", {full_record()}),
        "write_catalog_json refuses a parent path that is a regular file");
}

void test_invalid_utf8_is_replaced() {
  el::RawMention mention = bare_mention();
  mention.excerpt = std::string("\xFF\xFE invalid", 10);

  std::string line;
  bool threw = false;
  try {
    line = el::jsonl::serialize_mention(mention);
  } catch (const std::exception&) {
    threw = true;
  }
  check(!threw, "serialize_mention does not throw on invalid UTF-8");
  check(!line.empty() && nlohmann::json::accept(line), "serialize_mention emits valid JSON after replacement");
  check(line.find("\xEF\xBF\xBD") != std::string::npos, "serialize_mention replaces invalid UTF-8 with U+FFFD");

  const auto mention_round_trip = el::jsonl::deserialize_mention(line);
  check(mention_round_trip.has_value() && mention_round_trip->excerpt.find('\xFF') == std::string::npos,
        "mention output no longer carries the invalid byte");

  el::BookRecord record = minimal_record();
  record.title = std::string("Bad \xC3\x28 title");
  std::string record_line;
  threw = false;
  try {
    record_line = el::jsonl::serialize_book_record(record);
  } catch (const std::exception&) {
    threw = true;
  }
  check(!threw, "serialize_book_record does not throw on invalid UTF-8");
  check(!record_line.empty() && nlohmann::json::accept(record_line),
        "serialize_book_record emits valid JSON after replacement");
  check(record_line.find("\xEF\xBF\xBD") != std::string::npos,
        "serialize_book_record replaces invalid UTF-8 with U+FFFD");

  TempDirectory directory;
  const auto mentions_path = directory.path / "invalid-utf8.jsonl";
  check(el::jsonl::write_mentions_jsonl(mentions_path, {mention}), "write_mentions_jsonl writes invalid UTF-8 safely");
  check(nlohmann::json::accept(read_text(mentions_path)), "mention file holds valid JSON");
  const auto mentions = el::jsonl::read_mentions_jsonl(mentions_path);
  check(mentions.size() == 1 && mentions[0].excerpt.find('\xFF') == std::string::npos,
        "mention file round trip replaces the invalid byte");

  const auto catalog_path = directory.path / "invalid-utf8.json";
  check(el::jsonl::write_catalog_json(catalog_path, {record}), "write_catalog_json writes invalid UTF-8 safely");
  const std::string catalog = read_text(catalog_path);
  check(nlohmann::json::accept(catalog), "catalog file holds valid JSON");
  check(catalog.find("\xEF\xBF\xBD") != std::string::npos, "catalog file carries the replacement character");
}

void test_mention_rejects_invalid_confidence() {
  const std::vector<std::string> out_of_range{
      R"json({"source_dataset":"s","document_id":"d","relation":"memo","confidence":1.5})json",
      R"json({"source_dataset":"s","document_id":"d","relation":"memo","confidence":-0.5})json",
      R"json({"source_dataset":"s","document_id":"d","relation":"memo","confidence":1e308})json",
  };
  for (const auto& line : out_of_range) {
    check(!el::jsonl::deserialize_mention(line).has_value(), "deserialize_mention rejects " + line);
  }

  const auto low = el::jsonl::deserialize_mention(
      R"json({"source_dataset":"s","document_id":"d","relation":"memo","confidence":0})json");
  check(low.has_value() && close(low->confidence, 0.0), "deserialize_mention accepts confidence 0");
  const auto high = el::jsonl::deserialize_mention(
      R"json({"source_dataset":"s","document_id":"d","relation":"memo","confidence":1})json");
  check(high.has_value() && close(high->confidence, 1.0), "deserialize_mention accepts confidence 1");
}

void test_book_record_rejects_invalid_year_and_confidence() {
  const std::string evidence =
      R"json([{"modality":"text","sourceDataset":"memos","sourceRef":"memo-1","relation":"memo","confidence":0.5}])json";
  const auto with_year = [&evidence](const std::string& year) {
    return R"json({"id":"local-9","title":"T","authors":["a"],"publicationYear":)json" + year +
           R"json(,"evidence":)json" + evidence + "}";
  };
  check(!el::jsonl::deserialize_book_record(with_year("18446744073709551615")).has_value(),
        "deserialize_book_record rejects UINT64_MAX as a publicationYear");
  check(!el::jsonl::deserialize_book_record(with_year("4294967296")).has_value(),
        "deserialize_book_record rejects a year above INT_MAX");
  check(!el::jsonl::deserialize_book_record(with_year("2147483648")).has_value(),
        "deserialize_book_record rejects INT_MAX plus one");
  check(!el::jsonl::deserialize_book_record(with_year("-2147483649")).has_value(),
        "deserialize_book_record rejects a year below INT_MIN");
  const auto accepted = el::jsonl::deserialize_book_record(with_year("1997"));
  check(accepted.has_value() && accepted->publication_year == 1997, "deserialize_book_record accepts a normal year");
  const auto latest = el::jsonl::deserialize_book_record(with_year("2147483647"));
  check(latest.has_value() && latest->publication_year == 2147483647,
        "deserialize_book_record accepts the largest signed year");

  const std::string base =
      R"json({"id":"local-9","title":"T","authors":["a"],"evidence":[{"modality":"text","sourceDataset":"memos","sourceRef":"memo-1","relation":"memo","confidence":)json";
  const std::string tail = R"json(}]})json";
  for (const std::string value : {"1.5", "-0.5", "1e308"}) {
    check(!el::jsonl::deserialize_book_record(base + value + tail).has_value(),
          "deserialize_book_record rejects evidence confidence " + value);
  }
  check(el::jsonl::deserialize_book_record(base + "1" + tail).has_value(),
        "deserialize_book_record accepts evidence confidence 1");
  check(el::jsonl::deserialize_book_record(base + "0" + tail).has_value(),
        "deserialize_book_record accepts evidence confidence 0");
}

void test_book_record_rejects_empty_evidence() {
  check(!el::jsonl::deserialize_book_record(
             R"json({"id":"local-9","title":"T","authors":["a"],"evidence":[]})json")
             .has_value(),
        "deserialize_book_record rejects an empty evidence array");
  check(el::jsonl::deserialize_book_record(
            R"json({"id":"local-9","title":"T","authors":["a"],"evidence":[{"modality":"text","sourceDataset":"memos","sourceRef":"memo-1","relation":"memo","confidence":0.5}]})json")
            .has_value(),
        "deserialize_book_record accepts a single evidence entry");
}

void test_rejects_empty_required_strings() {
  const std::vector<std::string> mentions{
      R"json({"source_dataset":"","document_id":"d","relation":"memo"})json",
      R"json({"source_dataset":"s","document_id":"","relation":"memo"})json",
  };
  for (const auto& line : mentions) {
    check(!el::jsonl::deserialize_mention(line).has_value(), "deserialize_mention rejects " + line);
  }

  const std::string evidence =
      R"json([{"modality":"text","sourceDataset":"memos","sourceRef":"memo-1","relation":"memo","confidence":0.5}])json";
  const std::vector<std::string> records{
      R"json({"id":"","title":"T","authors":[],"evidence":)json" + evidence + "}",
      R"json({"id":"local-9","title":"","authors":[],"evidence":)json" + evidence + "}",
      R"json({"id":"local-9","title":"T","authors":[],"evidence":[{"modality":"text","sourceDataset":"","sourceRef":"memo-1","relation":"memo","confidence":0.5}]})json",
      R"json({"id":"local-9","title":"T","authors":[],"evidence":[{"modality":"text","sourceDataset":"memos","sourceRef":"","relation":"memo","confidence":0.5}]})json",
  };
  for (const auto& line : records) {
    check(!el::jsonl::deserialize_book_record(line).has_value(), "deserialize_book_record rejects " + line);
  }
}

void test_writes_are_atomic() {
  TempDirectory directory;

  const auto mentions_path = directory.path / "atomic" / "mentions.jsonl";
  check(el::jsonl::write_mentions_jsonl(mentions_path, {full_mention(), bare_mention()}),
        "write_mentions_jsonl writes through a temporary file");
  check(!std::filesystem::exists(std::filesystem::path(mentions_path.string() + ".tmp")),
        "write_mentions_jsonl leaves no temporary file behind");
  check(el::jsonl::read_mentions_jsonl(mentions_path).size() == 2, "atomic mention file holds every mention");

  const auto catalog_path = directory.path / "atomic" / "catalog.json";
  check(el::jsonl::write_catalog_json(catalog_path, {full_record(), minimal_record()}),
        "write_catalog_json writes through a temporary file");
  check(!std::filesystem::exists(std::filesystem::path(catalog_path.string() + ".tmp")),
        "write_catalog_json leaves no temporary file behind");
  check(el::jsonl::read_catalog_json(catalog_path).size() == 2, "atomic catalog holds every record");

  const auto blocked_mentions = directory.path / "blocked-mentions.jsonl";
  std::filesystem::create_directories(blocked_mentions);
  check(!el::jsonl::write_mentions_jsonl(blocked_mentions, {full_mention()}),
        "write_mentions_jsonl refuses to replace a directory");
  check(!std::filesystem::exists(std::filesystem::path(blocked_mentions.string() + ".tmp")),
        "failed mention rename removes its temporary file");

  const auto blocked_catalog = directory.path / "blocked-catalog.json";
  std::filesystem::create_directories(blocked_catalog);
  check(!el::jsonl::write_catalog_json(blocked_catalog, {full_record()}),
        "write_catalog_json refuses to replace a directory");
  check(!std::filesystem::exists(std::filesystem::path(blocked_catalog.string() + ".tmp")),
        "failed catalog rename removes its temporary file");
}

}

int main() {
  test_modality_names();
  test_relation_names();
  test_mention_all_fields_round_trip();
  test_mention_without_optionals_round_trip();
  test_mention_reads_required_fields_only();
  test_mention_accepts_unknown_keys();
  test_mention_rejects_malformed();
  test_book_record_round_trip();
  test_book_record_defaults();
  test_book_record_reads_schema_defaults();
  test_book_record_rejects_malformed();
  test_mention_file_round_trip();
  test_mention_file_skips_blank_and_malformed_lines();
  test_mention_file_edges();
  test_catalog_file_round_trip();
  test_catalog_file_edges();
  test_invalid_utf8_is_replaced();
  test_mention_rejects_invalid_confidence();
  test_book_record_rejects_invalid_year_and_confidence();
  test_book_record_rejects_empty_evidence();
  test_rejects_empty_required_strings();
  test_writes_are_atomic();

  if (failures == 0) {
    std::cout << "test_jsonl: " << checks << " checks passed\n";
    return 0;
  }
  std::cerr << "test_jsonl: " << failures << " of " << checks << " checks failed\n";
  return 1;
}
