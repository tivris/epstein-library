#pragma once

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace el {

enum class Modality {
  Text,
  Vision,
};

enum class Relation {
  ShelfPhoto,
  AmazonOrder,
  RareBookInvoice,
  ShippingManifest,
  EmailMention,
  EmailRecommendation,
  Memo,
  Manuscript,
  Other,
};

struct Identifiers {
  std::optional<std::string> isbn10;
  std::optional<std::string> isbn13;
  std::optional<std::string> open_library_work_id;
  std::optional<std::string> worldcat_oclc;
};

struct SignalSummary {
  bool possession = false;
  bool engagement = false;
  bool acquisition = false;
};

struct Evidence {
  Modality modality = Modality::Text;
  std::string source_dataset;
  std::string source_ref;
  Relation relation = Relation::Other;
  std::optional<std::string> location;
  std::optional<std::string> excerpt;
  std::optional<std::array<double, 4>> bbox;
  double confidence = 0.0;
  bool verified = false;
};

struct BookRecord {
  std::string id;
  std::string title;
  std::vector<std::string> authors;
  std::optional<int> publication_year;
  std::optional<std::string> edition_notes;
  Identifiers identifiers;
  std::vector<std::string> subjects;
  SignalSummary signal_summary;
  std::vector<Evidence> evidence;
};

struct RawMention {
  std::string source_dataset;
  std::string document_id;
  Relation relation = Relation::Other;
  std::optional<std::string> raw_title;
  std::optional<std::string> raw_author;
  std::optional<std::string> isbn13;
  std::optional<std::string> isbn10;
  std::string excerpt;
  std::size_t char_offset = 0;
  double confidence = 0.0;
};

}
