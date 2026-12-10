#pragma once

#include "epstein_library/types.hpp"

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace el::jsonl {

std::string to_string(Modality modality);
std::optional<Modality> parse_modality(std::string_view value);
std::string to_string(Relation relation);
std::optional<Relation> parse_relation(std::string_view value);

std::string serialize_mention(const RawMention& mention);
std::optional<RawMention> deserialize_mention(std::string_view line);

std::string serialize_book_record(const BookRecord& record);
std::optional<BookRecord> deserialize_book_record(std::string_view line);

bool write_mentions_jsonl(const std::filesystem::path& path, const std::vector<RawMention>& mentions);
std::vector<RawMention> read_mentions_jsonl(const std::filesystem::path& path);

bool write_catalog_json(const std::filesystem::path& path, const std::vector<BookRecord>& records);
std::vector<BookRecord> read_catalog_json(const std::filesystem::path& path);

}
