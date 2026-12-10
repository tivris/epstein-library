#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace el::isbn {

struct IsbnMatch {
  std::string raw;
  std::optional<std::string> isbn10;
  std::string isbn13;
  std::size_t char_offset = 0;
};

bool is_valid_isbn10(std::string_view digits);
bool is_valid_isbn13(std::string_view digits);
std::optional<std::string> isbn10_to_isbn13(std::string_view isbn10);
std::vector<IsbnMatch> extract_isbns(std::string_view text);

}
