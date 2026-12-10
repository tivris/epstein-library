#include "epstein_library/isbn.hpp"

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace el::isbn {
namespace {

constexpr std::size_t kIsbn10Digits = 10;
constexpr std::size_t kIsbn13Digits = 13;
constexpr std::size_t kIsbn10BodyDigits = 9;
constexpr std::size_t kIsoDatePrefixLength = 13;

bool is_digit(char value) { return value >= '0' && value <= '9'; }

bool is_letter(char value) { return (value >= 'a' && value <= 'z') || (value >= 'A' && value <= 'Z'); }

bool is_word_character(char value) { return is_digit(value) || is_letter(value) || value == '_'; }

bool is_separator(char value) { return value == '-' || value == ' ' || value == '\t'; }

bool has_isbn13_prefix(std::string_view digits) {
  return digits.starts_with("978") || digits.starts_with("979");
}

int weighted_isbn13_sum(std::string_view digits) {
  int sum = 0;
  for (std::size_t index = 0; index < digits.size(); ++index) {
    sum += (digits[index] - '0') * (index % 2 == 0 ? 1 : 3);
  }
  return sum;
}

char isbn13_check_digit(std::string_view first_twelve) {
  return static_cast<char>('0' + (10 - weighted_isbn13_sum(first_twelve) % 10) % 10);
}

std::size_t span_end(const IsbnMatch& match) { return match.char_offset + match.raw.size(); }

bool joins_digit_hyphen_before(std::string_view text, std::size_t position) {
  return position >= 2 && text[position - 1] == '-' && is_digit(text[position - 2]);
}

bool joins_hyphen_digit_after(std::string_view text, std::size_t end) {
  return end + 1 < text.size() && text[end] == '-' && is_digit(text[end + 1]);
}

bool admits(char value, std::size_t collected, std::size_t wanted) {
  if (is_digit(value)) return true;
  return wanted == kIsbn10Digits && collected == kIsbn10Digits - 1 && (value == 'X' || value == 'x');
}

struct DigitRun {
  std::string digits;
  std::size_t end = 0;
};

std::optional<DigitRun> read_digits(std::string_view text, std::size_t start, std::size_t wanted) {
  DigitRun run;
  run.digits.reserve(wanted);
  std::size_t position = start;
  while (run.digits.size() < wanted) {
    if (position == text.size()) return std::nullopt;
    const char current = text[position];
    if (admits(current, run.digits.size(), wanted)) {
      run.digits.push_back(current == 'x' ? 'X' : current);
      ++position;
      continue;
    }
    const bool single_separator_before_digit =
        is_separator(current) && !run.digits.empty() && position + 1 < text.size() &&
        admits(text[position + 1], run.digits.size(), wanted);
    if (!single_separator_before_digit) return std::nullopt;
    ++position;
  }
  run.end = position;
  return run;
}

bool ends_at_boundary(std::string_view text, std::size_t end) {
  return end == text.size() || !is_word_character(text[end]);
}

bool is_iso_date_time_prefix(std::string_view raw) {
  if (raw.size() != kIsoDatePrefixLength) return false;
  if (raw[4] != '-' || raw[7] != '-' || raw[10] != ' ') return false;
  if (!raw.starts_with("19") && !raw.starts_with("20")) return false;
  for (std::size_t index = 0; index < raw.size(); ++index) {
    if (index == 4 || index == 7 || index == 10) continue;
    if (!is_digit(raw[index])) return false;
  }
  return true;
}

std::optional<IsbnMatch> match_at(std::string_view text, std::size_t start) {
  if (const auto run = read_digits(text, start, kIsbn13Digits);
      run && ends_at_boundary(text, run->end) && is_valid_isbn13(run->digits)) {
    return IsbnMatch{std::string(text.substr(start, run->end - start)), std::nullopt, run->digits, start};
  }
  const auto run = read_digits(text, start, kIsbn10Digits);
  if (!run || !ends_at_boundary(text, run->end) || !is_valid_isbn10(run->digits)) return std::nullopt;
  if (is_iso_date_time_prefix(text.substr(start, run->end - start))) return std::nullopt;
  const auto isbn13 = isbn10_to_isbn13(run->digits);
  if (!isbn13) return std::nullopt;
  return IsbnMatch{std::string(text.substr(start, run->end - start)), run->digits, *isbn13, start};
}

std::vector<IsbnMatch> drop_overlapped_isbn10s(std::vector<IsbnMatch> matches) {
  std::vector<IsbnMatch> kept;
  kept.reserve(matches.size());
  std::size_t isbn13_end = 0;
  for (auto& candidate : matches) {
    if (!candidate.isbn10.has_value()) {
      isbn13_end = span_end(candidate);
      kept.push_back(std::move(candidate));
      continue;
    }
    if (candidate.char_offset < isbn13_end) continue;
    kept.push_back(std::move(candidate));
  }
  return kept;
}

}

bool is_valid_isbn10(std::string_view digits) {
  if (digits.size() != kIsbn10Digits) return false;
  int sum = 0;
  for (std::size_t index = 0; index < digits.size(); ++index) {
    const char current = digits[index];
    const int weight = static_cast<int>(kIsbn10Digits - index);
    if (is_digit(current)) {
      sum += weight * (current - '0');
    } else if (index == kIsbn10Digits - 1 && (current == 'X' || current == 'x')) {
      sum += weight * 10;
    } else {
      return false;
    }
  }
  return sum % 11 == 0;
}

bool is_valid_isbn13(std::string_view digits) {
  if (digits.size() != kIsbn13Digits || !has_isbn13_prefix(digits)) return false;
  for (const char current : digits) {
    if (!is_digit(current)) return false;
  }
  return weighted_isbn13_sum(digits) % 10 == 0;
}

std::optional<std::string> isbn10_to_isbn13(std::string_view isbn10) {
  std::string normalized;
  normalized.reserve(isbn10.size());
  for (const char current : isbn10) {
    if (!is_separator(current)) normalized.push_back(current);
  }
  if (!is_valid_isbn10(normalized)) return std::nullopt;
  std::string isbn13 = "978";
  isbn13.append(normalized.substr(0, kIsbn10BodyDigits));
  isbn13.push_back(isbn13_check_digit(isbn13));
  return isbn13;
}

std::vector<IsbnMatch> extract_isbns(std::string_view text) {
  std::vector<IsbnMatch> matches;
  for (std::size_t position = 0; position < text.size(); ++position) {
    if (!is_digit(text[position])) continue;
    if (position != 0 && is_word_character(text[position - 1])) continue;
    if (joins_digit_hyphen_before(text, position)) continue;
    auto match = match_at(text, position);
    if (!match) continue;
    if (joins_hyphen_digit_after(text, span_end(*match))) continue;
    matches.push_back(std::move(*match));
  }
  return drop_overlapped_isbn10s(std::move(matches));
}

}
