#include "epstein_library/fuzzy.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace el::catalog {
namespace {

constexpr std::size_t kTrigramLength = 3;
constexpr std::size_t kPostingsScanThreshold = 128;
constexpr std::size_t kPostingsCandidateLimit = 200;
constexpr std::uint32_t kInvalidCodePoint = 0xFFFFFFFFU;
constexpr double kTrigramWeight = 0.5;
constexpr double kEditWeight = 0.5;

struct AccentFold {
  std::uint32_t first;
  std::uint32_t last;
  const char* folded;
};

constexpr std::array<AccentFold, 62> kAccentFolds = {{
    {0x00C0U, 0x00C5U, "a"},  {0x00C6U, 0x00C6U, "ae"}, {0x00C7U, 0x00C7U, "c"},
    {0x00C8U, 0x00CBU, "e"},  {0x00CCU, 0x00CFU, "i"},  {0x00D0U, 0x00D0U, "d"},
    {0x00D1U, 0x00D1U, "n"},  {0x00D2U, 0x00D6U, "o"},  {0x00D8U, 0x00D8U, "o"},
    {0x00D9U, 0x00DCU, "u"},  {0x00DDU, 0x00DDU, "y"},  {0x00DEU, 0x00DEU, "th"},
    {0x00DFU, 0x00DFU, "ss"}, {0x00E0U, 0x00E5U, "a"},  {0x00E6U, 0x00E6U, "ae"},
    {0x00E7U, 0x00E7U, "c"},  {0x00E8U, 0x00EBU, "e"},  {0x00ECU, 0x00EFU, "i"},
    {0x00F0U, 0x00F0U, "d"},  {0x00F1U, 0x00F1U, "n"},  {0x00F2U, 0x00F6U, "o"},
    {0x00F8U, 0x00F8U, "o"},  {0x00F9U, 0x00FCU, "u"},  {0x00FDU, 0x00FDU, "y"},
    {0x00FEU, 0x00FEU, "th"}, {0x00FFU, 0x00FFU, "y"},  {0x0100U, 0x0105U, "a"},
    {0x0106U, 0x010DU, "c"},  {0x010EU, 0x010FU, "d"},  {0x0110U, 0x0110U, "d"},
    {0x0111U, 0x0111U, "d"},  {0x0112U, 0x011BU, "e"},  {0x011CU, 0x0123U, "g"},
    {0x0124U, 0x0125U, "h"},  {0x0126U, 0x0126U, "h"},  {0x0127U, 0x0127U, "h"},
    {0x0128U, 0x0131U, "i"},  {0x0132U, 0x0132U, "ij"}, {0x0133U, 0x0133U, "ij"},
    {0x0134U, 0x0135U, "j"},  {0x0136U, 0x0138U, "k"},  {0x0139U, 0x013EU, "l"},
    {0x013FU, 0x013FU, "l"},  {0x0140U, 0x0140U, "l"},  {0x0141U, 0x0141U, "l"},
    {0x0142U, 0x0142U, "l"},  {0x0143U, 0x0149U, "n"},  {0x014AU, 0x014AU, "n"},
    {0x014BU, 0x014BU, "n"},  {0x014CU, 0x0151U, "o"},  {0x0152U, 0x0152U, "oe"},
    {0x0153U, 0x0153U, "oe"}, {0x0154U, 0x0159U, "r"},  {0x015AU, 0x0161U, "s"},
    {0x0162U, 0x0165U, "t"},  {0x0166U, 0x0166U, "t"},  {0x0167U, 0x0167U, "t"},
    {0x0168U, 0x0173U, "u"},  {0x0174U, 0x0175U, "w"},  {0x0176U, 0x0178U, "y"},
    {0x0179U, 0x017EU, "z"},  {0x017FU, 0x017FU, "s"},
}};

const AccentFold* find_accent_fold(std::uint32_t code_point) {
  const auto position = std::upper_bound(
      kAccentFolds.begin(), kAccentFolds.end(), code_point,
      [](std::uint32_t value, const AccentFold& fold) { return value < fold.first; });
  if (position == kAccentFolds.begin()) {
    return nullptr;
  }
  const AccentFold& fold = *std::prev(position);
  if (code_point > fold.last) {
    return nullptr;
  }
  return &fold;
}

bool is_ascii_digit(unsigned char value) { return value >= '0' && value <= '9'; }

bool is_ascii_upper(unsigned char value) { return value >= 'A' && value <= 'Z'; }

bool is_ascii_lower(unsigned char value) { return value >= 'a' && value <= 'z'; }

bool is_ascii_alphanumeric(unsigned char value) {
  return is_ascii_digit(value) || is_ascii_upper(value) || is_ascii_lower(value);
}

char ascii_lower(unsigned char value) {
  return is_ascii_upper(value) ? static_cast<char>(value - 'A' + 'a') : static_cast<char>(value);
}

std::uint32_t decode_utf8(std::string_view text, std::size_t& offset) {
  const auto lead = static_cast<unsigned>(static_cast<unsigned char>(text[offset]));
  if (lead < 0x80U) {
    ++offset;
    return lead;
  }
  std::size_t length = 0;
  std::uint32_t code_point = 0;
  if ((lead & 0xE0U) == 0xC0U) {
    length = 2;
    code_point = lead & 0x1FU;
  } else if ((lead & 0xF0U) == 0xE0U) {
    length = 3;
    code_point = lead & 0x0FU;
  } else if ((lead & 0xF8U) == 0xF0U) {
    length = 4;
    code_point = lead & 0x07U;
  } else {
    ++offset;
    return kInvalidCodePoint;
  }
  if (offset + length > text.size()) {
    offset = text.size();
    return kInvalidCodePoint;
  }
  for (std::size_t index = 1; index < length; ++index) {
    const auto continuation = static_cast<unsigned>(static_cast<unsigned char>(text[offset + index]));
    if ((continuation & 0xC0U) != 0x80U) {
      ++offset;
      return kInvalidCodePoint;
    }
    code_point = (code_point << 6U) | (continuation & 0x3FU);
  }
  offset += length;
  return code_point;
}

std::string_view strip_leading_article(std::string_view text) {
  for (std::string_view article : {std::string_view{"the "}, std::string_view{"an "},
                                   std::string_view{"a "}}) {
    if (text.size() > article.size() && text.substr(0, article.size()) == article) {
      return text.substr(article.size());
    }
  }
  return text;
}

void append_normalized(std::string& normalized, bool& separator_pending, std::string_view ascii) {
  for (const char raw : ascii) {
    const auto byte = static_cast<unsigned char>(raw);
    if (!is_ascii_alphanumeric(byte)) {
      separator_pending = !normalized.empty();
      continue;
    }
    if (separator_pending) {
      normalized.push_back(' ');
      separator_pending = false;
    }
    normalized.push_back(ascii_lower(byte));
  }
}

std::string padded_normalized(std::string_view normalized) {
  if (normalized.empty()) {
    return {};
  }
  std::string padded;
  padded.reserve(normalized.size() + kTrigramLength);
  padded.append(2, ' ');
  padded.append(normalized);
  padded.push_back(' ');
  return padded;
}

struct TrigramProfile {
  std::string padded;
  std::vector<std::size_t> offsets;

  std::size_t size() const noexcept { return offsets.size(); }

  std::string_view at(std::size_t index) const noexcept {
    return std::string_view(padded.data() + offsets[index], kTrigramLength);
  }
};

bool gram_less(const TrigramProfile& profile, std::size_t lhs, std::size_t rhs) {
  return profile.padded.compare(lhs, kTrigramLength, profile.padded, rhs, kTrigramLength) < 0;
}

TrigramProfile make_profile(std::string_view normalized) {
  TrigramProfile profile;
  profile.padded = padded_normalized(normalized);
  if (profile.padded.size() < kTrigramLength) {
    return profile;
  }
  const std::size_t total = profile.padded.size() - kTrigramLength + 1;
  profile.offsets.resize(total);
  for (std::size_t index = 0; index < total; ++index) {
    profile.offsets[index] = index;
  }
  const auto less = [&profile](std::size_t lhs, std::size_t rhs) { return gram_less(profile, lhs, rhs); };
  const auto equivalent = [&profile](std::size_t lhs, std::size_t rhs) {
    return !gram_less(profile, lhs, rhs) && !gram_less(profile, rhs, lhs);
  };
  std::sort(profile.offsets.begin(), profile.offsets.end(), less);
  profile.offsets.erase(std::unique(profile.offsets.begin(), profile.offsets.end(), equivalent),
                        profile.offsets.end());
  return profile;
}

struct GramOverlap {
  std::size_t shared = 0;
  std::size_t distinct = 0;
};

GramOverlap overlap_counts(const TrigramProfile& left, const TrigramProfile& right) {
  GramOverlap counts;
  std::size_t left_index = 0;
  std::size_t right_index = 0;
  while (left_index < left.size() && right_index < right.size()) {
    const std::string_view left_gram = left.at(left_index);
    const std::string_view right_gram = right.at(right_index);
    if (left_gram < right_gram) {
      ++left_index;
    } else if (right_gram < left_gram) {
      ++right_index;
    } else {
      ++counts.shared;
      ++left_index;
      ++right_index;
    }
  }
  counts.distinct = left.size() + right.size() - counts.shared;
  return counts;
}

double jaccard_similarity(const TrigramProfile& left, const TrigramProfile& right) {
  if (left.padded.empty() && right.padded.empty()) {
    return 1.0;
  }
  if (left.padded.empty() || right.padded.empty()) {
    return 0.0;
  }
  const GramOverlap counts = overlap_counts(left, right);
  if (counts.distinct == 0) {
    return 1.0;
  }
  return static_cast<double>(counts.shared) / static_cast<double>(counts.distinct);
}

double trigram_jaccard(std::string_view normalized_a, std::string_view normalized_b) {
  return jaccard_similarity(make_profile(normalized_a), make_profile(normalized_b));
}

double blended_score(const TrigramProfile& query, std::string_view normalized_query,
                     const TrigramProfile& title, std::string_view normalized_title) {
  const double trigram_part = jaccard_similarity(query, title);
  const std::size_t longest = std::max(normalized_query.size(), normalized_title.size());
  if (longest == 0) {
    return kTrigramWeight * trigram_part + kEditWeight;
  }
  const std::size_t distance = levenshtein_distance(normalized_query, normalized_title);
  const double edit_part = 1.0 - static_cast<double>(distance) / static_cast<double>(longest);
  return kTrigramWeight * trigram_part + kEditWeight * edit_part;
}

void record_trigram(std::vector<std::string>& vocab,
                    std::vector<std::vector<std::size_t>>& postings,
                    std::string_view trigram,
                    std::size_t entry_index) {
  const auto position = std::lower_bound(vocab.begin(), vocab.end(), trigram);
  const auto offset = static_cast<std::size_t>(position - vocab.begin());
  if (position != vocab.end() && *position == trigram) {
    postings[offset].push_back(entry_index);
    return;
  }
  vocab.insert(position, std::string(trigram));
  postings.insert(postings.begin() + static_cast<std::ptrdiff_t>(offset),
                  std::vector<std::size_t>{entry_index});
}

std::vector<std::size_t> rank_postings_candidates(const std::vector<std::string>& vocab,
                                                  const std::vector<std::vector<std::size_t>>& postings,
                                                  const TrigramProfile& query,
                                                  std::size_t entry_count) {
  std::vector<std::size_t> shared(entry_count, 0);
  std::vector<std::size_t> candidates;
  for (std::size_t gram_index = 0; gram_index < query.size(); ++gram_index) {
    const std::string_view trigram = query.at(gram_index);
    const auto position = std::lower_bound(vocab.begin(), vocab.end(), trigram);
    if (position == vocab.end() || !(*position == trigram)) {
      continue;
    }
    const auto offset = static_cast<std::size_t>(position - vocab.begin());
    for (const std::size_t entry_index : postings[offset]) {
      if (shared[entry_index] == 0) {
        candidates.push_back(entry_index);
      }
      ++shared[entry_index];
    }
  }
  if (candidates.size() > kPostingsCandidateLimit) {
    std::sort(candidates.begin(), candidates.end(), [&shared](std::size_t lhs, std::size_t rhs) {
      if (shared[lhs] != shared[rhs]) {
        return shared[lhs] > shared[rhs];
      }
      return lhs < rhs;
    });
    candidates.resize(kPostingsCandidateLimit);
  }
  return candidates;
}

bool ranks_before(const FuzzyMatch& lhs, const FuzzyMatch& rhs) {
  if (lhs.score != rhs.score) {
    return lhs.score > rhs.score;
  }
  return lhs.entry_index < rhs.entry_index;
}

}

std::string normalize_bibliographic_text(std::string_view text) {
  std::string normalized;
  normalized.reserve(text.size());
  bool separator_pending = false;
  std::size_t offset = 0;
  while (offset < text.size()) {
    const std::uint32_t code_point = decode_utf8(text, offset);
    if (code_point < 0x80U) {
      const char character = static_cast<char>(code_point);
      append_normalized(normalized, separator_pending, std::string_view(&character, 1));
      continue;
    }
    const AccentFold* fold = find_accent_fold(code_point);
    if (fold == nullptr) {
      separator_pending = !normalized.empty();
      continue;
    }
    append_normalized(normalized, separator_pending, std::string_view(fold->folded));
  }
  return std::string(strip_leading_article(normalized));
}

std::size_t levenshtein_distance(std::string_view a, std::string_view b) {
  if (a.size() < b.size()) {
    std::swap(a, b);
  }
  if (b.empty()) {
    return a.size();
  }
  std::vector<std::size_t> previous(b.size() + 1);
  std::vector<std::size_t> current(b.size() + 1);
  for (std::size_t column = 0; column <= b.size(); ++column) {
    previous[column] = column;
  }
  for (std::size_t row = 1; row <= a.size(); ++row) {
    current[0] = row;
    const auto row_byte = static_cast<unsigned char>(a[row - 1]);
    for (std::size_t column = 1; column <= b.size(); ++column) {
      const std::size_t cost =
          row_byte == static_cast<unsigned char>(b[column - 1]) ? std::size_t{0} : std::size_t{1};
      current[column] = std::min({previous[column] + 1, current[column - 1] + 1,
                                  previous[column - 1] + cost});
    }
    std::swap(previous, current);
  }
  return previous[b.size()];
}

double trigram_similarity(std::string_view a, std::string_view b) {
  return trigram_jaccard(normalize_bibliographic_text(a), normalize_bibliographic_text(b));
}

void BibliographicIndex::add(CatalogEntry entry) {
  const std::string_view source =
      entry.normalized_title.empty() ? std::string_view(entry.title)
                                     : std::string_view(entry.normalized_title);
  entry.normalized_title = normalize_bibliographic_text(source);
  const std::size_t entry_index = entries_.size();
  const TrigramProfile profile = make_profile(entry.normalized_title);
  entries_.push_back(std::move(entry));
  for (std::size_t gram_index = 0; gram_index < profile.size(); ++gram_index) {
    record_trigram(trigram_vocab_, postings_, profile.at(gram_index), entry_index);
  }
}

std::size_t BibliographicIndex::size() const noexcept { return entries_.size(); }

const CatalogEntry& BibliographicIndex::at(std::size_t index) const { return entries_.at(index); }

std::vector<FuzzyMatch> BibliographicIndex::query(std::string_view raw_title,
                                                  std::size_t top_k,
                                                  double min_score) const {
  std::vector<FuzzyMatch> matches;
  if (top_k == 0 || entries_.empty()) {
    return matches;
  }
  const std::string normalized_query = normalize_bibliographic_text(raw_title);
  if (normalized_query.empty()) {
    return matches;
  }

  const TrigramProfile query_profile = make_profile(normalized_query);

  std::vector<std::size_t> candidates;
  if (entries_.size() <= kPostingsScanThreshold) {
    candidates.resize(entries_.size());
    for (std::size_t entry_index = 0; entry_index < entries_.size(); ++entry_index) {
      candidates[entry_index] = entry_index;
    }
  } else {
    candidates = rank_postings_candidates(trigram_vocab_, postings_, query_profile, entries_.size());
  }

  matches.reserve(candidates.size());
  for (const std::size_t entry_index : candidates) {
    const CatalogEntry& entry = entries_[entry_index];
    const TrigramProfile title_profile = make_profile(entry.normalized_title);
    const double score =
        blended_score(query_profile, normalized_query, title_profile, entry.normalized_title);
    if (score >= min_score) {
      matches.push_back(FuzzyMatch{entry_index, score});
    }
  }
  std::sort(matches.begin(), matches.end(), ranks_before);
  if (matches.size() > top_k) {
    matches.resize(top_k);
  }
  return matches;
}

}
