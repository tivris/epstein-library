#include "epstein_library/heuristics.hpp"

#include "epstein_library/isbn.hpp"

#include <re2/re2.h>

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <deque>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace el::text {
namespace {

constexpr std::size_t kExcerptChars = 200;
constexpr std::size_t kContextRadius = 300;
constexpr std::size_t kDuplicateWindow = 100;
constexpr int kMaxSubmatches = 6;
constexpr std::size_t kIsbn10LabelWindow = 40;
constexpr std::size_t kIsbn10ContextWindow = 80;
constexpr int kIsbn10MinHyphens = 3;
constexpr std::size_t kReadingTriggerWindow = 40;
constexpr std::size_t kSentenceTitleChars = 100;

constexpr std::string_view kTitleCapture =
    R"re(((?:[A-Z][A-Za-z0-9'’\-]*)(?:[ \t]+(?:(?:of|the|and|a|an|in|to|for|on|at|with|from)[ \t]+)*[A-Z][A-Za-z0-9'’\-]*){0,9}))re";
constexpr std::string_view kTitlePhraseCapture =
    R"re(((?:[A-Z][A-Za-z0-9'’\-]*)(?:[ \t]+(?:(?:of|the|and|a|an|in|to|for|on|at|with|from)[ \t]+)*[A-Z][A-Za-z0-9'’\-]*){1,9}))re";
constexpr std::string_view kAuthorCapture =
    R"re((?:[ \t]+by[ \t]+((?:(?:[A-Z]\.[ \t]+){0,3})(?:[A-Z][A-Za-z'’\-]*)(?:[ \t]+(?:(?:van|von|de|der|den|la|le|da|di)[ \t]+)?[A-Z][A-Za-z'’\-]*){0,3}))?)re";
constexpr std::string_view kQuotedTitle =
    R"re((?:["“]([^"”\r\n]{2,180})["”]|['‘]([^'’\r\n]{2,180})['’]))re";
constexpr std::string_view kRecommendationVerb =
    R"rec((?i:\b(?:recommend(?:ing|ed|s)?|must[ \t]+read|read[ \t]+this|suggest(?:ing|ed|s)?[ \t]+(?:reading|(?:the|a)[ \t]+book))\b))rec";

const std::vector<std::string_view>& generic_titles() {
  static const std::vector<std::string_view> titles = {
      "the book",         "a book",          "this book",        "that book",
      "the novel",        "reading list",    "the reading list", "book review",
      "book club",        "order summary",   "order details",    "order confirmation",
      "order total",      "order history",   "shipping address", "payment method",
      "thank you",        "best regards",    "kindle edition",   "hardcover",
      "paperback",        "mass market paperback",               "audio cd",
      "audiobook",        "first edition",   "signed copy",      "manuscript",
      "invoice",          "receipt",         "shipping manifest", "manifest",
      "your order",       "the following",   "see attached",     "attached",
      "customer service", "amazon.com",      "amazon",           "kindle",
      "book",             "books",           "novel",            "edition",
      "memo",             "order",           "shipping",         "the enclosed",
  };
  return titles;
}

const std::vector<std::string_view>& non_book_suffixes() {
  static const std::vector<std::string_view> suffixes = {
      "agreement",  "contract",    "notice",     "policy",     "statement",
      "memorandum", "amendment",   "addendum",   "schedule",   "exhibit",
      "annex",      "waiver",      "affidavit",  "deposition", "complaint",
      "lease",      "invoice",     "disclosure", "terms",      "conditions",
      "provision",  "section",     "clause",     "report",     "memo",
      "proposal",   "quote",       "quotation",  "summary",    "agenda",
      "minutes",    "corporation", "corp",       "inc",        "llc",
      "ltd",        "group",       "company",    "partners",   "associates",
      "bank",       "fund",        "department", "committee",  "industries",
      "systems",    "solutions",   "holdings",   "enterprises", "services",
      "technologies",
  };
  return suffixes;
}

bool is_space(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
}

bool is_continuation(char c) {
  return (static_cast<unsigned char>(c) & 0xC0) == 0x80;
}

bool is_word_char(char c) {
  const unsigned char value = static_cast<unsigned char>(c);
  return std::isalnum(value) != 0 || value == '_' || value >= 0x80;
}

bool is_ascii_word_char(char c) {
  const unsigned char value = static_cast<unsigned char>(c);
  return value < 0x80 && (std::isalnum(value) != 0 || value == '_');
}

std::string_view trim(std::string_view text) {
  std::size_t begin = 0;
  while (begin < text.size() && is_space(text[begin])) ++begin;
  std::size_t end = text.size();
  while (end > begin && is_space(text[end - 1])) --end;
  return text.substr(begin, end - begin);
}

struct HtmlEntity {
  std::string_view code;
  char value;
};

const std::vector<HtmlEntity>& html_entities() {
  static const std::vector<HtmlEntity> entities = {
      {"&amp;", '&'},  {"&#x27;", '\''}, {"&#39;", '\''}, {"&apos;", '\''},
      {"&quot;", '"'}, {"&lt;", '<'},    {"&gt;", '>'},
  };
  return entities;
}

std::string decode_html_entities(std::string_view text) {
  std::string decoded;
  decoded.reserve(text.size());
  std::size_t position = 0;
  while (position < text.size()) {
    if (text[position] == '&') {
      bool matched = false;
      for (const HtmlEntity& entity : html_entities()) {
        if (text.compare(position, entity.code.size(), entity.code) == 0) {
          decoded.push_back(entity.value);
          position += entity.code.size();
          matched = true;
          break;
        }
      }
      if (matched) continue;
    }
    decoded.push_back(text[position]);
    ++position;
  }
  return decoded;
}

std::string ascii_lower(std::string_view text) {
  std::string lowered(text);
  for (char& c : lowered) {
    const unsigned char value = static_cast<unsigned char>(c);
    if (value < 0x80) c = static_cast<char>(std::tolower(value));
  }
  return lowered;
}

bool contains_word(std::string_view haystack, std::string_view needle) {
  if (needle.empty()) return false;
  std::size_t position = haystack.find(needle);
  while (position != std::string_view::npos) {
    const bool starts_word = position == 0 || !is_ascii_word_char(haystack[position - 1]);
    const std::size_t after = position + needle.size();
    const bool ends_word = after >= haystack.size() || !is_ascii_word_char(haystack[after]);
    if (starts_word && ends_word) return true;
    position = haystack.find(needle, position + 1);
  }
  return false;
}

bool contains_phrase(std::string_view haystack, std::string_view phrase) {
  return !phrase.empty() && haystack.find(phrase) != std::string_view::npos;
}

std::string_view window_before(std::string_view content, std::size_t offset, std::size_t width) {
  const std::size_t begin = offset > width ? offset - width : 0;
  const std::size_t end = std::min(offset, content.size());
  return content.substr(begin, end - begin);
}

const std::vector<std::string_view>& non_book_number_markers() {
  static const std::vector<std::string_view> markers = {
      "date-received", "date-sent", "<integer>", "<real>", "phone", "tel",
      "fax",           "cell",      "account",   "epay",   "trn",
  };
  return markers;
}

bool marker_has_punctuation(std::string_view marker) {
  return marker.find('-') != std::string_view::npos || marker.find('<') != std::string_view::npos;
}

bool is_non_book_number_context(std::string_view content, std::size_t offset) {
  const std::string prefix = ascii_lower(window_before(content, offset, kIsbn10ContextWindow));
  for (std::string_view marker : non_book_number_markers()) {
    const bool found = marker_has_punctuation(marker) ? contains_phrase(prefix, marker)
                                                       : contains_word(prefix, marker);
    if (found) return true;
  }
  return false;
}

bool has_isbn_label(std::string_view content, std::size_t offset) {
  return contains_word(ascii_lower(window_before(content, offset, kIsbn10LabelWindow)), "isbn");
}

bool has_hyphen_grouping(std::string_view raw) {
  return std::count(raw.begin(), raw.end(), '-') >= kIsbn10MinHyphens;
}

bool admits_isbn10(std::string_view content, const isbn::IsbnMatch& match) {
  if (has_isbn_label(content, match.char_offset)) return true;
  return has_hyphen_grouping(match.raw) && !is_non_book_number_context(content, match.char_offset);
}

const std::vector<std::string_view>& blocked_reading_triggers() {
  static const std::vector<std::string_view> triggers = {
      "meant to be read", "which read", "that read", "reads:",
  };
  return triggers;
}

bool has_blocked_reading_trigger(std::string_view content, std::size_t offset) {
  const std::string window = ascii_lower(window_before(content, offset, kReadingTriggerWindow));
  for (std::string_view trigger : blocked_reading_triggers()) {
    if (contains_phrase(window, trigger)) return true;
  }
  return false;
}

std::string normalize_title(std::string_view title) {
  std::string normalized;
  bool pending_space = false;
  for (char c : title) {
    const unsigned char value = static_cast<unsigned char>(c);
    if (std::isalnum(value) != 0 || value >= 0x80) {
      if (pending_space && !normalized.empty()) normalized.push_back(' ');
      pending_space = false;
      normalized.push_back(value < 0x80 ? static_cast<char>(std::tolower(value)) : c);
    } else {
      pending_space = true;
    }
  }
  return normalized;
}

bool is_generic_title(std::string_view normalized) {
  for (std::string_view candidate : generic_titles()) {
    if (normalized == candidate) return true;
  }
  const std::size_t space = normalized.rfind(' ');
  const std::string_view last =
      space == std::string_view::npos ? normalized : normalized.substr(space + 1);
  for (std::string_view suffix : non_book_suffixes()) {
    if (last == suffix) return true;
  }
  return false;
}

bool is_all_caps_title(std::string_view title) {
  std::size_t letters = 0;
  std::size_t capitals = 0;
  for (char c : title) {
    const unsigned char value = static_cast<unsigned char>(c);
    if (value >= 0x80 || std::isalpha(value) == 0) continue;
    ++letters;
    if (std::isupper(value) != 0) ++capitals;
  }
  return letters >= 4 && capitals * 4 > letters * 3;
}

const std::vector<std::string_view>& clause_words() {
  static const std::vector<std::string_view> words = {
      "that", "which", "who", "what", "if", "whether", "how", "to",
  };
  return words;
}

bool starts_with_word(std::string_view text, std::string_view word) {
  if (!text.starts_with(word)) return false;
  return text.size() == word.size() || text[word.size()] == ' ';
}

bool is_clause_title(std::string_view title) {
  if (title.empty()) return false;
  const std::string lowered = ascii_lower(title);
  if (lowered.starts_with("dear ")) return true;
  const unsigned char first = static_cast<unsigned char>(title.front());
  if (std::islower(first) == 0) return false;
  for (std::string_view word : clause_words()) {
    if (starts_with_word(lowered, word)) return true;
  }
  return false;
}

bool is_sentence_title(std::string_view title) {
  if (title.size() <= kSentenceTitleChars) return false;
  return title.find('.') != std::string_view::npos || title.find('?') != std::string_view::npos ||
         title.find('!') != std::string_view::npos;
}

const std::vector<std::string_view>& agency_prefixes() {
  static const std::vector<std::string_view> prefixes = {
      "department of", "the department of", "ministry of",   "the ministry of",
      "bureau of",     "the bureau of",     "government of", "the government of",
      "secretary of",  "the secretary of",  "office of",     "the office of",
  };
  return prefixes;
}

bool is_agency_title(std::string_view title) {
  const std::string lowered = ascii_lower(title);
  for (std::string_view prefix : agency_prefixes()) {
    if (lowered.starts_with(prefix)) return true;
  }
  return false;
}

const std::vector<std::string_view>& weekday_names() {
  static const std::vector<std::string_view> names = {
      "monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday",
  };
  return names;
}

const std::vector<std::string_view>& month_names() {
  static const std::vector<std::string_view> names = {
      "january", "february", "march",     "april",   "may",      "june",
      "july",    "august",   "september", "october", "november", "december",
  };
  return names;
}

const std::vector<std::string_view>& html_tag_names() {
  static const std::vector<std::string_view> names = {
      "td", "tr", "table", "div", "span",
  };
  return names;
}

bool is_title_space(char c) {
  return c == ' ' || c == '\t';
}

std::size_t skip_title_space(std::string_view text, std::size_t index) {
  while (index < text.size() && is_title_space(text[index])) ++index;
  return index;
}

void consume_ordinal_suffix(std::string_view text, std::size_t& index) {
  if (index + 2 > text.size()) return;
  const std::string_view suffix = text.substr(index, 2);
  if (suffix == "st" || suffix == "nd" || suffix == "rd" || suffix == "th") index += 2;
}

bool consume_day_of_month(std::string_view text, std::size_t& index) {
  std::size_t position = index;
  std::size_t digits = 0;
  int day = 0;
  while (position < text.size() && digits < 2 &&
         std::isdigit(static_cast<unsigned char>(text[position])) != 0) {
    day = day * 10 + (text[position] - '0');
    ++position;
    ++digits;
  }
  if (digits == 0 || day < 1 || day > 31) return false;
  if (position < text.size() && std::isdigit(static_cast<unsigned char>(text[position])) != 0) {
    return false;
  }
  consume_ordinal_suffix(text, position);
  index = position;
  return true;
}

bool consume_year(std::string_view text, std::size_t& index) {
  std::size_t position = index;
  std::size_t digits = 0;
  int year = 0;
  while (position < text.size() && digits < 4 &&
         std::isdigit(static_cast<unsigned char>(text[position])) != 0) {
    year = year * 10 + (text[position] - '0');
    ++position;
    ++digits;
  }
  if (digits != 4 || year < 1900 || year > 2100) return false;
  if (position < text.size() && std::isdigit(static_cast<unsigned char>(text[position])) != 0) {
    return false;
  }
  index = position;
  return true;
}

bool is_calendar_date_title(std::string_view title) {
  const std::string lowered = ascii_lower(title);
  const std::string_view text(lowered);
  for (std::string_view weekday : weekday_names()) {
    if (!text.starts_with(weekday)) continue;
    const std::size_t after = weekday.size();
    if (after == text.size()) return true;
    if (text[after] == ',' || text[after] == '.') return true;
    if (!is_title_space(text[after])) return false;
    std::size_t index = skip_title_space(text, after);
    return consume_day_of_month(text, index);
  }
  for (std::string_view month : month_names()) {
    if (!text.starts_with(month)) continue;
    const std::size_t after = month.size();
    if (after == text.size() || !is_title_space(text[after])) return false;
    std::size_t index = skip_title_space(text, after);
    if (!consume_day_of_month(text, index)) return false;
    index = skip_title_space(text, index);
    if (index < text.size() && text[index] == ',') index = skip_title_space(text, index + 1);
    if (index >= text.size()) return true;
    return consume_year(text, index);
  }
  return false;
}

bool is_html_tag_name(std::string_view name) {
  for (std::string_view candidate : html_tag_names()) {
    if (name == candidate) return true;
  }
  return false;
}

bool contains_html_tag(std::string_view title) {
  const std::string lowered = ascii_lower(title);
  const std::string_view text(lowered);
  std::size_t position = text.find('<');
  while (position != std::string_view::npos) {
    std::size_t index = position + 1;
    if (index < text.size() && text[index] == '/') ++index;
    const std::size_t begin = index;
    while (index < text.size() && std::isalpha(static_cast<unsigned char>(text[index])) != 0) {
      ++index;
    }
    if (is_html_tag_name(text.substr(begin, index - begin))) return true;
    position = text.find('<', position + 1);
  }
  return false;
}

bool is_plausible_title(std::string_view title) {
  if (title.size() < 3 || title.size() > 180) return false;
  bool has_letter = false;
  for (char c : title) {
    const unsigned char value = static_cast<unsigned char>(c);
    if (std::isalpha(value) != 0 || value >= 0x80) {
      has_letter = true;
      break;
    }
  }
  if (!has_letter) return false;
  if (title.find('@') != std::string_view::npos) return false;
  if (ascii_lower(title).find("http") != std::string::npos) return false;
  if (is_all_caps_title(title) || is_clause_title(title) || is_sentence_title(title) ||
      is_agency_title(title) || is_calendar_date_title(title) || contains_html_tag(title)) {
    return false;
  }
  const std::string normalized = normalize_title(title);
  if (normalized.empty()) return false;
  return !is_generic_title(normalized);
}

bool is_plausible_author(std::string_view author) {
  if (author.size() < 2 || author.size() > 60) return false;
  for (char c : author) {
    const unsigned char value = static_cast<unsigned char>(c);
    if (std::isalpha(value) != 0 || value >= 0x80) return true;
  }
  return false;
}

std::string clean_author(std::string_view raw) {
  std::string author(trim(raw));
  while (!author.empty()) {
    const char last = author.back();
    if (last == '.' || last == ',' || last == ';' || last == ':' || last == '-' ||
        last == '\'') {
      author.pop_back();
    } else {
      break;
    }
  }
  return std::string(trim(author));
}

std::string make_excerpt(std::string_view content, std::size_t start, std::size_t end) {
  if (content.empty()) return {};
  start = std::min(start, content.size());
  end = std::min(std::max(end, start), content.size());
  const std::size_t span = end - start;
  const std::size_t padding = span < kExcerptChars ? kExcerptChars - span : 0;
  std::size_t begin = start > padding / 2 ? start - padding / 2 : 0;
  std::size_t stop = std::min(content.size(), begin + kExcerptChars);
  if (stop - begin < kExcerptChars && stop > kExcerptChars) begin = stop - kExcerptChars;
  while (begin < stop && is_continuation(content[begin])) ++begin;
  while (stop < content.size() && is_continuation(content[stop])) ++stop;
  while (begin > 0 && begin < start && is_word_char(content[begin]) && is_word_char(content[begin - 1])) ++begin;
  while (stop > end && stop < content.size() && is_word_char(content[stop]) && is_word_char(content[stop - 1])) --stop;

  std::string excerpt;
  excerpt.reserve(stop - begin);
  bool pending_space = false;
  for (std::size_t index = begin; index < stop; ++index) {
    const char c = content[index];
    if (is_space(c)) {
      pending_space = !excerpt.empty();
      continue;
    }
    if (pending_space) {
      excerpt.push_back(' ');
      pending_space = false;
    }
    excerpt.push_back(c);
  }
  return decode_html_entities(excerpt);
}

std::string_view context_window(std::string_view content, std::size_t offset) {
  const std::size_t begin = offset > kContextRadius ? offset - kContextRadius : 0;
  const std::size_t end = std::min(content.size(), offset + kContextRadius);
  return content.substr(begin, end - begin);
}

Relation classify_isbn_context(std::string_view window) {
  const std::string lowered = ascii_lower(window);
  if (contains_word(lowered, "amazon")) return Relation::AmazonOrder;
  if (contains_word(lowered, "invoice") || contains_word(lowered, "abebooks") ||
      contains_phrase(lowered, "first edition") || contains_phrase(lowered, "rare book")) {
    return Relation::RareBookInvoice;
  }
  if (contains_word(lowered, "shipping") || contains_word(lowered, "fedex") ||
      contains_word(lowered, "ups") || contains_word(lowered, "manifest")) {
    return Relation::ShippingManifest;
  }
  return Relation::EmailMention;
}

bool within(std::size_t left, std::size_t right, std::size_t window) {
  return left > right ? left - right <= window : right - left <= window;
}

std::string title_alternatives(std::string_view title_capture) {
  return "(?:" + std::string(kQuotedTitle) + "|" + std::string(title_capture) + ")";
}

std::unique_ptr<re2::RE2> compile(const std::string& pattern) {
  auto regex = std::make_unique<re2::RE2>(pattern);
  if (!regex->ok()) {
    throw std::runtime_error("book signal pattern failed to compile: " + regex->error());
  }
  return regex;
}

}

struct BookSignalScanner::Impl {
  struct Spec {
    Spec(const std::string& pattern, Relation relation_value, double confidence_value,
         int title_first_value, int title_last_value, int author_group_value,
         int leading_group_value)
        : regex(pattern),
          relation(relation_value),
          confidence(confidence_value),
          title_first(title_first_value),
          title_last(title_last_value),
          author_group(author_group_value),
          leading_group(leading_group_value) {
      if (!regex.ok()) {
        throw std::runtime_error("book signal pattern failed to compile: " + regex.error());
      }
    }

    re2::RE2 regex;
    Relation relation;
    double confidence;
    int title_first;
    int title_last;
    int author_group;
    int leading_group;
  };

  Impl();
  std::vector<RawMention> scan(std::string_view source_dataset, std::string_view document_id,
                               std::string_view content) const;
  std::string clean_title(std::string_view raw, bool leading_fields) const;

  std::deque<Spec> specs;
  std::unique_ptr<re2::RE2> leading_label;
  std::unique_ptr<re2::RE2> leading_quote;
  std::unique_ptr<re2::RE2> trailing_format;
  std::unique_ptr<re2::RE2> trailing_price;
  std::unique_ptr<re2::RE2> trailing_separator;
  std::unique_ptr<re2::RE2> trailing_quote;
};

BookSignalScanner::Impl::Impl()
    : leading_label(compile(R"re((?i)^(?:ordered|item|product|title|description|item name|hardcover|paperback|kindle edition|kindle|audio cd|audiobook|mass market paperback)[ \t]*:[ \t]*)re")),
      leading_quote(compile(R"re(^["'“”‘’\(\[])re")),
      trailing_format(compile(
          R"re((?i)[ \t]*[\(\[]?[ \t]*(?:hardcover|paperback|kindle edition|mass market paperback|audio cd|audiobook|ebook|kindle)[ \t]*[\)\]]?$)re")),
      trailing_price(compile(R"re([ \t]*(?:-|–|—)?[ \t]*(?:USD|usd|\$|£|€)[ \t]*\d[\d.,]*$)re")),
      trailing_separator(compile(R"re([ \t]*(?:-|–|—|:|\||,)[ \t]*$)re")),
      trailing_quote(compile(R"re(["'“”‘’\)\]]$)re")) {
  specs.emplace_back(
      R"re((?im)\bordered[ \t]*:[ \t]*(?:"([^"\r\n]{2,180})"|'([^'\r\n]{2,180})'|([^\r\n]{2,300})))re",
      Relation::AmazonOrder, 0.85, 1, 3, -1, 3);

  specs.emplace_back(
      R"re((?im)^[ \t]*(?i:hardcover|paperback|kindle edition|mass market paperback|audio cd|audiobook)[ \t]*[:\-–—][ \t]*(?:"([^"\r\n]{2,180})"|'([^'\r\n]{2,180})'|([^\r\n]{2,300})))re",
      Relation::AmazonOrder, 0.85, 1, 3, -1, 3);

  specs.emplace_back(
      std::string(kTitleCapture) +
          R"re([ \t]*[\(\[]?[ \t]*(?i:hardcover|paperback|kindle edition|mass market paperback|audio cd)[ \t]*[\)\]]?)re",
      Relation::AmazonOrder, 0.85, 1, 1, -1, -1);

  specs.emplace_back(
      R"re((?im)^([^\r\n]{3,180})[ \t]*\r?\n(?:[ \t]*[^\r\n]{0,120}\r?\n){0,2}[ \t]*sold by[ \t]*:[ \t]*amazon(?:\.com)?)re",
      Relation::AmazonOrder, 0.85, 1, 1, -1, 1);

  specs.emplace_back(
      std::string(R"re((?i:\b(?:(?:first|annotated|illustrated|signed|limited|collector's|deluxe|rare)[ \t]+(?:edition|copy)[ \t]+of[ \t]+)))re") +
          title_alternatives(kTitleCapture),
      Relation::RareBookInvoice, 0.80, 1, 3, -1, -1);

  specs.emplace_back(
      std::string(R"re((?i:\b(?:(?:draft|unpublished|original|handwritten|final)[ \t]+)?manuscript[ \t]+(?:of|titled|called)[ \t]+))re") +
          title_alternatives(kTitleCapture),
      Relation::Manuscript, 0.80, 1, 3, -1, -1);

  specs.emplace_back(
      std::string(kRecommendationVerb) + R"re([^."\r\n]{0,40}?[\s\(\[\-–—:])re" +
          std::string(kQuotedTitle) + std::string(kAuthorCapture),
      Relation::EmailRecommendation, 0.75, 1, 2, 3, -1);

  specs.emplace_back(
      std::string(kRecommendationVerb) + R"re([^."\r\n]{0,30}?)re" +
          std::string(kTitlePhraseCapture) + std::string(kAuthorCapture),
      Relation::EmailRecommendation, 0.70, 1, 1, 2, -1);

  specs.emplace_back(
      std::string(R"re((?i:\b(?:reading|read|finished|book[ \t]+called|book[ \t]+titled|copy[ \t]+of|sent[ \t]+you|sending[ \t]+you)\b[^."\r\n]{0,40}?)[\s\(\[\-–—:])re") +
          std::string(kQuotedTitle) + std::string(kAuthorCapture),
      Relation::EmailMention, 0.70, 1, 2, 3, -1);

  specs.emplace_back(
      std::string(R"re((?i:\b(?:reading|read|finished)\b[ \t]+))re") +
          std::string(kTitlePhraseCapture) + std::string(kAuthorCapture),
      Relation::EmailMention, 0.65, 1, 1, 2, -1);
}

std::string BookSignalScanner::Impl::clean_title(std::string_view raw,
                                                        bool leading_fields) const {
  std::string text = decode_html_entities(trim(raw));
  for (int pass = 0; pass < 6; ++pass) {
    const std::string before = text;
    if (leading_fields) {
      re2::RE2::Replace(&text, *leading_label, "");
      re2::RE2::Replace(&text, *leading_quote, "");
    }
    re2::RE2::Replace(&text, *trailing_format, "");
    re2::RE2::Replace(&text, *trailing_price, "");
    re2::RE2::Replace(&text, *trailing_separator, "");
    re2::RE2::Replace(&text, *trailing_quote, "");
    text = std::string(trim(text));
    if (text == before) break;
  }
  return text;
}

std::vector<RawMention> BookSignalScanner::Impl::scan(std::string_view source_dataset,
                                                      std::string_view document_id,
                                                      std::string_view content) const {
  std::vector<RawMention> mentions;
  if (content.empty()) return mentions;

  const absl::string_view text(content.data(), content.size());

  for (const Spec& spec : specs) {
    absl::string_view matches[kMaxSubmatches];
    const int count = std::min<int>(kMaxSubmatches, spec.regex.NumberOfCapturingGroups() + 1);
    std::size_t position = 0;
    while (position <= content.size()) {
      if (!spec.regex.Match(text, position, content.size(), re2::RE2::UNANCHORED, matches, count)) {
        break;
      }
      const std::size_t match_start =
          static_cast<std::size_t>(matches[0].data() - content.data());
      const std::size_t match_end = match_start + matches[0].size();
      const std::size_t next = match_end > match_start ? match_end : match_start + 1;

      int title_group = -1;
      for (int group = spec.title_first; group <= spec.title_last && group < count; ++group) {
        if (matches[group].data() != nullptr) {
          title_group = group;
          break;
        }
      }
      if (title_group < 0) {
        position = next;
        continue;
      }

      const std::size_t title_offset =
          static_cast<std::size_t>(matches[title_group].data() - content.data());
      if (has_blocked_reading_trigger(content, title_offset)) {
        position = next;
        continue;
      }
      const std::size_t title_end = title_offset + matches[title_group].size();
      const std::string title = clean_title(
          std::string_view(matches[title_group].data(), matches[title_group].size()),
          spec.leading_group == title_group);
      if (!is_plausible_title(title)) {
        position = next;
        continue;
      }

      std::size_t resolved_offset = title_offset;
      const std::size_t located = content.find(title, title_offset);
      if (located != std::string_view::npos && located + title.size() <= title_end) {
        resolved_offset = located;
      }

      RawMention mention;
      mention.source_dataset = std::string(source_dataset);
      mention.document_id = std::string(document_id);
      mention.relation = spec.relation;
      mention.raw_title = title;
      mention.char_offset = resolved_offset;
      mention.excerpt = make_excerpt(content, resolved_offset, resolved_offset + title.size());
      mention.confidence = spec.confidence;

      if (spec.author_group >= 0 && spec.author_group < count &&
          matches[spec.author_group].data() != nullptr) {
        const std::string author = clean_author(std::string_view(
            matches[spec.author_group].data(), matches[spec.author_group].size()));
        if (is_plausible_author(author)) mention.raw_author = author;
      }

      mentions.push_back(std::move(mention));
      position = next;
    }
  }

  for (const isbn::IsbnMatch& match : isbn::extract_isbns(content)) {
    if (match.isbn13.empty()) continue;
    if (match.isbn10.has_value() && !admits_isbn10(content, match)) continue;
    const std::size_t offset = std::min(match.char_offset, content.size());
    const std::size_t span = std::max<std::size_t>(match.raw.size(), 1);

    RawMention mention;
    mention.source_dataset = std::string(source_dataset);
    mention.document_id = std::string(document_id);
    mention.relation = classify_isbn_context(context_window(content, offset));
    mention.confidence = 0.95;
    mention.isbn13 = match.isbn13;
    if (match.isbn10) mention.isbn10 = *match.isbn10;
    mention.char_offset = offset;
    mention.excerpt = make_excerpt(content, offset, offset + span);
    mentions.push_back(std::move(mention));
  }

  std::stable_sort(mentions.begin(), mentions.end(),
                   [](const RawMention& left, const RawMention& right) {
                     return left.char_offset < right.char_offset;
                   });

  std::vector<RawMention> kept;
  std::unordered_map<std::string, std::size_t> isbn_index;
  std::unordered_map<std::string, std::size_t> title_index;

  for (RawMention& mention : mentions) {
    const std::string title_key =
        mention.raw_title ? normalize_title(*mention.raw_title) : std::string();
    bool duplicate = false;
    if (mention.isbn13) {
      const auto found = isbn_index.find(*mention.isbn13);
      if (found != isbn_index.end()) {
        RawMention& existing = kept[found->second];
        if (mention.confidence > existing.confidence) existing = mention;
        duplicate = true;
      }
    }
    if (!duplicate && !title_key.empty()) {
      const auto found = title_index.find(title_key);
      if (found != title_index.end() &&
          within(mention.char_offset, kept[found->second].char_offset, kDuplicateWindow)) {
        if (mention.confidence > kept[found->second].confidence) {
          kept[found->second] = mention;
        }
        duplicate = true;
      }
    }
    if (duplicate) continue;

    const std::size_t index = kept.size();
    if (mention.isbn13) isbn_index.emplace(*mention.isbn13, index);
    if (!title_key.empty()) title_index[title_key] = index;
    kept.push_back(std::move(mention));
  }

  return kept;
}

BookSignalScanner::BookSignalScanner() : impl_(std::make_unique<Impl>()) {}

BookSignalScanner::~BookSignalScanner() = default;

BookSignalScanner::BookSignalScanner(BookSignalScanner&&) noexcept = default;

BookSignalScanner& BookSignalScanner::operator=(BookSignalScanner&&) noexcept = default;

std::vector<RawMention> BookSignalScanner::scan_document(std::string_view source_dataset,
                                                         std::string_view document_id,
                                                         std::string_view content) const {
  return impl_->scan(source_dataset, document_id, content);
}

}
