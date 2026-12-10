#include "epstein_library/isbn.hpp"
#include "epstein_library/openlibrary.hpp"

#include <curl/curl.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace el::catalog {
namespace {

using json = nlohmann::json;

constexpr std::size_t kMaxAuthors = 32;
constexpr std::size_t kMaxSubjects = 10;
constexpr std::size_t kMaxResponseBytes = 8ULL * 1024ULL * 1024ULL;
constexpr long kMaxRedirects = 5L;

struct HttpResponse {
  bool transported = false;
  long status = 0;
  std::string body;
};

class CurlRuntime {
 public:
  CurlRuntime() { curl_global_init(CURL_GLOBAL_DEFAULT); }
  CurlRuntime(const CurlRuntime&) = delete;
  CurlRuntime& operator=(const CurlRuntime&) = delete;
  ~CurlRuntime() { curl_global_cleanup(); }
};

void ensure_curl_runtime() {
  static const CurlRuntime runtime;
  static_cast<void>(runtime);
}

struct CurlDeleter {
  void operator()(CURL* handle) const {
    if (handle != nullptr) {
      curl_easy_cleanup(handle);
    }
  }
};

using CurlHandle = std::unique_ptr<CURL, CurlDeleter>;

std::size_t write_body(char* data, std::size_t size, std::size_t count, void* user_data) {
  auto* body = static_cast<std::string*>(user_data);
  const std::size_t bytes = size * count;
  if (body->size() >= kMaxResponseBytes || bytes > kMaxResponseBytes - body->size()) {
    return 0;
  }
  body->append(data, bytes);
  return bytes;
}

std::mutex& request_gate() {
  static std::mutex gate;
  return gate;
}

std::optional<std::chrono::steady_clock::time_point>& last_request_at() {
  static std::optional<std::chrono::steady_clock::time_point> stamp;
  return stamp;
}

void await_request_slot(int min_delay_ms) {
  const std::chrono::milliseconds delay(std::max(min_delay_ms, 0));
  std::lock_guard<std::mutex> guard(request_gate());
  auto& stamp = last_request_at();
  if (stamp.has_value() && delay.count() > 0) {
    const auto earliest = *stamp + delay;
    const auto now = std::chrono::steady_clock::now();
    if (now < earliest) {
      std::this_thread::sleep_for(earliest - now);
    }
  }
  stamp = std::chrono::steady_clock::now();
}

HttpResponse http_get(const OpenLibraryConfig& config, const std::string& url) {
  ensure_curl_runtime();
  HttpResponse response;
  CurlHandle handle(curl_easy_init());
  if (!handle) {
    return response;
  }
  curl_easy_setopt(handle.get(), CURLOPT_URL, url.c_str());
  curl_easy_setopt(handle.get(), CURLOPT_USERAGENT, config.user_agent.c_str());
  const long timeout_seconds = std::max(config.timeout_seconds, 1);
  curl_easy_setopt(handle.get(), CURLOPT_TIMEOUT, timeout_seconds);
  curl_easy_setopt(handle.get(), CURLOPT_CONNECTTIMEOUT, timeout_seconds);
  curl_easy_setopt(handle.get(), CURLOPT_MAXREDIRS, kMaxRedirects);
  curl_easy_setopt(handle.get(), CURLOPT_FOLLOWLOCATION, 1L);
  curl_easy_setopt(handle.get(), CURLOPT_NOSIGNAL, 1L);
  curl_easy_setopt(handle.get(), CURLOPT_WRITEFUNCTION, &write_body);
  curl_easy_setopt(handle.get(), CURLOPT_WRITEDATA, &response.body);
  if (curl_easy_perform(handle.get()) != CURLE_OK) {
    response.body.clear();
    return response;
  }
  long status = 0;
  curl_easy_getinfo(handle.get(), CURLINFO_RESPONSE_CODE, &status);
  response.transported = true;
  response.status = status;
  return response;
}

std::string normalize_isbn(std::string_view isbn) {
  std::string digits;
  digits.reserve(isbn.size());
  for (const char raw : isbn) {
    const char character = static_cast<char>(std::toupper(static_cast<unsigned char>(raw)));
    if (std::isdigit(static_cast<unsigned char>(character)) != 0 || character == 'X') {
      digits.push_back(character);
    }
  }
  return digits;
}

std::string strip_prefix(std::string value, std::string_view prefix) {
  if (value.starts_with(prefix)) {
    value.erase(0, prefix.size());
  }
  return value;
}

std::string identifier_from_key(std::string_view key, std::string_view prefix) {
  std::string identifier = strip_prefix(std::string(key), prefix);
  const std::size_t separator = identifier.find('/');
  if (separator != std::string::npos) {
    identifier.erase(separator);
  }
  return identifier;
}

std::optional<std::string> read_cache_file(const std::filesystem::path& path) {
  std::error_code error;
  if (!std::filesystem::is_regular_file(path, error) || error) {
    return std::nullopt;
  }
  std::ifstream input(path, std::ios::binary);
  if (!input.is_open()) {
    return std::nullopt;
  }
  std::string contents((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
  if (contents.empty()) {
    return std::nullopt;
  }
  return contents;
}

bool write_cache_file(const std::filesystem::path& path, std::string_view contents) {
  std::error_code error;
  const std::filesystem::path parent = path.parent_path();
  if (!parent.empty()) {
    std::filesystem::create_directories(parent, error);
    if (error) {
      return false;
    }
  }
  std::filesystem::path temporary = path;
  temporary += ".tmp";
  {
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    if (!output.is_open()) {
      return false;
    }
    output.write(contents.data(), static_cast<std::streamsize>(contents.size()));
    output.flush();
    if (!output.good()) {
      output.close();
      std::filesystem::remove(temporary, error);
      return false;
    }
  }
  std::filesystem::rename(temporary, path, error);
  if (error) {
    std::filesystem::remove(temporary, error);
    return false;
  }
  return true;
}

std::string search_cache_key(std::string_view title, std::string_view author) {
  std::uint64_t digest = 14695981039346656037ULL;
  const auto absorb = [&digest](std::string_view text) {
    for (const char raw : text) {
      digest ^= static_cast<std::uint64_t>(static_cast<unsigned char>(raw));
      digest *= 1099511628211ULL;
    }
  };
  absorb(title);
  absorb(std::string_view("\x1f", 1));
  absorb(author);
  std::ostringstream stream;
  stream << std::hex << std::setfill('0') << std::setw(16) << digest;
  return "search_" + stream.str();
}

std::string join_url(std::string_view base, std::string_view path) {
  std::string root(base);
  while (root.size() > 1 && root.back() == '/') {
    root.pop_back();
  }
  return root + std::string(path);
}

std::string url_encode(std::string_view value) {
  ensure_curl_runtime();
  CurlHandle handle(curl_easy_init());
  if (!handle) {
    return {};
  }
  const std::string owned(value);
  char* escaped = curl_easy_escape(handle.get(), owned.c_str(), static_cast<int>(owned.size()));
  if (escaped == nullptr) {
    return {};
  }
  std::string encoded(escaped);
  curl_free(escaped);
  return encoded;
}

bool parses_as_json(std::string_view body) {
  return !json::parse(body.begin(), body.end(), nullptr, false).is_discarded();
}

std::optional<std::string> load_body(const OpenLibraryConfig& config, const std::string& cache_key,
                                     const std::string& url) {
  const std::filesystem::path path = config.cache_dir / (cache_key + ".json");
  if (const auto cached = read_cache_file(path); cached.has_value()) {
    if (parses_as_json(*cached)) {
      return cached;
    }
    if (config.offline) {
      return std::nullopt;
    }
    std::error_code error;
    std::filesystem::remove(path, error);
  } else if (config.offline) {
    return std::nullopt;
  }
  await_request_slot(config.min_delay_ms);
  const HttpResponse response = http_get(config, url);
  if (!response.transported || response.status != 200 || response.body.empty()) {
    return std::nullopt;
  }
  write_cache_file(path, response.body);
  return response.body;
}

const json* find_member(const json& node, const char* key) {
  if (!node.is_object()) {
    return nullptr;
  }
  const auto position = node.find(key);
  if (position == node.end()) {
    return nullptr;
  }
  return std::addressof(*position);
}

std::optional<std::string> string_field(const json& node, const char* key) {
  const json* value = find_member(node, key);
  if (value == nullptr || !value->is_string()) {
    return std::nullopt;
  }
  std::string text = value->get<std::string>();
  if (text.empty()) {
    return std::nullopt;
  }
  return text;
}

std::vector<std::string> name_list(const json& node, const char* key, std::size_t limit) {
  std::vector<std::string> names;
  const json* list = find_member(node, key);
  if (list == nullptr || !list->is_array()) {
    return names;
  }
  for (const json& item : *list) {
    if (names.size() >= limit) {
      break;
    }
    if (item.is_string()) {
      std::string value = item.get<std::string>();
      if (!value.empty()) {
        names.push_back(std::move(value));
      }
    } else if (item.is_object()) {
      if (auto value = string_field(item, "name"); value.has_value()) {
        names.push_back(std::move(*value));
      }
    }
  }
  return names;
}

std::optional<int> year_from_text(std::string_view text) {
  for (std::size_t index = 0; index + 4 <= text.size(); ++index) {
    const std::string_view window = text.substr(index, 4);
    bool all_digits = true;
    for (const char character : window) {
      if (std::isdigit(static_cast<unsigned char>(character)) == 0) {
        all_digits = false;
        break;
      }
    }
    if (!all_digits) {
      continue;
    }
    const bool bounded_before =
        index == 0 || std::isdigit(static_cast<unsigned char>(text[index - 1])) == 0;
    const bool bounded_after =
        index + 4 == text.size() || std::isdigit(static_cast<unsigned char>(text[index + 4])) == 0;
    if (!bounded_before || !bounded_after) {
      continue;
    }
    const int year = std::stoi(std::string(window));
    if (year >= 1000 && year <= 2100) {
      return year;
    }
  }
  return std::nullopt;
}

std::optional<int> year_field(const json& node, const char* key) {
  const json* value = find_member(node, key);
  if (value == nullptr) {
    return std::nullopt;
  }
  if (value->is_number_unsigned()) {
    const std::uint64_t magnitude = value->get<std::uint64_t>();
    if (magnitude > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) {
      return std::nullopt;
    }
    const auto year = static_cast<long long>(magnitude);
    if (year >= 1000 && year <= 2100) {
      return static_cast<int>(year);
    }
    return std::nullopt;
  }
  if (value->is_number_integer()) {
    const long long year = value->get<long long>();
    if (year >= 1000 && year <= 2100) {
      return static_cast<int>(year);
    }
    return std::nullopt;
  }
  if (value->is_string()) {
    return year_from_text(value->get<std::string>());
  }
  return std::nullopt;
}

std::optional<std::string> isbn_from_list(const json& node, const char* key, std::size_t length) {
  const json* list = find_member(node, key);
  if (list == nullptr || !list->is_array()) {
    return std::nullopt;
  }
  for (const json& item : *list) {
    if (!item.is_string()) {
      continue;
    }
    std::string candidate = normalize_isbn(item.get<std::string>());
    if (candidate.size() == length) {
      return candidate;
    }
  }
  return std::nullopt;
}

std::optional<std::string> identifier_isbn(const json& entry, const char* key, std::size_t length) {
  const json* identifiers = find_member(entry, "identifiers");
  if (identifiers == nullptr) {
    return std::nullopt;
  }
  return isbn_from_list(*identifiers, key, length);
}

std::optional<OpenLibraryWork> parse_book(const std::string& body, const std::string& isbn) {
  const json root = json::parse(body, nullptr, false);
  if (root.is_discarded() || !root.is_object() || root.empty()) {
    return std::nullopt;
  }
  const auto exact = root.find("ISBN:" + isbn);
  if (exact == root.end() || !exact->is_object()) {
    return std::nullopt;
  }
  const json& entry = *exact;
  const auto title = string_field(entry, "title");
  if (!title.has_value()) {
    return std::nullopt;
  }
  OpenLibraryWork work;
  work.title = *title;
  if (const json* works = find_member(entry, "works");
      works != nullptr && works->is_array() && !works->empty()) {
    if (const auto key = string_field(works->front(), "key"); key.has_value()) {
      work.work_id = identifier_from_key(*key, "/works/");
    }
  }
  if (work.work_id.empty()) {
    if (const auto key = string_field(entry, "key"); key.has_value()) {
      work.work_id = identifier_from_key(*key, "/books/");
    }
  }
  work.authors = name_list(entry, "authors", kMaxAuthors);
  work.subjects = name_list(entry, "subjects", kMaxSubjects);
  if (auto year = year_field(entry, "publish_date"); year.has_value()) {
    work.first_publish_year = year;
  } else {
    work.first_publish_year = year_field(entry, "publish_year");
  }
  work.isbn13 = identifier_isbn(entry, "isbn_13", 13);
  work.isbn10 = identifier_isbn(entry, "isbn_10", 10);
  if (!work.isbn13.has_value() && isbn.size() == 13) {
    work.isbn13 = isbn;
  }
  if (!work.isbn10.has_value() && isbn.size() == 10) {
    work.isbn10 = isbn;
  }
  return work;
}

std::optional<OpenLibraryWork> parse_search(const std::string& body) {
  const json root = json::parse(body, nullptr, false);
  if (root.is_discarded() || !root.is_object()) {
    return std::nullopt;
  }
  const json* docs = find_member(root, "docs");
  if (docs == nullptr || !docs->is_array() || docs->empty()) {
    return std::nullopt;
  }
  const json& doc = docs->front();
  if (!doc.is_object()) {
    return std::nullopt;
  }
  const auto title = string_field(doc, "title");
  if (!title.has_value()) {
    return std::nullopt;
  }
  OpenLibraryWork work;
  work.title = *title;
  if (const auto key = string_field(doc, "key"); key.has_value()) {
    work.work_id = identifier_from_key(*key, "/works/");
  }
  work.authors = name_list(doc, "author_name", kMaxAuthors);
  work.first_publish_year = year_field(doc, "first_publish_year");
  work.subjects = name_list(doc, "subject", kMaxSubjects);
  if (const json* isbns = find_member(doc, "isbn"); isbns != nullptr && isbns->is_array()) {
    for (const json& item : *isbns) {
      if (!item.is_string()) {
        continue;
      }
      std::string candidate = normalize_isbn(item.get<std::string>());
      if (candidate.size() == 13 && !work.isbn13.has_value()) {
        work.isbn13 = candidate;
      } else if (candidate.size() == 10 && !work.isbn10.has_value()) {
        work.isbn10 = candidate;
      }
      if (work.isbn13.has_value() && work.isbn10.has_value()) {
        break;
      }
    }
  }
  return work;
}

}

OpenLibraryClient::OpenLibraryClient(OpenLibraryConfig config) : config_(std::move(config)) {}

std::optional<OpenLibraryWork> OpenLibraryClient::lookup_by_isbn(std::string_view isbn) const {
  const std::string normalized = normalize_isbn(isbn);
  const bool valid = (normalized.size() == 10 && el::isbn::is_valid_isbn10(normalized)) ||
                     (normalized.size() == 13 && el::isbn::is_valid_isbn13(normalized));
  if (!valid) {
    return std::nullopt;
  }
  const std::string url = join_url(config_.base_url,
                                   "/api/books?bibkeys=ISBN:" + normalized +
                                       "&format=json&jscmd=data");
  const auto body = load_body(config_, "isbn_" + normalized, url);
  if (!body.has_value()) {
    return std::nullopt;
  }
  return parse_book(*body, normalized);
}

std::optional<OpenLibraryWork> OpenLibraryClient::search_title_author(std::string_view title,
                                                                      std::string_view author) const {
  if (title.empty()) {
    return std::nullopt;
  }
  const std::string encoded_title = url_encode(title);
  if (encoded_title.empty()) {
    return std::nullopt;
  }
  const std::string encoded_author = url_encode(author);
  std::string query = "/search.json?title=" + encoded_title;
  if (!encoded_author.empty()) {
    query += "&author=" + encoded_author;
  }
  query += "&limit=3";
  const auto body =
      load_body(config_, search_cache_key(title, author), join_url(config_.base_url, query));
  if (!body.has_value()) {
    return std::nullopt;
  }
  return parse_search(*body);
}

}
