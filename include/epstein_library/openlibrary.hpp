#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace el::catalog {

struct OpenLibraryWork {
  std::string work_id;
  std::string title;
  std::vector<std::string> authors;
  std::optional<int> first_publish_year;
  std::optional<std::string> isbn10;
  std::optional<std::string> isbn13;
  std::vector<std::string> subjects;
};

struct OpenLibraryConfig {
  std::filesystem::path cache_dir = "data/processed/openlibrary_cache";
  std::string base_url = "https://openlibrary.org";
  std::string user_agent = "epstein-library/0.2 (+https://github.com/tivris/epstein-library)";
  int timeout_seconds = 10;
  int min_delay_ms = 150;
  bool offline = false;
};

class OpenLibraryClient {
 public:
  explicit OpenLibraryClient(OpenLibraryConfig config = {});

  std::optional<OpenLibraryWork> lookup_by_isbn(std::string_view isbn) const;
  std::optional<OpenLibraryWork> search_title_author(std::string_view title,
                                                     std::string_view author = {}) const;

 private:
  OpenLibraryConfig config_;
};

}
