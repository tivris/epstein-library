#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace el::catalog {

struct CatalogEntry {
  std::string id;
  std::string title;
  std::vector<std::string> authors;
  std::string normalized_title;
};

struct FuzzyMatch {
  std::size_t entry_index = 0;
  double score = 0.0;
};

std::string normalize_bibliographic_text(std::string_view text);
std::size_t levenshtein_distance(std::string_view a, std::string_view b);
double trigram_similarity(std::string_view a, std::string_view b);

class BibliographicIndex {
 public:
  void add(CatalogEntry entry);
  std::size_t size() const noexcept;
  const CatalogEntry& at(std::size_t index) const;
  std::vector<FuzzyMatch> query(std::string_view raw_title,
                                std::size_t top_k = 5,
                                double min_score = 0.5) const;

 private:
  std::vector<CatalogEntry> entries_;
  std::vector<std::vector<std::size_t>> postings_;
  std::vector<std::string> trigram_vocab_;
};

}
