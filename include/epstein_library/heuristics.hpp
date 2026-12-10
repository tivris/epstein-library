#pragma once

#include "epstein_library/types.hpp"

#include <memory>
#include <string_view>
#include <vector>

namespace el::text {

class BookSignalScanner {
 public:
  BookSignalScanner();
  ~BookSignalScanner();
  BookSignalScanner(BookSignalScanner&&) noexcept;
  BookSignalScanner& operator=(BookSignalScanner&&) noexcept;
  BookSignalScanner(const BookSignalScanner&) = delete;
  BookSignalScanner& operator=(const BookSignalScanner&) = delete;

  std::vector<RawMention> scan_document(std::string_view source_dataset,
                                        std::string_view document_id,
                                        std::string_view content) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}
