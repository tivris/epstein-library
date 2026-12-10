#include "epstein_library/catalog.hpp"
#include "epstein_library/text.hpp"
#include "epstein_library/vision.hpp"

#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

constexpr int kExitSuccess = 0;
constexpr int kExitFailure = 1;

struct OptionSpec {
  std::string_view name;
  bool takes_value;
};

constexpr OptionSpec kScanTextOptions[] = {
    {"--input", true}, {"--output", true}, {"--dataset", true}, {"--limit", true}, {"--threads", true}};

constexpr OptionSpec kTriageImageOptions[] = {
    {"--input", true}, {"--output", true}, {"--min-sharpness", true}};

constexpr OptionSpec kReconcileOptions[] = {
    {"--input", true}, {"--output", true}, {"--min-confidence", true}, {"--offline", false}, {"--cache-dir", true}};

constexpr std::string_view kUsage = R"(epstein-library <command> [options]

Commands:
  scan-text      Extract book mentions from an OCR parquet file or URL.
      --input <path-or-url>    Parquet file or http(s) URL to scan (required).
      --output <path>          Mentions JSONL output (required).
      --dataset <name>         Source dataset label.
      --limit <N>              Maximum rows to scan; 0 scans everything.
      --threads <N>            Worker threads; 0 selects automatically.

  triage-images  Score image sharpness and emit a triage JSONL.
      --input <dir>            Directory of images (required).
      --output <path>          Triage JSONL output (required).
      --min-sharpness <value>  Laplacian variance floor (default 60).

  reconcile      Merge mentions into a de-duplicated book catalog.
      --input <path>           Mentions JSONL (required).
      --output <path>          Catalog JSON output (required).
      --min-confidence <value> Minimum mention confidence, 0..1 (default 0.4).
      --offline                Never query OpenLibrary over the network.
      --cache-dir <dir>        OpenLibrary response cache directory.

  --help, -h     Print this help.
)";

using OptionValues = std::map<std::string, std::string, std::less<>>;

void print_usage(std::ostream& stream) { stream << kUsage; }

void report_error(std::string_view context, std::string_view message) {
  std::cerr << "error: " << context << ": " << message << "\n";
}

bool wants_help(const std::vector<std::string>& arguments) {
  if (arguments.empty()) return false;
  return arguments.front() == "--help" || arguments.front() == "-h";
}

bool parse_options(const std::vector<std::string>& arguments, std::span<const OptionSpec> specs,
                   OptionValues& values, std::string& error) {
  for (std::size_t index = 0; index < arguments.size(); ++index) {
    const std::string& token = arguments[index];
    std::string name = token;
    std::optional<std::string> inline_value;
    if (const std::size_t separator = token.find('='); separator != std::string::npos) {
      name = token.substr(0, separator);
      inline_value = token.substr(separator + 1);
    }
    const OptionSpec* spec = nullptr;
    for (const OptionSpec& candidate : specs) {
      if (candidate.name == name) {
        spec = &candidate;
        break;
      }
    }
    if (spec == nullptr) {
      error = "unknown option '" + name + "'";
      return false;
    }
    if (!spec->takes_value) {
      if (inline_value.has_value()) {
        error = "option '" + name + "' does not take a value";
        return false;
      }
      values[std::string(spec->name)] = std::string{};
      continue;
    }
    if (inline_value.has_value()) {
      values[std::string(spec->name)] = *inline_value;
      continue;
    }
    if (index + 1 >= arguments.size()) {
      error = "option '" + name + "' requires a value";
      return false;
    }
    const std::string& next = arguments[index + 1];
    if (next.starts_with("--")) {
      error = "option '" + name + "' requires a value, but '" + next + "' is another option (use " + name + "=" +
              next + " when that is the value)";
      return false;
    }
    ++index;
    values[std::string(spec->name)] = arguments[index];
  }
  return true;
}

const std::string* find_option(const OptionValues& values, std::string_view name) {
  const auto found = values.find(name);
  return found == values.end() ? nullptr : &found->second;
}

bool require_option(const OptionValues& values, std::string_view name, std::string& target, std::string& error) {
  const std::string* value = find_option(values, name);
  if (value == nullptr || value->empty()) {
    error = "missing required option " + std::string(name);
    return false;
  }
  target = *value;
  return true;
}

std::optional<std::size_t> parse_count(std::string_view text) {
  if (text.empty()) return std::nullopt;
  std::size_t value = 0;
  const auto [end, status] = std::from_chars(text.data(), text.data() + text.size(), value);
  if (status != std::errc{} || end != text.data() + text.size()) return std::nullopt;
  return value;
}

std::optional<double> parse_decimal(std::string_view text) {
  if (text.empty()) return std::nullopt;
  const std::string buffer(text);
  char* end = nullptr;
  errno = 0;
  const double value = std::strtod(buffer.c_str(), &end);
  if (end != buffer.c_str() + buffer.size() || errno == ERANGE || !std::isfinite(value)) return std::nullopt;
  return value;
}

bool take_count_option(const OptionValues& values, std::string_view name, std::size_t& target, std::string& error) {
  const std::string* value = find_option(values, name);
  if (value == nullptr) return true;
  const std::optional<std::size_t> parsed = parse_count(*value);
  if (!parsed.has_value()) {
    error = "option '" + std::string(name) + "' expects a non-negative integer, got '" + *value + "'";
    return false;
  }
  target = *parsed;
  return true;
}

int run_scan_text(const std::vector<std::string>& arguments) {
  if (wants_help(arguments)) {
    print_usage(std::cout);
    return kExitSuccess;
  }
  OptionValues values;
  std::string error;
  if (!parse_options(arguments, kScanTextOptions, values, error)) {
    report_error("scan-text", error);
    return kExitFailure;
  }

  el::text::ScanOptions options;
  std::string output;
  if (!require_option(values, "--input", options.input_parquet, error)) {
    report_error("scan-text", error);
    return kExitFailure;
  }
  if (!require_option(values, "--output", output, error)) {
    report_error("scan-text", error);
    return kExitFailure;
  }
  options.output_path = output;
  if (const std::string* dataset = find_option(values, "--dataset"); dataset != nullptr) {
    if (dataset->empty()) {
      report_error("scan-text", "option '--dataset' requires a value");
      return kExitFailure;
    }
    options.source_dataset = *dataset;
  }
  if (!take_count_option(values, "--limit", options.max_rows, error) ||
      !take_count_option(values, "--threads", options.threads, error)) {
    report_error("scan-text", error);
    return kExitFailure;
  }

  el::text::ScanStats stats;
  const int status = el::text::run_scan(options, &stats);
  if (status != 0) {
    report_error("scan-text", "run failed with exit code " + std::to_string(status));
    return status;
  }
  std::cout << "scan-text: " << stats.documents_scanned << " documents, " << stats.documents_with_hits
            << " with hits, " << stats.mentions_extracted << " mentions -> " << options.output_path.string()
            << "\n";
  return kExitSuccess;
}

int run_triage_images(const std::vector<std::string>& arguments) {
  if (wants_help(arguments)) {
    print_usage(std::cout);
    return kExitSuccess;
  }
  OptionValues values;
  std::string error;
  if (!parse_options(arguments, kTriageImageOptions, values, error)) {
    report_error("triage-images", error);
    return kExitFailure;
  }

  std::string input;
  std::string output;
  if (!require_option(values, "--input", input, error) || !require_option(values, "--output", output, error)) {
    report_error("triage-images", error);
    return kExitFailure;
  }

  el::vision::TriageOptions options;
  options.input_dir = input;
  options.output_path = output;
  if (const std::string* sharpness = find_option(values, "--min-sharpness"); sharpness != nullptr) {
    const std::optional<double> parsed = parse_decimal(*sharpness);
    if (!parsed.has_value() || *parsed < 0.0) {
      report_error("triage-images", "option '--min-sharpness' expects a non-negative number, got '" + *sharpness +
                                        "'");
      return kExitFailure;
    }
    options.min_sharpness = *parsed;
  }

  std::error_code lookup_error;
  if (!std::filesystem::is_directory(options.input_dir, lookup_error)) {
    report_error("triage-images", "input directory not found: " + options.input_dir.string());
    return kExitFailure;
  }

  const int status = el::vision::run_triage(options);
  if (status != 0) {
    report_error("triage-images", "run failed with exit code " + std::to_string(status));
    return status;
  }
  std::cout << "triage-images: -> " << options.output_path.string() << "\n";
  return kExitSuccess;
}

int run_reconcile_command(const std::vector<std::string>& arguments) {
  if (wants_help(arguments)) {
    print_usage(std::cout);
    return kExitSuccess;
  }
  OptionValues values;
  std::string error;
  if (!parse_options(arguments, kReconcileOptions, values, error)) {
    report_error("reconcile", error);
    return kExitFailure;
  }

  std::string input;
  std::string output;
  if (!require_option(values, "--input", input, error) || !require_option(values, "--output", output, error)) {
    report_error("reconcile", error);
    return kExitFailure;
  }

  el::catalog::ReconcileOptions options;
  options.mentions_jsonl = input;
  options.output_catalog_json = output;
  if (const std::string* confidence = find_option(values, "--min-confidence"); confidence != nullptr) {
    const std::optional<double> parsed = parse_decimal(*confidence);
    if (!parsed.has_value() || *parsed < 0.0 || *parsed > 1.0) {
      report_error("reconcile", "option '--min-confidence' expects a number between 0 and 1, got '" + *confidence +
                                    "'");
      return kExitFailure;
    }
    options.min_confidence = *parsed;
  }
  if (values.contains("--offline")) options.openlibrary.offline = true;
  if (const std::string* cache_dir = find_option(values, "--cache-dir"); cache_dir != nullptr) {
    if (cache_dir->empty()) {
      report_error("reconcile", "option '--cache-dir' requires a value");
      return kExitFailure;
    }
    options.openlibrary.cache_dir = *cache_dir;
  }

  el::catalog::ReconcileStats stats;
  const int status = el::catalog::run_reconcile(options, &stats);
  if (status != 0) {
    report_error("reconcile", "run failed with exit code " + std::to_string(status) + " (input: " +
                                  options.mentions_jsonl.string() + ", output: " +
                                  options.output_catalog_json.string() + ")");
    return status;
  }
  std::cout << "reconcile: " << stats.books_emitted << " books from " << stats.mentions_kept << " of "
            << stats.mentions_loaded << " mentions, " << stats.openlibrary_resolved
            << " resolved via OpenLibrary -> " << options.output_catalog_json.string() << "\n";
  return kExitSuccess;
}

}

int main(int argc, char** argv) {
  if (argc <= 0 || argv == nullptr) {
    print_usage(std::cerr);
    return kExitFailure;
  }
  const std::vector<std::string> arguments(argv + 1, argv + argc);
  if (arguments.empty()) {
    print_usage(std::cerr);
    return kExitFailure;
  }

  const std::string& command = arguments.front();
  if (command == "--help" || command == "-h" || command == "help") {
    print_usage(std::cout);
    return kExitSuccess;
  }

  const std::vector<std::string> rest(arguments.begin() + 1, arguments.end());
  if (command == "scan-text") return run_scan_text(rest);
  if (command == "triage-images") return run_triage_images(rest);
  if (command == "reconcile") return run_reconcile_command(rest);

  std::cerr << "error: unknown command '" << command << "'\n\n";
  print_usage(std::cerr);
  return kExitFailure;
}
