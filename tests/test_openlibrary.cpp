#include "epstein_library/openlibrary.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <csignal>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <iterator>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

namespace {

using el::catalog::OpenLibraryClient;
using el::catalog::OpenLibraryConfig;
using el::catalog::OpenLibraryWork;
using Clock = std::chrono::steady_clock;

std::string g_scenario = "startup";
int g_checks = 0;
int g_failures = 0;

void check(bool condition, const char* expression, int line) {
  ++g_checks;
  if (!condition) {
    ++g_failures;
    std::cerr << "FAIL [" << g_scenario << "] line " << line << ": " << expression << "\n";
  }
}

#define CHECK(expression) check((expression), #expression, __LINE__)

void begin_scenario(std::string_view name) { g_scenario = std::string(name); }

long long elapsed_ms(Clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
}

bool contains(std::string_view text, std::string_view needle) {
  return text.find(needle) != std::string_view::npos;
}

bool starts_with(std::string_view text, std::string_view prefix) { return text.starts_with(prefix); }

std::string trim(std::string text) {
  const auto not_space = [](unsigned char character) { return std::isspace(character) == 0; };
  text.erase(text.begin(), std::find_if(text.begin(), text.end(), not_space));
  text.erase(std::find_if(text.rbegin(), text.rend(), not_space).base(), text.end());
  return text;
}

std::string lowercase(std::string text) {
  for (char& character : text) {
    character = static_cast<char>(std::tolower(static_cast<unsigned char>(character)));
  }
  return text;
}

std::string read_text(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input.is_open()) {
    return {};
  }
  return std::string((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
}

void write_text(const std::filesystem::path& path, std::string_view contents) {
  std::error_code error;
  if (!path.parent_path().empty()) {
    std::filesystem::create_directories(path.parent_path(), error);
  }
  std::ofstream output(path, std::ios::binary | std::ios::trunc);
  output.write(contents.data(), static_cast<std::streamsize>(contents.size()));
}

std::size_t count_temp_files(const std::filesystem::path& directory) {
  std::size_t total = 0;
  std::error_code error;
  if (!std::filesystem::is_directory(directory, error) || error) {
    return total;
  }
  for (const auto& entry : std::filesystem::directory_iterator(directory, error)) {
    std::error_code entry_error;
    if (!entry.is_regular_file(entry_error) || entry_error) {
      continue;
    }
    if (entry.path().filename().string().ends_with(".tmp")) {
      ++total;
    }
  }
  return total;
}

std::vector<std::filesystem::path> cache_files(const std::filesystem::path& directory,
                                               std::string_view prefix) {
  std::vector<std::filesystem::path> files;
  std::error_code error;
  if (!std::filesystem::is_directory(directory, error) || error) {
    return files;
  }
  for (const auto& entry : std::filesystem::directory_iterator(directory, error)) {
    std::error_code entry_error;
    if (!entry.is_regular_file(entry_error) || entry_error) {
      continue;
    }
    const std::string name = entry.path().filename().string();
    if (starts_with(name, prefix) && name.ends_with(".json")) {
      files.push_back(entry.path());
    }
  }
  std::sort(files.begin(), files.end());
  return files;
}

class TempDir {
 public:
  explicit TempDir(std::string_view label) {
    static std::atomic<int> counter{0};
    path_ = std::filesystem::temp_directory_path() /
            ("el_openlibrary_" + std::string(label) + "_" + std::to_string(::getpid()) + "_" +
             std::to_string(counter.fetch_add(1)));
    std::error_code error;
    std::filesystem::remove_all(path_, error);
    std::filesystem::create_directories(path_, error);
  }

  TempDir(const TempDir&) = delete;
  TempDir& operator=(const TempDir&) = delete;

  ~TempDir() {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
  }

  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

std::filesystem::path isbn_cache_path(const std::filesystem::path& directory,
                                      std::string_view isbn) {
  return directory / ("isbn_" + std::string(isbn) + ".json");
}

struct HttpReply {
  int status = 200;
  std::vector<std::pair<std::string, std::string>> headers;
  std::string body;
};

struct RecordedRequest {
  std::string method;
  std::string target;
  std::map<std::string, std::string> headers;
  Clock::time_point received_at;
};

std::string reason_phrase(int status) {
  switch (status) {
    case 200:
      return "OK";
    case 302:
      return "Found";
    case 404:
      return "Not Found";
    case 500:
      return "Internal Server Error";
    default:
      return "Status";
  }
}

std::string encode_reply(const HttpReply& reply) {
  std::string response = "HTTP/1.1 " + std::to_string(reply.status) + " " +
                         reason_phrase(reply.status) + "\r\n";
  for (const auto& [name, value] : reply.headers) {
    response += name + ": " + value + "\r\n";
  }
  response += "Content-Length: " + std::to_string(reply.body.size()) + "\r\n";
  response += "Connection: close\r\n\r\n";
  response += reply.body;
  return response;
}

class LoopbackServer {
 public:
  using Handler = std::function<HttpReply(const RecordedRequest&)>;

  explicit LoopbackServer(Handler handler) : handler_(std::move(handler)) {
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
      throw std::runtime_error("loopback socket() failed");
    }
    const int reuse = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse));
    sockaddr_in address{};
    address.sin_family = AF_INET;
    address.sin_port = 0;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&address), sizeof(address)) != 0) {
      ::close(listen_fd_);
      listen_fd_ = -1;
      throw std::runtime_error("loopback bind() failed");
    }
    if (::listen(listen_fd_, 16) != 0) {
      ::close(listen_fd_);
      listen_fd_ = -1;
      throw std::runtime_error("loopback listen() failed");
    }
    socklen_t length = static_cast<socklen_t>(sizeof(address));
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&address), &length) != 0) {
      ::close(listen_fd_);
      listen_fd_ = -1;
      throw std::runtime_error("loopback getsockname() failed");
    }
    port_ = ntohs(address.sin_port);
    worker_ = std::thread([this] { serve(); });
  }

  LoopbackServer(const LoopbackServer&) = delete;
  LoopbackServer& operator=(const LoopbackServer&) = delete;

  ~LoopbackServer() {
    stop();
    if (listen_fd_ >= 0) {
      ::close(listen_fd_);
      listen_fd_ = -1;
    }
  }

  void stop() {
    stop_.store(true);
    if (worker_.joinable()) {
      worker_.join();
    }
  }

  std::string base_url() const { return "http://127.0.0.1:" + std::to_string(port_); }

  std::vector<RecordedRequest> requests() const {
    std::lock_guard<std::mutex> guard(requests_mutex_);
    return requests_;
  }

 private:
  void serve() {
    while (!stop_.load()) {
      pollfd descriptor{listen_fd_, POLLIN, 0};
      const int ready = ::poll(&descriptor, 1, 20);
      if (ready <= 0) {
        continue;
      }
      const int client = ::accept(listen_fd_, nullptr, nullptr);
      if (client < 0) {
        continue;
      }
      handle_client(client);
      ::close(client);
    }
  }

  void handle_client(int client) {
    std::string raw;
    char buffer[4096];
    while (raw.find("\r\n\r\n") == std::string::npos && raw.size() < 65536) {
      const ssize_t received = ::recv(client, buffer, sizeof(buffer), 0);
      if (received <= 0) {
        break;
      }
      raw.append(buffer, static_cast<std::size_t>(received));
    }
    if (raw.find("\r\n\r\n") == std::string::npos) {
      return;
    }
    const std::size_t request_line_end = raw.find("\r\n");
    const std::string request_line = raw.substr(0, request_line_end);
    const std::size_t first_space = request_line.find(' ');
    if (first_space == std::string::npos) {
      return;
    }
    const std::size_t second_space = request_line.find(' ', first_space + 1);
    RecordedRequest request;
    request.received_at = Clock::now();
    request.method = request_line.substr(0, first_space);
    request.target = second_space == std::string::npos
                         ? request_line.substr(first_space + 1)
                         : request_line.substr(first_space + 1, second_space - first_space - 1);
    std::size_t position = request_line_end + 2;
    while (position < raw.size()) {
      const std::size_t header_end = raw.find("\r\n", position);
      if (header_end == std::string::npos || header_end == position) {
        break;
      }
      const std::string line = raw.substr(position, header_end - position);
      const std::size_t colon = line.find(':');
      if (colon != std::string::npos) {
        request.headers[lowercase(trim(line.substr(0, colon)))] = trim(line.substr(colon + 1));
      }
      position = header_end + 2;
    }
    {
      std::lock_guard<std::mutex> guard(requests_mutex_);
      requests_.push_back(request);
    }
    HttpReply reply;
    try {
      reply = handler_(request);
    } catch (...) {
      reply = HttpReply{500, {}, "handler failure"};
    }
    const std::string response = encode_reply(reply);
    std::size_t sent = 0;
    while (sent < response.size()) {
      const ssize_t written = ::send(client, response.data() + sent, response.size() - sent, 0);
      if (written <= 0) {
        break;
      }
      sent += static_cast<std::size_t>(written);
    }
  }

  Handler handler_;
  int listen_fd_ = -1;
  std::uint16_t port_ = 0;
  std::atomic<bool> stop_{false};
  std::thread worker_;
  mutable std::mutex requests_mutex_;
  std::vector<RecordedRequest> requests_;
};

OpenLibraryConfig make_config(const std::filesystem::path& cache_dir, std::string base_url) {
  OpenLibraryConfig config;
  config.cache_dir = cache_dir;
  config.base_url = std::move(base_url);
  config.user_agent = "epstein-library-test/0.2 (+https://example.test)";
  config.timeout_seconds = 5;
  config.min_delay_ms = 0;
  config.offline = false;
  return config;
}

constexpr std::string_view kBookPayload = R"({
  "ISBN:9780140328721": {
    "url": "https://openlibrary.org/books/OL7353617M/Fantastic_Mr._Fox",
    "key": "/books/OL7353617M",
    "title": "Fantastic Mr. Fox",
    "authors": [
      {"url": "https://openlibrary.org/authors/OL34184A", "name": "Roald Dahl"},
      {"url": "https://openlibrary.org/authors/OL000000A", "name": ""}
    ],
    "publish_date": "October 1, 1988",
    "subjects": [
      {"name": "Foxes", "url": "https://openlibrary.org/subjects/foxes"},
      {"name": "Children's fiction", "url": "https://openlibrary.org/subjects/childrens_fiction"},
      {"name": "Farmers", "url": "https://openlibrary.org/subjects/farmers"}
    ],
    "identifiers": {
      "isbn_10": ["0140328726"],
      "isbn_13": ["9780140328721"],
      "openlibrary": ["OL7353617M"]
    },
    "works": [{"key": "/works/OL45883W"}]
  }
})";

constexpr std::string_view kBook10Payload = R"({
  "ISBN:0140328726": {
    "key": "/books/OL7353617M",
    "title": "Fantastic Mr. Fox",
    "publish_date": "1988",
    "identifiers": {"isbn_10": ["0140328726"]}
  }
})";

constexpr std::string_view kBookXPayload = R"({
  "ISBN:043942089X": {
    "key": "/books/OL20441234M",
    "title": "Harry Potter and the Chamber of Secrets",
    "publish_date": "1998",
    "identifiers": {"isbn_10": ["043942089X"]}
  }
})";

constexpr std::string_view kKnuthBookPayload = R"({
  "ISBN:0306406152": {
    "key": "/books/OL123M/Some_Title_Path",
    "title": "The Art of Computer Programming",
    "authors": [{"name": "Donald E. Knuth"}],
    "publish_date": "n.d.",
    "subjects": [{"name": "Computer programming"}, "Computers"],
    "identifiers": {"isbn_10": ["0-306-40615-2"]}
  }
})";

constexpr std::string_view kSecondBookPayload = R"({
  "ISBN:9780306406157": {
    "key": "/books/OL2021M",
    "title": "The Art of Computer Programming",
    "authors": [{"name": "Donald E. Knuth"}],
    "publish_date": "1968",
    "identifiers": {"isbn_10": ["0306406152"], "isbn_13": ["9780306406157"]}
  }
})";

constexpr std::string_view kSearchPayload = R"({
  "numFound": 12,
  "start": 0,
  "docs": [
    {
      "key": "/works/OL45883W",
      "title": "Fantastic Mr. Fox",
      "author_name": ["Roald Dahl", "Quentin Blake"],
      "first_publish_year": 1970,
      "isbn": ["0140328726", "9780140328721", "0435122347", "9780435122348"],
      "subject": ["Foxes", "Children's fiction", "Farmers", "Humorous stories", "Animals", "Adventure", "Classic", "British", "Juvenile", "Fiction", "Fantasy", "England"]
    },
    {"key": "/works/OL999W", "title": "Decoy Result"}
  ]
})";

constexpr std::string_view kMinimalSearchPayload =
    R"({"numFound":1,"docs":[{"key":"/works/OL1W","title":"Dune"}]})";

void test_offline_isbn_cache_hit() {
  begin_scenario("offline_isbn_cache_hit");
  TempDir directory("isbn_hit");
  write_text(isbn_cache_path(directory.path(), "9780140328721"), kBookPayload);
  OpenLibraryConfig config = make_config(directory.path(), "http://127.0.0.1:1");
  config.offline = true;
  const OpenLibraryClient client(config);
  const auto work = client.lookup_by_isbn("9780140328721");
  CHECK(work.has_value());
  if (!work.has_value()) {
    return;
  }
  CHECK(work->title == "Fantastic Mr. Fox");
  CHECK(work->work_id == "OL45883W");
  CHECK(work->authors.size() == 1);
  CHECK(!work->authors.empty() && work->authors.at(0) == "Roald Dahl");
  CHECK(work->first_publish_year.has_value() && *work->first_publish_year == 1988);
  CHECK(work->isbn10.has_value() && *work->isbn10 == "0140328726");
  CHECK(work->isbn13.has_value() && *work->isbn13 == "9780140328721");
  CHECK(work->subjects.size() == 3);
  CHECK(work->subjects.size() == 3 && work->subjects.at(0) == "Foxes");
  CHECK(work->subjects.size() == 3 && work->subjects.at(1) == "Children's fiction");
  CHECK(work->subjects.size() == 3 && work->subjects.at(2) == "Farmers");
}

void test_offline_isbn_normalizes_input() {
  begin_scenario("offline_isbn_normalizes_input");
  TempDir directory("isbn_normalize");
  write_text(isbn_cache_path(directory.path(), "9780140328721"), kBookPayload);
  write_text(isbn_cache_path(directory.path(), "0140328726"), kBook10Payload);
  write_text(isbn_cache_path(directory.path(), "043942089X"), kBookXPayload);
  OpenLibraryConfig config = make_config(directory.path(), "http://127.0.0.1:1");
  config.offline = true;
  const OpenLibraryClient client(config);

  const auto hyphenated = client.lookup_by_isbn("978-0-14-032872-1");
  CHECK(hyphenated.has_value());
  CHECK(hyphenated.has_value() && hyphenated->title == "Fantastic Mr. Fox");
  CHECK(hyphenated.has_value() && hyphenated->isbn13.has_value() &&
        *hyphenated->isbn13 == "9780140328721");

  const auto isbn10 = client.lookup_by_isbn("0-14-032872-6");
  CHECK(isbn10.has_value());
  CHECK(isbn10.has_value() && isbn10->isbn10.has_value() && *isbn10->isbn10 == "0140328726");
  CHECK(isbn10.has_value() && !isbn10->isbn13.has_value());
  CHECK(isbn10.has_value() && isbn10->first_publish_year.has_value() &&
        *isbn10->first_publish_year == 1988);

  const auto check_digit_x = client.lookup_by_isbn("0 43 942089 x");
  CHECK(check_digit_x.has_value());
  CHECK(check_digit_x.has_value() &&
        check_digit_x->title == "Harry Potter and the Chamber of Secrets");
  CHECK(check_digit_x.has_value() && check_digit_x->isbn10.has_value() &&
        *check_digit_x->isbn10 == "043942089X");
}

void test_offline_isbn_miss_makes_no_request() {
  begin_scenario("offline_isbn_miss_makes_no_request");
  TempDir directory("isbn_offline_miss");
  std::atomic<int> handler_calls{0};
  LoopbackServer server([&handler_calls](const RecordedRequest&) {
    handler_calls.fetch_add(1);
    return HttpReply{200, {}, std::string(kBookPayload)};
  });
  OpenLibraryConfig config = make_config(directory.path(), server.base_url());
  config.offline = true;
  const OpenLibraryClient client(config);
  const auto work = client.lookup_by_isbn("9780140328721");
  CHECK(!work.has_value());
  CHECK(handler_calls.load() == 0);
  CHECK(server.requests().empty());
  CHECK(!std::filesystem::exists(isbn_cache_path(directory.path(), "9780140328721")));
}

void test_isbn_rejects_invalid_input() {
  begin_scenario("isbn_rejects_invalid_input");
  TempDir directory("isbn_invalid");
  std::atomic<int> handler_calls{0};
  LoopbackServer server([&handler_calls](const RecordedRequest&) {
    handler_calls.fetch_add(1);
    return HttpReply{200, {}, std::string(kBookPayload)};
  });
  OpenLibraryConfig config = make_config(directory.path(), server.base_url());
  const OpenLibraryClient client(config);
  const std::array<std::string_view, 10> inputs = {
      "",               "   ",              "abc",            "12345",
      "OL7353617M",     "97801403287219",   "978014032872199", "9780140328722",
      "0140328727",     "978-0-14-032872-2"};
  for (const std::string_view input : inputs) {
    CHECK(!client.lookup_by_isbn(input).has_value());
  }
  CHECK(!client.lookup_by_isbn("97801403282X1").has_value());
  CHECK(!client.lookup_by_isbn("X140328726").has_value());
  CHECK(!client.lookup_by_isbn("014032872X").has_value());
  CHECK(handler_calls.load() == 0);
  CHECK(server.requests().empty());
  CHECK(cache_files(directory.path(), "isbn_").empty());
}

void test_corrupt_isbn_cache_returns_nullopt() {
  begin_scenario("corrupt_isbn_cache_returns_nullopt");
  TempDir directory("isbn_corrupt");
  const std::filesystem::path cache = isbn_cache_path(directory.path(), "9780140328721");
  const std::array<std::string_view, 7> bodies = {
      "{ this is not json",
      "[]",
      "{}",
      "null",
      "\"text\"",
      "{\"ISBN:9780140328721\": {\"key\": \"/books/OL1M\"}}",
      "{\"ISBN:9780140328721\": {\"title\": \"\"}}",
  };
  OpenLibraryConfig config = make_config(directory.path(), "http://127.0.0.1:1");
  config.offline = true;
  const OpenLibraryClient client(config);
  for (const std::string_view body : bodies) {
    write_text(cache, body);
    bool threw = false;
    std::optional<OpenLibraryWork> work;
    try {
      work = client.lookup_by_isbn("9780140328721");
    } catch (...) {
      threw = true;
    }
    CHECK(!threw);
    CHECK(!work.has_value());
    CHECK(read_text(cache) == std::string(body));
  }
}

void test_live_isbn_fetch_and_cache_replay() {
  begin_scenario("live_isbn_fetch_and_cache_replay");
  TempDir directory("isbn_live");
  LoopbackServer server([](const RecordedRequest& request) {
    if (starts_with(request.target, "/api/books?")) {
      return HttpReply{200, {}, std::string(kBookPayload)};
    }
    return HttpReply{404, {}, "{}"};
  });
  OpenLibraryConfig config = make_config(directory.path(), server.base_url() + "/");
  const OpenLibraryClient client(config);
  const auto work = client.lookup_by_isbn("9780140328721");
  CHECK(work.has_value());
  const auto requests = server.requests();
  CHECK(requests.size() == 1);
  if (requests.size() == 1) {
    CHECK(requests.at(0).method == "GET");
    CHECK(contains(requests.at(0).target, "/api/books?bibkeys=ISBN:9780140328721"));
    CHECK(contains(requests.at(0).target, "format=json"));
    CHECK(contains(requests.at(0).target, "jscmd=data"));
    const auto agent = requests.at(0).headers.find("user-agent");
    CHECK(agent != requests.at(0).headers.end() && agent->second == config.user_agent);
  }
  const std::filesystem::path cache = isbn_cache_path(directory.path(), "9780140328721");
  CHECK(std::filesystem::exists(cache));
  CHECK(read_text(cache) == std::string(kBookPayload));
  if (!work.has_value()) {
    return;
  }
  CHECK(work->title == "Fantastic Mr. Fox");
  CHECK(work->work_id == "OL45883W");
  CHECK(work->authors.size() == 1 && work->authors.at(0) == "Roald Dahl");
  CHECK(work->first_publish_year.has_value() && *work->first_publish_year == 1988);
  CHECK(work->isbn13.has_value() && *work->isbn13 == "9780140328721");
  CHECK(work->isbn10.has_value() && *work->isbn10 == "0140328726");
  CHECK(work->subjects.size() == 3);
  server.stop();
  OpenLibraryConfig replay_config = make_config(directory.path(), "http://127.0.0.1:1");
  replay_config.offline = true;
  const OpenLibraryClient replay(replay_config);
  const auto replayed = replay.lookup_by_isbn("978-0-14-032872-1");
  CHECK(replayed.has_value() && replayed->title == work->title);
  CHECK(replayed.has_value() && replayed->subjects.size() == work->subjects.size());
  CHECK(server.requests().size() == 1);
}

void test_cache_directory_is_created() {
  begin_scenario("cache_directory_is_created");
  TempDir directory("cache_dir");
  const std::filesystem::path cache_dir = directory.path() / "nested" / "openlibrary_cache";
  LoopbackServer server([](const RecordedRequest&) {
    return HttpReply{200, {}, std::string(kBookPayload)};
  });
  OpenLibraryConfig config = make_config(cache_dir, server.base_url());
  const OpenLibraryClient client(config);
  const auto work = client.lookup_by_isbn("9780140328721");
  CHECK(work.has_value());
  CHECK(std::filesystem::is_directory(cache_dir));
  CHECK(std::filesystem::exists(cache_dir / "isbn_9780140328721.json"));
  CHECK(read_text(cache_dir / "isbn_9780140328721.json") == std::string(kBookPayload));
}

void test_http_failures_return_nullopt() {
  begin_scenario("http_failures_return_nullopt");
  TempDir directory("isbn_failures");
  LoopbackServer server([](const RecordedRequest& request) {
    if (contains(request.target, "ISBN:9780140328721")) {
      return HttpReply{500, {}, std::string(kBookPayload)};
    }
    if (contains(request.target, "ISBN:0306406152")) {
      return HttpReply{404, {}, "{}"};
    }
    if (contains(request.target, "ISBN:9783161484100")) {
      return HttpReply{200, {}, "{}"};
    }
    if (contains(request.target, "ISBN:9780131103627")) {
      return HttpReply{200, {}, ""};
    }
    return HttpReply{418, {}, "unexpected"};
  });
  OpenLibraryConfig config = make_config(directory.path(), server.base_url());
  const OpenLibraryClient client(config);
  CHECK(!client.lookup_by_isbn("9780140328721").has_value());
  CHECK(!client.lookup_by_isbn("0306406152").has_value());
  CHECK(!client.lookup_by_isbn("9783161484100").has_value());
  CHECK(!client.lookup_by_isbn("9780131103627").has_value());
  CHECK(server.requests().size() == 4);
  CHECK(!std::filesystem::exists(isbn_cache_path(directory.path(), "9780140328721")));
  CHECK(!std::filesystem::exists(isbn_cache_path(directory.path(), "0306406152")));
  CHECK(!std::filesystem::exists(isbn_cache_path(directory.path(), "9780131103627")));
  const std::filesystem::path negative_cache = isbn_cache_path(directory.path(), "9783161484100");
  CHECK(std::filesystem::exists(negative_cache));
  CHECK(read_text(negative_cache) == "{}");
  CHECK(!client.lookup_by_isbn("9783161484100").has_value());
  CHECK(server.requests().size() == 4);
}

void test_follows_redirect() {
  begin_scenario("follows_redirect");
  TempDir directory("isbn_redirect");
  LoopbackServer server([](const RecordedRequest& request) {
    if (starts_with(request.target, "/api/books?")) {
      return HttpReply{302, {{"Location", "/data/book.json"}}, ""};
    }
    if (request.target == "/data/book.json") {
      return HttpReply{200, {}, std::string(kBookPayload)};
    }
    return HttpReply{404, {}, "{}"};
  });
  OpenLibraryConfig config = make_config(directory.path(), server.base_url());
  const OpenLibraryClient client(config);
  const auto work = client.lookup_by_isbn("9780140328721");
  CHECK(work.has_value() && work->title == "Fantastic Mr. Fox");
  const auto requests = server.requests();
  CHECK(requests.size() == 2);
  if (requests.size() == 2) {
    CHECK(requests.at(1).target == "/data/book.json");
    CHECK(requests.at(1).method == "GET");
  }
  const std::filesystem::path cache = isbn_cache_path(directory.path(), "9780140328721");
  CHECK(std::filesystem::exists(cache));
  CHECK(read_text(cache) == std::string(kBookPayload));
}

void test_timeout_returns_nullopt() {
  begin_scenario("timeout_returns_nullopt");
  TempDir directory("isbn_timeout");
  LoopbackServer server([](const RecordedRequest&) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2000));
    return HttpReply{200, {}, std::string(kBookPayload)};
  });
  OpenLibraryConfig config = make_config(directory.path(), server.base_url());
  config.timeout_seconds = 1;
  const OpenLibraryClient client(config);
  const auto start = Clock::now();
  const auto work = client.lookup_by_isbn("9780140328721");
  const long long elapsed = elapsed_ms(start);
  CHECK(!work.has_value());
  CHECK(elapsed >= 900);
  CHECK(elapsed < 5000);
  CHECK(!std::filesystem::exists(isbn_cache_path(directory.path(), "9780140328721")));
}

void test_rate_limit_spaces_requests() {
  begin_scenario("rate_limit_spaces_requests");
  TempDir directory("rate_limit");
  LoopbackServer server([](const RecordedRequest& request) {
    if (contains(request.target, "9780306406157")) {
      return HttpReply{200, {}, std::string(kSecondBookPayload)};
    }
    return HttpReply{200, {}, std::string(kBookPayload)};
  });
  OpenLibraryConfig config = make_config(directory.path(), server.base_url());
  config.min_delay_ms = 300;
  const OpenLibraryClient client(config);
  const auto start = Clock::now();
  CHECK(client.lookup_by_isbn("9780140328721").has_value());
  CHECK(client.lookup_by_isbn("9780306406157").has_value());
  const long long elapsed = elapsed_ms(start);
  const auto requests = server.requests();
  CHECK(requests.size() == 2);
  CHECK(elapsed >= 300);
  if (requests.size() == 2) {
    const long long gap = std::chrono::duration_cast<std::chrono::milliseconds>(
                              requests.at(1).received_at - requests.at(0).received_at)
                              .count();
    CHECK(gap >= 240);
  }
  const auto cached_start = Clock::now();
  CHECK(client.lookup_by_isbn("9780140328721").has_value());
  const long long cached_elapsed = elapsed_ms(cached_start);
  CHECK(cached_elapsed < 100);
  CHECK(server.requests().size() == 2);
}

void test_isbn_cache_hit_skips_network() {
  begin_scenario("isbn_cache_hit_skips_network");
  TempDir directory("isbn_hit_online");
  write_text(isbn_cache_path(directory.path(), "9780140328721"), kBookPayload);
  std::atomic<int> handler_calls{0};
  LoopbackServer server([&handler_calls](const RecordedRequest&) {
    handler_calls.fetch_add(1);
    return HttpReply{200, {}, std::string(kBookPayload)};
  });
  OpenLibraryConfig config = make_config(directory.path(), server.base_url());
  config.min_delay_ms = 500;
  const OpenLibraryClient client(config);
  const auto start = Clock::now();
  const auto work = client.lookup_by_isbn("9780140328721");
  const long long elapsed = elapsed_ms(start);
  CHECK(work.has_value() && work->title == "Fantastic Mr. Fox");
  CHECK(handler_calls.load() == 0);
  CHECK(elapsed < 200);
}

void test_search_live_parses_first_doc() {
  begin_scenario("search_live_parses_first_doc");
  TempDir directory("search_live");
  LoopbackServer server([](const RecordedRequest& request) {
    if (starts_with(request.target, "/search.json?")) {
      return HttpReply{200, {}, std::string(kSearchPayload)};
    }
    return HttpReply{404, {}, "{}"};
  });
  OpenLibraryConfig config = make_config(directory.path(), server.base_url());
  const OpenLibraryClient client(config);
  const auto work = client.search_title_author("Fantastic Mr. Fox", "Roald Dahl");
  CHECK(work.has_value());
  if (!work.has_value()) {
    return;
  }
  CHECK(work->work_id == "OL45883W");
  CHECK(work->title == "Fantastic Mr. Fox");
  CHECK(work->authors.size() == 2);
  CHECK(!work->authors.empty() && work->authors.at(0) == "Roald Dahl");
  CHECK(work->authors.size() == 2 && work->authors.at(1) == "Quentin Blake");
  CHECK(work->first_publish_year.has_value() && *work->first_publish_year == 1970);
  CHECK(work->isbn10.has_value() && *work->isbn10 == "0140328726");
  CHECK(work->isbn13.has_value() && *work->isbn13 == "9780140328721");
  CHECK(work->subjects.size() == 10);
  CHECK(work->subjects.size() == 10 && work->subjects.at(9) == "Fiction");
  const auto requests = server.requests();
  CHECK(requests.size() == 1);
  if (requests.size() == 1) {
    CHECK(starts_with(requests.at(0).target, "/search.json?"));
    CHECK(contains(requests.at(0).target, "title=Fantastic%20Mr.%20Fox"));
    CHECK(contains(requests.at(0).target, "author=Roald%20Dahl"));
    CHECK(contains(requests.at(0).target, "limit=3"));
  }
  CHECK(cache_files(directory.path(), "search_").size() == 1);
  const auto again = client.search_title_author("Fantastic Mr. Fox", "Roald Dahl");
  CHECK(again.has_value() && again->title == "Fantastic Mr. Fox");
  CHECK(server.requests().size() == 1);
  const auto other_author = client.search_title_author("Fantastic Mr. Fox", "Quentin Blake");
  CHECK(other_author.has_value());
  CHECK(server.requests().size() == 2);
  CHECK(cache_files(directory.path(), "search_").size() == 2);
}

void test_search_url_encoding_and_optional_author() {
  begin_scenario("search_url_encoding_and_optional_author");
  TempDir directory("search_encoding");
  LoopbackServer server([](const RecordedRequest&) {
    return HttpReply{200, {}, std::string(kMinimalSearchPayload)};
  });
  OpenLibraryConfig config = make_config(directory.path(), server.base_url());
  const OpenLibraryClient client(config);
  const auto accented = client.search_title_author("Café & Crème");
  CHECK(accented.has_value() && accented->title == "Dune");
  CHECK(accented.has_value() && accented->authors.empty());
  CHECK(accented.has_value() && !accented->first_publish_year.has_value());
  CHECK(accented.has_value() && !accented->isbn10.has_value() && !accented->isbn13.has_value());
  CHECK(accented.has_value() && accented->subjects.empty());
  const auto slash = client.search_title_author("Dune/Messiah", "Frank Herbert");
  CHECK(slash.has_value() && slash->title == "Dune");
  const auto requests = server.requests();
  CHECK(requests.size() == 2);
  if (requests.size() == 2) {
    CHECK(contains(requests.at(0).target, "title=Caf%C3%A9%20%26%20Cr%C3%A8me"));
    CHECK(!contains(requests.at(0).target, "author="));
    CHECK(contains(requests.at(1).target, "title=Dune%2FMessiah"));
    CHECK(contains(requests.at(1).target, "author=Frank%20Herbert"));
    CHECK(contains(requests.at(1).target, "limit=3"));
  }
}

void test_search_offline_cache_and_miss() {
  begin_scenario("search_offline_cache_and_miss");
  TempDir directory("search_offline");
  LoopbackServer server([](const RecordedRequest&) {
    return HttpReply{200, {}, std::string(kSearchPayload)};
  });
  OpenLibraryConfig config = make_config(directory.path(), server.base_url());
  const OpenLibraryClient client(config);
  const auto fresh = client.search_title_author("Fantastic Mr. Fox", "Roald Dahl");
  CHECK(fresh.has_value());
  CHECK(cache_files(directory.path(), "search_").size() == 1);
  server.stop();

  std::atomic<int> observer_calls{0};
  LoopbackServer observer([&observer_calls](const RecordedRequest&) {
    observer_calls.fetch_add(1);
    return HttpReply{200, {}, std::string(kSearchPayload)};
  });
  OpenLibraryConfig replay_config = make_config(directory.path(), observer.base_url());
  replay_config.offline = true;
  const OpenLibraryClient replay(replay_config);
  const auto cached = replay.search_title_author("Fantastic Mr. Fox", "Roald Dahl");
  CHECK(cached.has_value());
  CHECK(cached.has_value() && cached->work_id == "OL45883W");
  CHECK(cached.has_value() && cached->subjects.size() == 10);
  CHECK(cached.has_value() && cached->authors.size() == 2);
  const auto other_author = replay.search_title_author("Fantastic Mr. Fox", "Quentin Blake");
  CHECK(!other_author.has_value());
  CHECK(observer_calls.load() == 0);
  CHECK(observer.requests().empty());

  TempDir empty_directory("search_offline_miss");
  std::atomic<int> handler_calls{0};
  LoopbackServer idle([&handler_calls](const RecordedRequest&) {
    handler_calls.fetch_add(1);
    return HttpReply{200, {}, std::string(kSearchPayload)};
  });
  OpenLibraryConfig miss_config = make_config(empty_directory.path(), idle.base_url());
  miss_config.offline = true;
  const OpenLibraryClient miss_client(miss_config);
  CHECK(!miss_client.search_title_author("Fantastic Mr. Fox", "Roald Dahl").has_value());
  CHECK(handler_calls.load() == 0);
  CHECK(idle.requests().empty());
}

void test_search_corrupt_cache_returns_nullopt() {
  begin_scenario("search_corrupt_cache_returns_nullopt");
  TempDir directory("search_corrupt");
  LoopbackServer server([](const RecordedRequest&) {
    return HttpReply{200, {}, std::string(kSearchPayload)};
  });
  OpenLibraryConfig config = make_config(directory.path(), server.base_url());
  const OpenLibraryClient client(config);
  CHECK(client.search_title_author("Fantastic Mr. Fox", "Roald Dahl").has_value());
  server.stop();
  const auto files = cache_files(directory.path(), "search_");
  CHECK(files.size() == 1);
  if (files.size() != 1) {
    return;
  }
  OpenLibraryConfig offline_config = make_config(directory.path(), "http://127.0.0.1:1");
  offline_config.offline = true;
  const OpenLibraryClient offline_client(offline_config);
  write_text(files.front(), "}{ broken");
  bool threw = false;
  try {
    CHECK(!offline_client.search_title_author("Fantastic Mr. Fox", "Roald Dahl").has_value());
  } catch (...) {
    threw = true;
  }
  CHECK(!threw);
  write_text(files.front(), "");
  CHECK(!offline_client.search_title_author("Fantastic Mr. Fox", "Roald Dahl").has_value());
}

void test_search_rejects_empty_and_malformed_results() {
  begin_scenario("search_rejects_empty_and_malformed_results");
  TempDir directory("search_errors");
  LoopbackServer server([](const RecordedRequest& request) {
    if (contains(request.target, "title=missing")) {
      return HttpReply{200, {}, R"({"numFound":0,"docs":[]})"};
    }
    if (contains(request.target, "title=blank-doc")) {
      return HttpReply{200, {}, R"({"docs":[{}]})"};
    }
    if (contains(request.target, "title=broken")) {
      return HttpReply{200, {}, "not json"};
    }
    if (contains(request.target, "title=server-error")) {
      return HttpReply{500, {}, std::string(kSearchPayload)};
    }
    if (contains(request.target, "title=docs-string")) {
      return HttpReply{200, {}, R"({"docs":"nope"})"};
    }
    if (contains(request.target, "title=docs-object")) {
      return HttpReply{200, {}, "{\"docs\":{}}"};
    }
    return HttpReply{418, {}, "unexpected"};
  });
  OpenLibraryConfig config = make_config(directory.path(), server.base_url());
  const OpenLibraryClient client(config);
  CHECK(!client.search_title_author("missing").has_value());
  CHECK(!client.search_title_author("blank-doc").has_value());
  CHECK(!client.search_title_author("broken").has_value());
  CHECK(!client.search_title_author("server-error").has_value());
  CHECK(!client.search_title_author("docs-string").has_value());
  CHECK(!client.search_title_author("docs-object").has_value());
  CHECK(!client.search_title_author("").has_value());
  CHECK(server.requests().size() == 6);
  CHECK(cache_files(directory.path(), "search_").size() == 5);
  CHECK(!client.search_title_author("missing").has_value());
  CHECK(server.requests().size() == 6);
}

void test_book_payload_exact_key_and_year_parsing() {
  begin_scenario("book_payload_exact_key_and_year_parsing");
  TempDir directory("isbn_fallbacks");
  write_text(isbn_cache_path(directory.path(), "0306406152"), kKnuthBookPayload);
  OpenLibraryConfig config = make_config(directory.path(), "http://127.0.0.1:1");
  config.offline = true;
  const OpenLibraryClient client(config);
  const auto work = client.lookup_by_isbn("0306406152");
  CHECK(work.has_value());
  if (!work.has_value()) {
    return;
  }
  CHECK(work->work_id == "OL123M");
  CHECK(work->title == "The Art of Computer Programming");
  CHECK(work->authors.size() == 1 && work->authors.at(0) == "Donald E. Knuth");
  CHECK(work->subjects.size() == 2);
  CHECK(work->subjects.size() == 2 && work->subjects.at(0) == "Computer programming");
  CHECK(work->subjects.size() == 2 && work->subjects.at(1) == "Computers");
  CHECK(!work->first_publish_year.has_value());
  CHECK(work->isbn10.has_value() && *work->isbn10 == "0306406152");
  CHECK(!work->isbn13.has_value());
}

void test_corrupt_isbn_cache_refetches_when_online() {
  begin_scenario("corrupt_isbn_cache_refetches_when_online");
  TempDir directory("isbn_corrupt_refetch");
  const std::filesystem::path cache = isbn_cache_path(directory.path(), "9780140328721");
  write_text(cache, "{ broken json");
  std::atomic<int> handler_calls{0};
  LoopbackServer server([&handler_calls](const RecordedRequest&) {
    handler_calls.fetch_add(1);
    return HttpReply{200, {}, std::string(kBookPayload)};
  });
  OpenLibraryConfig config = make_config(directory.path(), server.base_url());
  const OpenLibraryClient client(config);
  const auto work = client.lookup_by_isbn("9780140328721");
  CHECK(work.has_value() && work->title == "Fantastic Mr. Fox");
  CHECK(handler_calls.load() == 1);
  CHECK(read_text(cache) == std::string(kBookPayload));
  CHECK(cache_files(directory.path(), "isbn_").size() == 1);
  CHECK(count_temp_files(directory.path()) == 0);
  const auto replayed = client.lookup_by_isbn("9780140328721");
  CHECK(replayed.has_value() && replayed->title == "Fantastic Mr. Fox");
  CHECK(handler_calls.load() == 1);
  CHECK(count_temp_files(directory.path()) == 0);
}

void test_book_payload_requires_exact_isbn_key() {
  begin_scenario("book_payload_requires_exact_isbn_key");
  TempDir directory("isbn_exact_key");
  write_text(isbn_cache_path(directory.path(), "9780306406157"), kKnuthBookPayload);
  write_text(isbn_cache_path(directory.path(), "9780140328721"),
             R"({"ISBN:0140328726": {"title": "Wrong Key", "publish_date": "1988"}})");
  OpenLibraryConfig config = make_config(directory.path(), "http://127.0.0.1:1");
  config.offline = true;
  const OpenLibraryClient client(config);
  CHECK(!client.lookup_by_isbn("9780306406157").has_value());
  CHECK(!client.lookup_by_isbn("9780140328721").has_value());
  CHECK(!client.lookup_by_isbn("0140328726").has_value());
}

void test_zero_timeout_is_clamped() {
  begin_scenario("zero_timeout_is_clamped");
  TempDir directory("isbn_timeout_zero");
  LoopbackServer server([](const RecordedRequest&) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2000));
    return HttpReply{200, {}, std::string(kBookPayload)};
  });
  OpenLibraryConfig config = make_config(directory.path(), server.base_url());
  config.timeout_seconds = 0;
  const OpenLibraryClient client(config);
  const auto start = Clock::now();
  const auto work = client.lookup_by_isbn("9780140328721");
  const long long elapsed = elapsed_ms(start);
  CHECK(!work.has_value());
  CHECK(elapsed >= 900);
  CHECK(elapsed < 5000);
  CHECK(!std::filesystem::exists(isbn_cache_path(directory.path(), "9780140328721")));
}

void test_oversized_response_is_rejected() {
  begin_scenario("oversized_response_is_rejected");
  TempDir directory("isbn_oversized");
  std::string oversized = R"({"ISBN:9780140328721": {"title": "Oversized", "pad": ")";
  oversized.append(9 * 1024 * 1024, 'x');
  oversized += R"("}})";
  LoopbackServer server([&oversized](const RecordedRequest&) {
    return HttpReply{200, {}, oversized};
  });
  OpenLibraryConfig config = make_config(directory.path(), server.base_url());
  const OpenLibraryClient client(config);
  CHECK(!client.lookup_by_isbn("9780140328721").has_value());
  CHECK(!std::filesystem::exists(isbn_cache_path(directory.path(), "9780140328721")));
  CHECK(count_temp_files(directory.path()) == 0);
}

void test_year_field_rejects_oversized_numbers() {
  begin_scenario("year_field_rejects_oversized_numbers");
  TempDir directory("isbn_year_bounds");
  write_text(isbn_cache_path(directory.path(), "9780140328721"),
             R"({"ISBN:9780140328721": {"title": "Huge Year", "publish_date": 4294969284}})");
  write_text(isbn_cache_path(directory.path(), "9780306406157"),
             R"({"ISBN:9780306406157": {"title": "Real Year", "publish_date": 1968}})");
  write_text(isbn_cache_path(directory.path(), "0306406152"),
             R"({"ISBN:0306406152": {"title": "Wide Year", "publish_date": 9999999999999}})");
  write_text(isbn_cache_path(directory.path(), "9783161484100"),
             R"({"ISBN:9783161484100": {"title": "Negative Year", "publish_date": -5}})");
  OpenLibraryConfig config = make_config(directory.path(), "http://127.0.0.1:1");
  config.offline = true;
  const OpenLibraryClient client(config);

  const auto huge = client.lookup_by_isbn("9780140328721");
  CHECK(huge.has_value() && huge->title == "Huge Year");
  CHECK(huge.has_value() && !huge->first_publish_year.has_value());

  const auto real = client.lookup_by_isbn("9780306406157");
  CHECK(real.has_value() && real->first_publish_year.has_value() &&
        *real->first_publish_year == 1968);

  const auto wide = client.lookup_by_isbn("0306406152");
  CHECK(wide.has_value() && wide->title == "Wide Year");
  CHECK(wide.has_value() && !wide->first_publish_year.has_value());

  const auto negative = client.lookup_by_isbn("9783161484100");
  CHECK(negative.has_value() && negative->title == "Negative Year");
  CHECK(negative.has_value() && !negative->first_publish_year.has_value());
}

}

int main() {
  std::signal(SIGPIPE, SIG_IGN);
  int status = 1;
  try {
    test_offline_isbn_cache_hit();
    test_offline_isbn_normalizes_input();
    test_offline_isbn_miss_makes_no_request();
    test_isbn_rejects_invalid_input();
    test_corrupt_isbn_cache_returns_nullopt();
    test_live_isbn_fetch_and_cache_replay();
    test_cache_directory_is_created();
    test_http_failures_return_nullopt();
    test_follows_redirect();
    test_timeout_returns_nullopt();
    test_rate_limit_spaces_requests();
    test_isbn_cache_hit_skips_network();
    test_search_live_parses_first_doc();
    test_search_url_encoding_and_optional_author();
    test_search_offline_cache_and_miss();
    test_search_corrupt_cache_returns_nullopt();
    test_search_rejects_empty_and_malformed_results();
    test_book_payload_exact_key_and_year_parsing();
    test_corrupt_isbn_cache_refetches_when_online();
    test_book_payload_requires_exact_isbn_key();
    test_zero_timeout_is_clamped();
    test_oversized_response_is_rejected();
    test_year_field_rejects_oversized_numbers();
    status = g_failures == 0 ? 0 : 1;
  } catch (const std::exception& error) {
    std::cerr << "FAIL [" << g_scenario << "] uncaught exception: " << error.what() << "\n";
    status = 1;
  } catch (...) {
    std::cerr << "FAIL [" << g_scenario << "] uncaught non-standard exception\n";
    status = 1;
  }
  std::cout << (status == 0 ? "PASS" : "FAIL") << " " << g_checks << " checks, " << g_failures
            << " failures\n";
  return status;
}
