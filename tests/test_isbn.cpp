#include "epstein_library/isbn.hpp"

#include <cstddef>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

int checks = 0;
int failures = 0;

std::string quoted(std::string_view value) { return "\"" + std::string(value) + "\""; }

void record_failure(std::string_view label, const std::string& detail) {
  ++failures;
  std::fprintf(stderr, "FAIL %s: %s\n", std::string(label).c_str(), detail.c_str());
}

void expect_true(bool value, std::string_view label) {
  ++checks;
  if (!value) record_failure(label, "expected true");
}

void expect_false(bool value, std::string_view label) {
  ++checks;
  if (value) record_failure(label, "expected false");
}

void expect_equal(std::string_view actual, std::string_view expected, std::string_view label) {
  ++checks;
  if (actual == expected) return;
  record_failure(label, "expected " + quoted(expected) + ", got " + quoted(actual));
}

void expect_optional_equal(const std::optional<std::string>& actual, std::optional<std::string_view> expected,
                           std::string_view label) {
  ++checks;
  if (!expected.has_value()) {
    if (actual.has_value()) record_failure(label, "expected no value, got " + quoted(*actual));
    return;
  }
  if (!actual.has_value()) {
    record_failure(label, "expected " + quoted(*expected) + ", got no value");
    return;
  }
  if (*actual != *expected) record_failure(label, "expected " + quoted(*expected) + ", got " + quoted(*actual));
}

void expect_isbn10_valid(std::string_view candidate) {
  expect_true(el::isbn::is_valid_isbn10(candidate), "is_valid_isbn10 accepts " + quoted(candidate));
}

void expect_isbn10_invalid(std::string_view candidate) {
  expect_false(el::isbn::is_valid_isbn10(candidate), "is_valid_isbn10 rejects " + quoted(candidate));
}

void expect_isbn13_valid(std::string_view candidate) {
  expect_true(el::isbn::is_valid_isbn13(candidate), "is_valid_isbn13 accepts " + quoted(candidate));
}

void expect_isbn13_invalid(std::string_view candidate) {
  expect_false(el::isbn::is_valid_isbn13(candidate), "is_valid_isbn13 rejects " + quoted(candidate));
}

void expect_conversion(std::string_view input, std::optional<std::string_view> expected) {
  expect_optional_equal(el::isbn::isbn10_to_isbn13(input), expected, "isbn10_to_isbn13(" + quoted(input) + ")");
}

struct ExpectedMatch {
  std::size_t offset;
  std::string_view raw;
  std::string_view isbn13;
  std::optional<std::string_view> isbn10;
};

std::string describe(const std::vector<el::isbn::IsbnMatch>& matches) {
  std::string text = "{";
  for (std::size_t index = 0; index < matches.size(); ++index) {
    if (index != 0) text += ", ";
    const el::isbn::IsbnMatch& match = matches[index];
    text += "offset " + std::to_string(match.char_offset) + " raw " + quoted(match.raw) + " isbn13 " +
            quoted(match.isbn13) + " isbn10 " +
            (match.isbn10.has_value() ? quoted(*match.isbn10) : std::string("none"));
  }
  text += "}";
  return text;
}

void expect_extraction(std::string_view text, const std::vector<ExpectedMatch>& expected, std::string_view label) {
  const std::vector<el::isbn::IsbnMatch> matches = el::isbn::extract_isbns(text);
  ++checks;
  if (matches.size() != expected.size()) {
    record_failure(label, "expected " + std::to_string(expected.size()) + " match(es), got " +
                              std::to_string(matches.size()) + " " + describe(matches));
    return;
  }
  for (std::size_t index = 0; index < expected.size(); ++index) {
    const el::isbn::IsbnMatch& match = matches[index];
    const ExpectedMatch& want = expected[index];
    const std::string where = std::string(label) + ", match " + std::to_string(index);
    if (match.char_offset != want.offset) {
      record_failure(where, "expected offset " + std::to_string(want.offset) + ", got " +
                                std::to_string(match.char_offset));
    } else if (match.char_offset > text.size() || match.raw.size() > text.size() - match.char_offset ||
               text.substr(match.char_offset, match.raw.size()) != match.raw) {
      record_failure(where, "raw " + quoted(match.raw) + " is not the text at offset " +
                                std::to_string(match.char_offset));
    }
    expect_equal(match.raw, want.raw, where + " raw");
    expect_equal(match.isbn13, want.isbn13, where + " isbn13");
    expect_optional_equal(match.isbn10, want.isbn10, where + " isbn10");
  }
}

void test_isbn10_checksums() {
  expect_isbn10_valid("0306406152");
  expect_isbn10_valid("0143039431");
  expect_isbn10_valid("0140449132");
  expect_isbn10_valid("080442957X");
  expect_isbn10_valid("080442957x");
  expect_isbn10_valid("155860832X");

  expect_isbn10_invalid("0306406153");
  expect_isbn10_invalid("0306406150");
  expect_isbn10_invalid("080442958X");
  expect_isbn10_invalid("030640615X");
  expect_isbn10_invalid("030640615");
  expect_isbn10_invalid("03064061522");
  expect_isbn10_invalid("0-306-40615-2");
  expect_isbn10_invalid("0 306 40615 2");
  expect_isbn10_invalid("X306406152");
  expect_isbn10_invalid("030640X152");
  expect_isbn10_invalid("abcdefghij");
  expect_isbn10_invalid("");
}

void test_isbn13_checksums() {
  expect_isbn13_valid("9780306406157");
  expect_isbn13_valid("9780143039433");
  expect_isbn13_valid("9780804429573");
  expect_isbn13_valid("9780132350884");
  expect_isbn13_valid("9780140449136");
  expect_isbn13_valid("9781558608320");
  expect_isbn13_valid("9780061148514");
  expect_isbn13_valid("9791234567896");

  expect_isbn13_invalid("9780306406158");
  expect_isbn13_invalid("9791234567897");
  expect_isbn13_invalid("978030640615");
  expect_isbn13_invalid("97803064061577");
  expect_isbn13_invalid("978-0-306-40615-7");
  expect_isbn13_invalid("978030640615 ");
  expect_isbn13_invalid("978030640615X");
  expect_isbn13_invalid("9770306406158");
  expect_isbn13_invalid("4006381333931");
  expect_isbn13_invalid("");
}

void test_isbn10_to_isbn13_conversion() {
  expect_conversion("0-306-40615-2", "9780306406157");
  expect_conversion("0306406152", "9780306406157");
  expect_conversion("0143039431", "9780143039433");
  expect_conversion("0 306 40615 2", "9780306406157");
  expect_conversion("080442957X", "9780804429573");
  expect_conversion("0-8044-2957-X", "9780804429573");
  expect_conversion("0-8044-2957-x", "9780804429573");
  expect_conversion("155860832X", "9781558608320");

  expect_conversion("0306406153", std::nullopt);
  expect_conversion("030640615", std::nullopt);
  expect_conversion("03064061522", std::nullopt);
  expect_conversion("0-306-40615-22", std::nullopt);
  expect_conversion("0.306.40615.2", std::nullopt);
  expect_conversion("0-306-40615-X", std::nullopt);
  expect_conversion("9780306406157", std::nullopt);
  expect_conversion("", std::nullopt);
}

void test_extraction_of_single_isbns() {
  expect_extraction("9780306406157", {{0, "9780306406157", "9780306406157", std::nullopt}},
                    "bare ISBN-13 yields one match with no ISBN-10");

  expect_extraction("0306406152", {{0, "0306406152", "9780306406157", "0306406152"}},
                    "bare ISBN-10 yields its normalised digits and the converted ISBN-13");

  expect_extraction("ISBN-13: 978-0-679-72316-5", {{9, "978-0-679-72316-5", "9780679723165", std::nullopt}},
                    "labelled hyphenated ISBN-13 starts after the label");

  expect_extraction("ISBN-10: 0-306-40615-2", {{9, "0-306-40615-2", "9780306406157", "0306406152"}},
                    "labelled hyphenated ISBN-10 keeps the raw separators");

  expect_extraction("(978-0-306-40615-7).", {{1, "978-0-306-40615-7", "9780306406157", std::nullopt}},
                    "surrounding punctuation stays outside the raw match");

  expect_extraction("ISBN 978 0 306 40615 7", {{5, "978 0 306 40615 7", "9780306406157", std::nullopt}},
                    "space separated ISBN-13 is accepted");

  expect_extraction("0 306 40615 2", {{0, "0 306 40615 2", "9780306406157", "0306406152"}},
                    "space separated ISBN-10 is accepted");

  expect_extraction("0-8044-2957-X", {{0, "0-8044-2957-X", "9780804429573", "080442957X"}},
                    "ISBN-10 with a trailing X is accepted");

  expect_extraction("0-8044-2957-x", {{0, "0-8044-2957-x", "9780804429573", "080442957X"}},
                    "lowercase x is normalised to uppercase X in the isbn10 field");

  expect_extraction("Title: The Bell Jar\nISBN-13: 978-0-06-114851-4", {{29, "978-0-06-114851-4", "9780061148514", std::nullopt}},
                    "ISBN-13 on a line of its own is found after the newline");

  expect_extraction("0306406152, 0-14-044913-2",
                    {{0, "0306406152", "9780306406157", "0306406152"},
                     {12, "0-14-044913-2", "9780140449136", "0140449132"}},
                    "two comma separated ISBN-10s are reported in reading order");
}

void test_extraction_boundaries() {
  expect_extraction("0306406152 9780143039433",
                    {{0, "0306406152", "9780306406157", "0306406152"},
                     {11, "9780143039433", "9780143039433", std::nullopt}},
                    "an ISBN-10 and an ISBN-13 one space apart are both found");

  expect_extraction("9780306406157, 9780306406157",
                    {{0, "9780306406157", "9780306406157", std::nullopt},
                     {15, "9780306406157", "9780306406157", std::nullopt}},
                    "the same ISBN-13 twice is reported at both offsets");

  expect_extraction("ISBN: 0-306-40615-2 and 978-0-14-000005-4",
                    {{6, "0-306-40615-2", "9780306406157", "0306406152"},
                     {24, "978-0-14-000005-4", "9780140000054", std::nullopt}},
                    "an ISBN-10 and an ISBN-13 in one line keep their own raw text");

  expect_extraction("", {}, "empty text yields no matches");
  expect_extraction("no digits in this line", {}, "text without digits yields no matches");

  expect_extraction("x9780306406157", {}, "ISBN-13 glued to a leading letter is not a match");
  expect_extraction("9780306406157x", {}, "ISBN-13 glued to a trailing letter is not a match");
  expect_extraction("SKU0306406152", {}, "ISBN-10 glued to a leading word is not a match");
  expect_extraction("0306406152A", {}, "ISBN-10 glued to a trailing letter is not a match");
  expect_extraction("97803064061571", {}, "ISBN-13 with a fourteenth digit is not a match");
  expect_extraction("03064061529", {}, "ISBN-10 with an eleventh digit is not a match");
}

void test_extraction_rejects_lookalikes() {
  expect_extraction("Call 555-123-4567", {}, "a ten digit phone number with a bad checksum is rejected");
  expect_extraction("SSN 123-45-6789", {}, "a nine digit social security number is rejected");
  expect_extraction("4012888888881881", {}, "a sixteen digit card number is rejected");
  expect_extraction("4012-8888-8888-1881", {}, "a hyphenated sixteen digit card number is rejected");
  expect_extraction("4012 8888 8888 1881", {}, "a space separated sixteen digit card number is rejected");
  expect_extraction("0306406152999999", {}, "a valid ISBN-10 followed by six digits is rejected");
  expect_extraction("0306-4061-5299-9999", {}, "a valid ISBN-10 followed by six hyphenated digits is rejected");
  expect_extraction("9780306406158", {}, "ISBN-13 with a wrong check digit is rejected");
  expect_extraction("0306406153", {}, "ISBN-10 with a wrong check digit is rejected");
  expect_extraction("978-0-306-40615-8", {}, "hyphenated ISBN-13 with a wrong check digit hides no ISBN-10");
  expect_extraction("978-0-14-000005-9", {}, "hyphenated ISBN-13 with a wrong check digit hides no ISBN-10");
  expect_extraction("9770306406158", {}, "thirteen digits with a valid checksum but a 977 prefix are rejected");
  expect_extraction("4006381333931", {}, "an EAN-13 barcode with a valid check digit is rejected");
  expect_extraction("378-0-306-40615-7", {}, "thirteen digits with a 378 prefix hide no ISBN-10 either");
  expect_extraction("0-306-40615", {}, "an ISBN-10 missing its check digit is rejected");
  expect_extraction("0-306-40615-", {}, "an ISBN-10 truncated after a trailing hyphen is rejected");
  expect_extraction("97803064061-", {}, "an ISBN-13 truncated after a trailing hyphen is rejected");
  expect_extraction("0-306-40615-22", {}, "an ISBN-10 with an extra digit is rejected");
}

void test_extraction_rejects_ocr_identifiers_and_timestamps() {
  expect_extraction("OutlookEmoji-1473730260309_9781101906026_p0_v", {},
                    "an OCR identifier with an embedded ISBN-13 and underscore neighbours is rejected");
  expect_extraction("FAX_20170919_1505836727_133.pdf", {},
                    "a scanned fax file name with underscore separated digit runs is rejected");
  expect_extraction("2017-08-24 14:59 GMT", {}, "an ISO date and time is rejected");
  expect_extraction("2017-08-24 14:59", {}, "an ISO date and time without a zone is rejected");
}

void test_extraction_prefers_isbn13_over_contained_isbn10() {
  expect_extraction("978-0-14-000005-4", {{0, "978-0-14-000005-4", "9780140000054", std::nullopt}},
                    "an ISBN-13 absorbs the ISBN-10 formed by its last ten digits");

  expect_extraction("0-14-000005-4", {{0, "0-14-000005-4", "9780140000054", "0140000054"}},
                    "the same ten digits without the prefix are reported as an ISBN-10");

  expect_extraction("Ref 9783064061569.", {{4, "9783064061569", "9783064061569", std::nullopt}},
                    "an ISBN-13 whose last ten digits form a valid ISBN-10 stays a single match");
}

void test_extraction_from_receipt_text() {
  const std::string_view text =
      "Lot 118: Modern first editions. ISBN-13: 978-0-14-000005-4 (cloth). Also ISBN 0-14-044913-2 and "
      "0-8044-2957-X. Call 555-123-4567 or use card 4012-8888-8888-1881.";

  expect_extraction(text,
                    {{41, "978-0-14-000005-4", "9780140000054", std::nullopt},
                     {78, "0-14-044913-2", "9780140449136", "0140449132"},
                     {96, "0-8044-2957-X", "9780804429573", "080442957X"}},
                    "receipt text yields the three ISBNs and no phone or card number");

  expect_extraction("0-306-40615-2 (pbk). 9780306406157 (hdbk).",
                    {{0, "0-306-40615-2", "9780306406157", "0306406152"},
                     {21, "9780306406157", "9780306406157", std::nullopt}},
                    "an ISBN-10 and its own ISBN-13 both appear and stay separate");
}

void test_extraction_rejects_hyphenated_neighbours() {
  expect_extraction("555-0306406152", {}, "an ISBN-10 preceded by digits and a hyphen is rejected");
  expect_extraction("0306406152-9999", {}, "an ISBN-10 followed by a hyphen and digits is rejected");
  expect_extraction("555-9780306406157", {}, "an ISBN-13 preceded by digits and a hyphen is rejected");
  expect_extraction("9780306406157-9999", {}, "an ISBN-13 followed by a hyphen and digits is rejected");
  expect_extraction("555-0-306-40615-2", {}, "a hyphenated ISBN-10 preceded by digits and a hyphen is rejected");

  expect_extraction("0306406152 9780143039433",
                    {{0, "0306406152", "9780306406157", "0306406152"},
                     {11, "9780143039433", "9780143039433", std::nullopt}},
                    "space separated neighbours still yield both ISBNs");
}

void test_extraction_accepts_tab_separators() {
  expect_extraction("978\t0\t306\t40615\t7", {{0, "978\t0\t306\t40615\t7", "9780306406157", std::nullopt}},
                    "tab separated ISBN-13 is accepted");
  expect_extraction("0\t306\t40615\t2", {{0, "0\t306\t40615\t2", "9780306406157", "0306406152"}},
                    "tab separated ISBN-10 is accepted");
}

void test_extraction_reads_979_prefixed_isbns() {
  expect_extraction("9791234567896", {{0, "9791234567896", "9791234567896", std::nullopt}},
                    "a bare 979 ISBN-13 yields one match with no ISBN-10");
  expect_extraction("979-1-234567-89-6", {{0, "979-1-234567-89-6", "9791234567896", std::nullopt}},
                    "a hyphenated 979 ISBN-13 keeps its raw separators");
  expect_extraction("ISBN 979 1 234567 89 6", {{5, "979 1 234567 89 6", "9791234567896", std::nullopt}},
                    "a space separated 979 ISBN-13 is accepted after its label");
}

}

int main() {
  test_isbn10_checksums();
  test_isbn13_checksums();
  test_isbn10_to_isbn13_conversion();
  test_extraction_of_single_isbns();
  test_extraction_boundaries();
  test_extraction_rejects_lookalikes();
  test_extraction_rejects_ocr_identifiers_and_timestamps();
  test_extraction_prefers_isbn13_over_contained_isbn10();
  test_extraction_from_receipt_text();
  test_extraction_rejects_hyphenated_neighbours();
  test_extraction_accepts_tab_separators();
  test_extraction_reads_979_prefixed_isbns();

  if (failures != 0) {
    std::fprintf(stderr, "%d of %d check(s) failed\n", failures, checks);
    return 1;
  }
  std::printf("%d check(s) passed\n", checks);
  return 0;
}
