#include "epstein_library/heuristics.hpp"

#include "epstein_library/isbn.hpp"

#include <cstddef>
#include <cstdio>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace {

int failures = 0;

void check(bool condition, std::string_view label) {
  if (condition) return;
  ++failures;
  std::fprintf(stderr, "FAIL: %.*s\n", static_cast<int>(label.size()), label.data());
}

void check_equal(std::size_t actual, std::size_t expected, std::string_view label) {
  if (actual == expected) return;
  ++failures;
  std::fprintf(stderr, "FAIL: %.*s (expected %zu, got %zu)\n", static_cast<int>(label.size()),
               label.data(), expected, actual);
}

void check_equal(std::string_view actual, std::string_view expected, std::string_view label) {
  if (actual == expected) return;
  ++failures;
  std::fprintf(stderr, "FAIL: %.*s (expected \"%.*s\", got \"%.*s\")\n",
               static_cast<int>(label.size()), label.data(), static_cast<int>(expected.size()),
               expected.data(), static_cast<int>(actual.size()), actual.data());
}

std::vector<el::RawMention> scan(std::string_view content) {
  el::text::BookSignalScanner scanner;
  return scanner.scan_document("test-corpus", "document-1", content);
}

void check_excerpt(const el::RawMention& mention, std::string_view content, std::string_view label) {
  check(!mention.excerpt.empty(), label);
  check(mention.excerpt.size() <= 200, label);
  check(mention.excerpt.find('\n') == std::string::npos, label);
  check(mention.excerpt.find('\r') == std::string::npos, label);
  check(mention.excerpt.find("  ") == std::string::npos, label);
  if (!mention.raw_title) return;
  check(mention.excerpt.find(*mention.raw_title) != std::string::npos, label);
  check(mention.char_offset + mention.raw_title->size() <= content.size(), label);
  check(content.substr(mention.char_offset, mention.raw_title->size()) == *mention.raw_title, label);
}

void amazon_receipt_extracts_hardcover_and_paperback_titles() {
  const std::string_view content = R"text(Amazon.com order confirmation
Ordered: The Great Gatsby - Hardcover
$18.99
Ordered: "Sapiens: A Brief History of Humankind" - Paperback
Sold by: Amazon.com
)text";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 2, "amazon receipt mention count");
  if (mentions.size() != 2) return;

  check(mentions[0].raw_title == "The Great Gatsby", "hardcover title");
  check(mentions[0].relation == el::Relation::AmazonOrder, "hardcover relation");
  check(mentions[0].confidence == 0.85, "hardcover confidence");
  check(mentions[0].char_offset == content.find("The Great Gatsby"), "hardcover offset");
  check(mentions[0].raw_author == std::nullopt, "hardcover author absent");
  check(mentions[0].isbn13 == std::nullopt, "hardcover isbn absent");

  check(mentions[1].raw_title == "Sapiens: A Brief History of Humankind", "paperback title");
  check(mentions[1].relation == el::Relation::AmazonOrder, "paperback relation");
  check(mentions[1].confidence == 0.85, "paperback confidence");
  check(mentions[1].char_offset == content.find("Sapiens: A Brief History of Humankind"), "paperback offset");
  check(mentions[1].excerpt.find("Sapiens") != std::string::npos, "paperback excerpt");

  for (const el::RawMention& mention : mentions) {
    check_excerpt(mention, content, "amazon receipt excerpt");
  }
}

void amazon_format_line_before_sold_by_yields_one_title() {
  const std::string_view content = R"text(Hardcover: The Great Gatsby
Sold by: Amazon.com
)text";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 1, "format line mention count");
  if (mentions.size() != 1) return;
  check(mentions[0].raw_title == "The Great Gatsby", "format line title");
  check(mentions[0].relation == el::Relation::AmazonOrder, "format line relation");
  check(mentions[0].char_offset == content.find("The Great Gatsby"), "format line offset");
  check_excerpt(mentions[0], content, "format line excerpt");
}

void email_recommendation_captures_title_and_author() {
  const std::string_view content = R"text(From: jane@example.com
Subject: reading list

I recommend reading "Why We Get Sick" by Randolph Nesse. It changed how I think about health.
)text";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 1, "recommendation mention count");
  if (mentions.size() != 1) return;
  check(mentions[0].raw_title == "Why We Get Sick", "recommendation title");
  check(mentions[0].raw_author == "Randolph Nesse", "recommendation author");
  check(mentions[0].relation == el::Relation::EmailRecommendation, "recommendation relation");
  check(mentions[0].confidence == 0.75, "recommendation confidence");
  check(mentions[0].char_offset == content.find("Why We Get Sick"), "recommendation offset");
  check(mentions[0].excerpt.find("recommend") != std::string::npos, "recommendation excerpt");
  check_excerpt(mentions[0], content, "recommendation excerpt");
}

void email_copy_of_is_a_mention_with_author() {
  const std::string_view content =
      "I sent you a copy of \"On the Shortness of Life\" by Seneca last week. Let me know if it "
      "arrived.\n";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 1, "copy mention count");
  if (mentions.size() != 1) return;
  check(mentions[0].raw_title == "On the Shortness of Life", "copy title");
  check(mentions[0].raw_author == "Seneca", "copy author");
  check(mentions[0].relation == el::Relation::EmailMention, "copy relation");
  check(mentions[0].confidence == 0.70, "copy confidence");
  check(mentions[0].char_offset == content.find("On the Shortness of Life"), "copy offset");
  check_excerpt(mentions[0], content, "copy excerpt");
}

void recommendation_without_quotes_uses_title_case_phrase() {
  const std::string_view content = "I recommend The Great Gatsby for the club.\n";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 1, "unquoted recommendation count");
  if (mentions.size() != 1) return;
  check(mentions[0].raw_title == "The Great Gatsby", "unquoted recommendation title");
  check(mentions[0].relation == el::Relation::EmailRecommendation, "unquoted recommendation relation");
  check(mentions[0].confidence == 0.70, "unquoted recommendation confidence");
  check(mentions[0].char_offset == content.find("The Great Gatsby"), "unquoted recommendation offset");
}

void quoted_recommendation_without_author_has_no_author() {
  const std::string_view content = "I recommend \"Dune\" to everyone.\n";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 1, "authorless recommendation count");
  if (mentions.size() != 1) return;
  check(mentions[0].raw_title == "Dune", "authorless recommendation title");
  check(mentions[0].raw_author == std::nullopt, "authorless recommendation author");
  check(mentions[0].relation == el::Relation::EmailRecommendation, "authorless recommendation relation");
  check(mentions[0].confidence == 0.75, "authorless recommendation confidence");
}

void reading_mentions_carry_mention_confidence() {
  const std::string_view quoted = "I read \"The Great Gatsby\" last week.\n";
  const auto quoted_mentions = scan(quoted);
  check_equal(quoted_mentions.size(), 1, "quoted reading count");
  if (quoted_mentions.size() == 1) {
    check(quoted_mentions[0].raw_title == "The Great Gatsby", "quoted reading title");
    check(quoted_mentions[0].relation == el::Relation::EmailMention, "quoted reading relation");
    check(quoted_mentions[0].confidence == 0.70, "quoted reading confidence");
  }

  const std::string_view unquoted = "I finished The Great Gatsby yesterday.\n";
  const auto unquoted_mentions = scan(unquoted);
  check_equal(unquoted_mentions.size(), 1, "unquoted reading count");
  if (unquoted_mentions.size() == 1) {
    check(unquoted_mentions[0].raw_title == "The Great Gatsby", "unquoted reading title");
    check(unquoted_mentions[0].relation == el::Relation::EmailMention, "unquoted reading relation");
    check(unquoted_mentions[0].confidence == 0.65, "unquoted reading confidence");
  }
}

void book_called_phrase_is_a_mention() {
  const std::string_view content =
      "There is a book called \"The Secret History\" that you should read.\n";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 1, "book called count");
  if (mentions.size() != 1) return;
  check(mentions[0].raw_title == "The Secret History", "book called title");
  check(mentions[0].relation == el::Relation::EmailMention, "book called relation");
  check(mentions[0].confidence == 0.70, "book called confidence");
}

void apostrophe_inside_title_is_preserved() {
  const std::string_view content = "I recommend reading \"The Girl's Guide to Hunting\" today.\n";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 1, "apostrophe title count");
  if (mentions.size() != 1) return;
  check(mentions[0].raw_title == "The Girl's Guide to Hunting", "apostrophe title");
  check(mentions[0].relation == el::Relation::EmailRecommendation, "apostrophe relation");
}

void rare_book_memo_classifies_first_and_annotated_editions() {
  const std::string_view content = R"text(MEMO
Re: acquisitions
We kept a first edition of "Lolita" in the office safe.
The annotated edition of The Great Gatsby went to the vault.
)text";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 2, "rare book memo count");
  if (mentions.size() != 2) return;

  check(mentions[0].raw_title == "Lolita", "first edition title");
  check(mentions[0].relation == el::Relation::RareBookInvoice, "first edition relation");
  check(mentions[0].confidence == 0.80, "first edition confidence");
  check(mentions[0].char_offset == content.find("Lolita"), "first edition offset");

  check(mentions[1].raw_title == "The Great Gatsby", "annotated edition title");
  check(mentions[1].relation == el::Relation::RareBookInvoice, "annotated edition relation");
  check(mentions[1].confidence == 0.80, "annotated edition confidence");
  check(mentions[1].char_offset == content.find("The Great Gatsby"), "annotated edition offset");

  for (const el::RawMention& mention : mentions) {
    check_excerpt(mention, content, "rare book excerpt");
  }
}

void signed_and_limited_editions_are_rare_book_invoices() {
  const std::string_view content = R"text(Please ship the signed copy of "Lolita" to the vault.
He owns a limited edition of The Bell Jar.
)text";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 2, "signed editions count");
  if (mentions.size() != 2) return;
  check(mentions[0].raw_title == "Lolita", "signed copy title");
  check(mentions[1].raw_title == "The Bell Jar", "limited edition title");
  for (const el::RawMention& mention : mentions) {
    check(mention.relation == el::Relation::RareBookInvoice, "signed edition relation");
    check(mention.confidence == 0.80, "signed edition confidence");
  }
}

void draft_manuscript_is_a_manuscript_signal() {
  const std::string_view quoted = "Attached is the draft manuscript of \"The Bell Jar\" for your review.\n";
  const auto quoted_mentions = scan(quoted);
  check_equal(quoted_mentions.size(), 1, "draft manuscript count");
  if (quoted_mentions.size() == 1) {
    check(quoted_mentions[0].raw_title == "The Bell Jar", "draft manuscript title");
    check(quoted_mentions[0].relation == el::Relation::Manuscript, "draft manuscript relation");
    check(quoted_mentions[0].confidence == 0.80, "draft manuscript confidence");
    check(quoted_mentions[0].char_offset == quoted.find("The Bell Jar"), "draft manuscript offset");
  }

  const std::string_view titled = "The unpublished manuscript titled The Bell Jar is in the archive.\n";
  const auto titled_mentions = scan(titled);
  check_equal(titled_mentions.size(), 1, "titled manuscript count");
  if (titled_mentions.size() == 1) {
    check(titled_mentions[0].raw_title == "The Bell Jar", "titled manuscript title");
    check(titled_mentions[0].relation == el::Relation::Manuscript, "titled manuscript relation");
  }
}

void duplicate_titles_within_hundred_chars_collapse() {
  const std::string_view content = R"text(Ordered: The Great Gatsby - Hardcover
The Great Gatsby (Paperback)
)text";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 1, "duplicate title count");
  if (mentions.size() != 1) return;
  check(mentions[0].raw_title == "The Great Gatsby", "duplicate title");
  check(mentions[0].char_offset == content.find("The Great Gatsby"), "duplicate offset");
}

void same_title_far_apart_stays_separate() {
  std::string content = "Ordered: The Great Gatsby - Hardcover\n";
  content.append(160, '.');
  content.append("\nOrdered: The Great Gatsby - Paperback\n");
  const auto mentions = scan(content);
  check_equal(mentions.size(), 2, "far apart mention count");
  if (mentions.size() != 2) return;
  check(mentions[0].char_offset < mentions[1].char_offset, "far apart ordering");
  check(mentions[1].char_offset - mentions[0].char_offset > 100, "far apart distance");
  for (const el::RawMention& mention : mentions) {
    check(mention.raw_title == "The Great Gatsby", "far apart title");
    check_excerpt(mention, content, "far apart excerpt");
  }
}

void implausible_titles_are_rejected() {
  check_equal(scan("Ordered:\n").size(), 0, "empty title rejected");
  check_equal(scan("Ordered: IT\n").size(), 0, "short title rejected");
  check_equal(scan("Ordered: 1984\n").size(), 0, "numeric title rejected");
  check_equal(scan("Ordered: ...\n").size(), 0, "punctuation title rejected");
  std::string long_title = "Ordered: ";
  long_title.append(200, 'x');
  long_title.push_back('\n');
  check_equal(scan(long_title).size(), 0, "oversized title rejected");
}

void isbn_mentions_are_hard_coded() {
  struct Case {
    std::string_view content;
    el::Relation relation;
    std::string_view isbn13;
    std::optional<std::string_view> isbn10;
    std::size_t mention_count;
  };
  const Case cases[] = {
      {"Amazon order confirmed for ISBN 9780061120084.\n", el::Relation::AmazonOrder,
       "9780061120084", std::nullopt, 1},
      {"Invoice from AbeBooks for ISBN 978-0-06-112008-4.\n", el::Relation::RareBookInvoice,
       "9780061120084", std::nullopt, 1},
      {"FedEx shipping manifest covers ISBN 9780306406157.\n", el::Relation::ShippingManifest,
       "9780306406157", std::nullopt, 1},
      {"We discussed ISBN 9780141439518 in the meeting.\n", el::Relation::EmailMention,
       "9780141439518", std::nullopt, 1},
      {"ISBN 0-306-40615-2 is a valid ISBN-10.\n", el::Relation::EmailMention, "9780306406157",
       "0306406152", 1},
  };

  for (const Case& current : cases) {
    const auto mentions = scan(current.content);
    check_equal(mentions.size(), current.mention_count, "hard-coded isbn mention count");
    if (mentions.size() != current.mention_count) continue;
    const el::RawMention& mention = mentions[0];
    check_equal(mention.isbn13.value_or(""), current.isbn13, "hard-coded isbn13 digits");
    check(mention.relation == current.relation, "hard-coded isbn relation");
    check(mention.confidence == 0.95, "hard-coded isbn confidence");
    check_equal(mention.isbn10.has_value(), current.isbn10.has_value(), "hard-coded isbn10 presence");
    check_equal(mention.isbn10.value_or(""), current.isbn10.value_or(""),
                "hard-coded isbn10 digits");
    check(mention.raw_title == std::nullopt, "hard-coded isbn mention has no title");
    check(mention.char_offset < current.content.size(), "hard-coded isbn offset inside content");
    if (mention.char_offset < current.content.size()) {
      const char first = current.content[mention.char_offset];
      check(first >= '0' && first <= '9', "hard-coded isbn offset points at a digit");
    }
    check(mention.excerpt.find("ISBN") != std::string::npos, "hard-coded isbn excerpt");
  }
}

void repeated_isbn_is_deduplicated() {
  const std::string_view content = "ISBN 9780061120084 and again 978-0-06-112008-4.\n";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 1, "repeated isbn deduplicated");
  if (mentions.size() != 1) return;
  check_equal(mentions[0].isbn13.value_or(""), "9780061120084", "repeated isbn keeps isbn13");
  check(mentions[0].char_offset == content.find("9780061120084"), "repeated isbn keeps first offset");
}

void empty_and_whitespace_documents_yield_nothing() {
  check_equal(scan("").size(), 0, "empty document");
  check_equal(scan("   \n\t\r\n").size(), 0, "whitespace document");
}

void document_metadata_and_repeatability() {
  el::text::BookSignalScanner scanner;
  const std::string_view content = "I read \"The Great Gatsby\" last week.\n";
  const auto first = scanner.scan_document("corpus-a", "doc-42", content);
  check_equal(first.size(), 1, "metadata scan count");
  if (first.size() != 1) return;
  check(first[0].source_dataset == "corpus-a", "source dataset copied");
  check(first[0].document_id == "doc-42", "document id copied");
  check(first[0].relation == el::Relation::EmailMention, "metadata relation");

  const auto second = scanner.scan_document("corpus-a", "doc-42", content);
  check_equal(second.size(), first.size(), "repeatable count");
  if (second.size() == first.size()) {
    check(second[0].char_offset == first[0].char_offset, "repeatable offset");
    check(second[0].raw_title == first[0].raw_title, "repeatable title");
  }
}

void negative_business_email_yields_nothing() {
  const std::string_view content = R"text(Hi team,
Please review the attached Q3 revenue report before Thursday. We recommend Acme Corp for the logistics contract. The board wants the numbers finalized.
Thanks,
Dana
)text";
  check_equal(scan(content).size(), 0, "business email mentions");
}

void negative_flight_log_yields_nothing() {
  const std::string_view content = R"text(Flight log 2024-03-02
Departed JFK at 09:15, arrived Boston Logan 10:22. Fuel stop at Teterboro. Crew: M. Alvarez, J. Chen.
)text";
  check_equal(scan(content).size(), 0, "flight log mentions");
}

void negative_legal_boilerplate_yields_nothing() {
  const std::string_view content = R"text(LEGAL NOTICE
This Agreement is made as of January 1, 2024 between the parties. The parties acknowledge having read this Agreement and agree to its terms. Nothing in this Agreement shall be construed as a waiver.
)text";
  check_equal(scan(content).size(), 0, "legal boilerplate mentions");

  check_equal(scan("Please read the attached Quarterly Report before the meeting.\n").size(), 0,
              "business reading mentions");
  check_equal(scan("Having read This Agreement, the parties agree.\n").size(), 0,
              "capitalized legal phrase mentions");
}

void long_document_excerpt_is_centered_and_bounded() {
  std::string content;
  for (int index = 0; index < 40; ++index) content.append("lorem ipsum ");
  content.append("Ordered: The Great Gatsby - Hardcover\n");

  const auto mentions = scan(content);
  check_equal(mentions.size(), 1, "long document mention count");
  if (mentions.size() != 1) return;
  check(mentions[0].raw_title == "The Great Gatsby", "long document title");
  check(mentions[0].char_offset == content.find("The Great Gatsby"), "long document offset");
  check(mentions[0].excerpt.size() <= 200, "long document excerpt bound");
  check(mentions[0].excerpt.size() >= 120, "long document excerpt context");
  const std::size_t position = mentions[0].excerpt.find("The Great Gatsby");
  check(position != std::string::npos, "long document excerpt title");
  check(position > 0, "long document excerpt leading context");
  check(position + std::string_view("The Great Gatsby").size() < mentions[0].excerpt.size(),
        "long document excerpt trailing context");
  check(mentions[0].excerpt.find('\n') == std::string::npos, "long document excerpt single line");
}



void recommendation_triggers_cover_must_read_suggest_and_read_this() {
  const std::string_view must_read = "This is a must read: \"The Great Gatsby\".\n";
  const auto must_read_mentions = scan(must_read);
  check_equal(must_read_mentions.size(), 1, "must read count");
  if (must_read_mentions.size() == 1) {
    check(must_read_mentions[0].raw_title == "The Great Gatsby", "must read title");
    check(must_read_mentions[0].relation == el::Relation::EmailRecommendation, "must read relation");
    check(must_read_mentions[0].confidence == 0.75, "must read confidence");
  }

  const std::string_view suggest = "I suggest reading The Great Gatsby this summer.\n";
  const auto suggest_mentions = scan(suggest);
  check_equal(suggest_mentions.size(), 1, "suggest count");
  if (suggest_mentions.size() == 1) {
    check(suggest_mentions[0].raw_title == "The Great Gatsby", "suggest title");
    check(suggest_mentions[0].relation == el::Relation::EmailRecommendation, "suggest relation");
    check(suggest_mentions[0].confidence == 0.70, "suggest confidence");
  }

  const std::string_view read_this = "Read this: \"The Great Gatsby\".\n";
  const auto read_this_mentions = scan(read_this);
  check_equal(read_this_mentions.size(), 1, "read this count");
  if (read_this_mentions.size() == 1) {
    check(read_this_mentions[0].raw_title == "The Great Gatsby", "read this title");
    check(read_this_mentions[0].relation == el::Relation::EmailRecommendation, "read this relation");
    check(read_this_mentions[0].confidence == 0.75, "read this confidence");
  }
}

void kindle_and_book_titled_lines_are_recognized() {
  const std::string_view kindle = "Kindle Edition: The Great Gatsby\nSold by: Amazon.com\n";
  const auto kindle_mentions = scan(kindle);
  check_equal(kindle_mentions.size(), 1, "kindle count");
  if (kindle_mentions.size() == 1) {
    check(kindle_mentions[0].raw_title == "The Great Gatsby", "kindle title");
    check(kindle_mentions[0].relation == el::Relation::AmazonOrder, "kindle relation");
    check(kindle_mentions[0].confidence == 0.85, "kindle confidence");
    check(kindle_mentions[0].char_offset == kindle.find("The Great Gatsby"), "kindle offset");
  }

  const std::string_view titled = "She lent me a book titled \"The Great Gatsby\".\n";
  const auto titled_mentions = scan(titled);
  check_equal(titled_mentions.size(), 1, "book titled count");
  if (titled_mentions.size() == 1) {
    check(titled_mentions[0].raw_title == "The Great Gatsby", "book titled title");
    check(titled_mentions[0].relation == el::Relation::EmailMention, "book titled relation");
    check(titled_mentions[0].confidence == 0.70, "book titled confidence");
  }
}

void quoted_title_with_field_label_is_preserved() {
  const std::string_view content = "Ordered: \"Title: A Novel\"\n";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 1, "field label title count");
  if (mentions.size() != 1) return;
  check(mentions[0].raw_title == "Title: A Novel", "field label title");
  check(mentions[0].relation == el::Relation::AmazonOrder, "field label relation");
  check(mentions[0].char_offset == content.find("Title: A Novel"), "field label offset");
}

void unquoted_title_stops_before_by_author() {
  const std::string_view content = "I finished The Great Gatsby by Fitzgerald yesterday.\n";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 1, "by author mention count");
  if (mentions.size() != 1) return;
  check_equal(mentions[0].raw_title.value_or(""), "The Great Gatsby", "by author title");
  check_equal(mentions[0].raw_author.value_or(""), "Fitzgerald", "by author author");
  check(mentions[0].relation == el::Relation::EmailMention, "by author relation");
  check(mentions[0].char_offset == content.find("The Great Gatsby"), "by author offset");
  check_excerpt(mentions[0], content, "by author excerpt");
}

void multi_word_connectors_keep_the_whole_title() {
  const std::string_view lord = "I finished The Lord of the Flies last night.\n";
  const auto lord_mentions = scan(lord);
  check_equal(lord_mentions.size(), 1, "lord of the flies count");
  if (lord_mentions.size() == 1) {
    check_equal(lord_mentions[0].raw_title.value_or(""), "The Lord of the Flies",
                "lord of the flies title");
    check(lord_mentions[0].relation == el::Relation::EmailMention, "lord of the flies relation");
    check(lord_mentions[0].char_offset == lord.find("The Lord of the Flies"),
          "lord of the flies offset");
  }

  const std::string_view catcher = "I read The Catcher in the Rye last year.\n";
  const auto catcher_mentions = scan(catcher);
  check_equal(catcher_mentions.size(), 1, "catcher in the rye count");
  if (catcher_mentions.size() == 1) {
    check_equal(catcher_mentions[0].raw_title.value_or(""), "The Catcher in the Rye",
                "catcher in the rye title");
    check(catcher_mentions[0].char_offset == catcher.find("The Catcher in the Rye"),
          "catcher in the rye offset");
  }

  const std::string_view war = "I recommend The War of the Worlds to everyone.\n";
  const auto war_mentions = scan(war);
  check_equal(war_mentions.size(), 1, "war of the worlds count");
  if (war_mentions.size() == 1) {
    check_equal(war_mentions[0].raw_title.value_or(""), "The War of the Worlds",
                "war of the worlds title");
    check(war_mentions[0].relation == el::Relation::EmailRecommendation,
          "war of the worlds relation");
  }
}

void curly_quotes_are_accepted() {
  const std::string_view content = "I recommend “The Great Gatsby” by Fitzgerald this summer.\n";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 1, "curly double quote count");
  if (mentions.size() != 1) return;
  check_equal(mentions[0].raw_title.value_or(""), "The Great Gatsby", "curly double quote title");
  check_equal(mentions[0].raw_author.value_or(""), "Fitzgerald", "curly double quote author");
  check(mentions[0].relation == el::Relation::EmailRecommendation, "curly double quote relation");
  check(mentions[0].char_offset == content.find("The Great Gatsby"), "curly double quote offset");

  const std::string_view single = "She lent me a book titled ‘The Great Gatsby’.\n";
  const auto single_mentions = scan(single);
  check_equal(single_mentions.size(), 1, "curly single quote count");
  if (single_mentions.size() == 1) {
    check_equal(single_mentions[0].raw_title.value_or(""), "The Great Gatsby",
                "curly single quote title");
    check(single_mentions[0].relation == el::Relation::EmailMention, "curly single quote relation");
  }
}

void amazon_possessive_classifies_isbn_as_order() {
  const std::string_view content = "Amazon’s receipt lists ISBN 9780061120084.\n";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 1, "amazon possessive count");
  if (mentions.size() != 1) return;
  check(mentions[0].relation == el::Relation::AmazonOrder, "amazon possessive relation");
  check_equal(mentions[0].isbn13.value_or(""), "9780061120084", "amazon possessive isbn13");
}

void company_suffixes_are_rejected() {
  check_equal(scan("Ordered: Acme Industries\n").size(), 0, "industries suffix rejected");
  check_equal(scan("Ordered: Acme Systems\n").size(), 0, "systems suffix rejected");
  check_equal(scan("Ordered: Acme Solutions\n").size(), 0, "solutions suffix rejected");
  check_equal(scan("Ordered: Acme Holdings\n").size(), 0, "holdings suffix rejected");
  check_equal(scan("Ordered: Acme Enterprises\n").size(), 0, "enterprises suffix rejected");
  check_equal(scan("Ordered: Acme Services\n").size(), 0, "services suffix rejected");
  check_equal(scan("Ordered: Acme Technologies\n").size(), 0, "technologies suffix rejected");
}

void repeated_title_keeps_each_separate_window() {
  std::string content = "Ordered: The Great Gatsby - Hardcover\n";
  content.append(160, '.');
  content.append("\nOrdered: The Great Gatsby - Paperback\n");
  content.append(160, '.');
  content.append("\nOrdered: The Great Gatsby - Kindle Edition\n");
  const auto mentions = scan(content);
  check_equal(mentions.size(), 3, "spaced duplicate titles stay separate");
  for (const el::RawMention& mention : mentions) {
    check_equal(mention.raw_title.value_or(""), "The Great Gatsby", "spaced duplicate title");
    check(mention.relation == el::Relation::AmazonOrder, "spaced duplicate relation");
  }
}

void negative_plist_timestamps_yield_nothing() {
  check_equal(scan("<key>date-received</key> <integer>1477691618</integer>").size(), 0,
              "plist date-received mentions");
  check_equal(scan("date-received 1291992991").size(), 0, "plist bare date-received mentions");
  check_equal(scan("<key>date-sent</key> <real>1477691618.0</real>").size(), 0,
              "plist date-sent mentions");
}

void negative_account_and_phone_numbers_yield_nothing() {
  check_equal(scan("Chase Epay 1388652714 Web").size(), 0, "account number mentions");
  check_equal(scan("340 775 8111 if you have").size(), 0, "phone number mentions");
  check_equal(scan("<td>AIR FRANCE</td><td>9209114272</td>").size(), 0,
              "wire number table cell mentions");
  check_equal(scan("date-received 0-306-40615-2").size(), 0, "plist hyphenated number mentions");
  check_equal(scan("phone 0-14-044913-2").size(), 0, "phone hyphenated number mentions");
}

void negative_confidentiality_footer_yields_nothing() {
  check_equal(scan("THE INFORMATION IN THIS TRANSMISSION IS CONFIDENTIAL AND IS MEANT TO BE READ "
                   "AND USED ONLY BY THE INTENDED RECIPIENT")
                  .size(),
              0, "confidentiality footer mentions");
}

void negative_suggest_prose_yields_nothing() {
  check_equal(scan("suggesting anyone other than Epstein and Maxwell").size(), 0,
              "suggesting prose mentions");
  check_equal(scan("suggested that some EM IG commodity").size(), 0, "suggested acronym mentions");
  check_equal(scan("suggested to check the following in iPhone Settings").size(), 0,
              "suggested settings mentions");
  const std::string_view flight =
      "suggested “that flight would not pose an insurmountable burden for her”";
  check_equal(scan(flight).size(), 0, "suggested quoted clause mentions");
}

void negative_reading_clauses_yield_nothing() {
  const std::string_view letter =
      "his father during the 1960 election which read:“Dear Jack: Don&#x27;t buy one more vote "
      "than necessary.I&#x27;ll be damned if I pay for a landslide.”";
  check_equal(scan(letter).size(), 0, "which read letter mentions");

  const std::string_view note =
      "the note that read:\"Dear Jack: thanks for everything you have done this year.\"";
  check_equal(scan(note).size(), 0, "that read letter mentions");

  const std::string_view meant =
      "the file is meant to be read \"The Great Gatsby\" according to the clerk";
  check_equal(scan(meant).size(), 0, "meant to be read mentions");
}

void negative_all_caps_headings_yield_nothing() {
  check_equal(scan("## RECOMMENDED BEST PRACTICES IN # MANAGING FOUNDATION INVESTMENTS").size(), 0,
              "all caps heading mentions");
  check_equal(scan("Ordered: EM IG\n").size(), 0, "two word acronym title mentions");
  check_equal(scan("we recommend Department of Justice review before the hearing starts").size(), 0,
              "agency phrase mentions");
  check_equal(scan("I recommend reading \"A Portrait of the Artist as a Young Man. Volume Two of "
                   "the Collected Letters, with an Introduction by the Editor\"")
                  .size(),
              0, "long sentence title mentions");
}

void isbn_ten_requires_a_label_or_hyphen_grouping() {
  const std::string_view labelled = "Catalog entry ISBN 0-306-40615-2 confirmed.\n";
  const auto labelled_mentions = scan(labelled);
  check_equal(labelled_mentions.size(), 1, "labelled isbn10 count");
  if (labelled_mentions.size() == 1) {
    check_equal(labelled_mentions[0].isbn10.value_or(""), "0306406152", "labelled isbn10 digits");
    check_equal(labelled_mentions[0].isbn13.value_or(""), "9780306406157",
                "labelled isbn10 isbn13");
    check(labelled_mentions[0].confidence == 0.95, "labelled isbn10 confidence");
  }

  const std::string_view grouped = "The 0-14-044913-2 edition is on the shelf.\n";
  const auto grouped_mentions = scan(grouped);
  check_equal(grouped_mentions.size(), 1, "hyphenated isbn10 count");
  if (grouped_mentions.size() == 1) {
    check_equal(grouped_mentions[0].isbn10.value_or(""), "0140449132", "hyphenated isbn10 digits");
    check_equal(grouped_mentions[0].char_offset, grouped.find("0-14-044913-2"),
                "hyphenated isbn10 offset");
  }

  check_equal(scan("Reference 0306406152 filed today.\n").size(), 0, "bare isbn10 mentions");
}

void isbn_thirteen_keeps_the_979_prefix() {
  const std::string_view content = "Shipment 9791090636071 left the depot.\n";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 1, "979 isbn13 count");
  if (mentions.size() != 1) return;
  check_equal(mentions[0].isbn13.value_or(""), "9791090636071", "979 isbn13 digits");
  check(mentions[0].isbn10 == std::nullopt, "979 isbn13 has no isbn10");
  check(mentions[0].confidence == 0.95, "979 isbn13 confidence");
  check(mentions[0].relation == el::Relation::EmailMention, "979 isbn13 relation");
}

void suggest_with_book_noun_is_a_recommendation() {
  const std::string_view content = "I suggested the book The Great Gatsby to the club.\n";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 1, "suggest the book count");
  if (mentions.size() != 1) return;
  check_equal(mentions[0].raw_title.value_or(""), "The Great Gatsby", "suggest the book title");
  check(mentions[0].relation == el::Relation::EmailRecommendation, "suggest the book relation");
  check(mentions[0].confidence == 0.70, "suggest the book confidence");
  check(mentions[0].char_offset == content.find("The Great Gatsby"), "suggest the book offset");
}

void html_entities_decode_in_titles_and_excerpts() {
  const std::string_view content =
      "I recommend reading \"Don&#x27;t Sweat the Small Stuff\" by Robert Carlson.\n";
  const auto mentions = scan(content);
  check_equal(mentions.size(), 1, "entity title count");
  if (mentions.size() != 1) return;
  check_equal(mentions[0].raw_title.value_or(""), "Don't Sweat the Small Stuff", "entity title");
  check_equal(mentions[0].raw_author.value_or(""), "Robert Carlson", "entity author");
  check(mentions[0].relation == el::Relation::EmailRecommendation, "entity relation");
  check(mentions[0].confidence == 0.75, "entity confidence");
  check(mentions[0].char_offset == content.find("Don&#x27;t"), "entity title offset");
  check(mentions[0].excerpt.find("Don't Sweat the Small Stuff") != std::string::npos,
        "entity excerpt decoded");
  check(mentions[0].excerpt.find("&#x27;") == std::string::npos, "entity excerpt keeps no code");

  const std::string_view ampersand =
      "I recommend reading \"The Bell Jar &amp; Other Stories\" for the club.\n";
  const auto ampersand_mentions = scan(ampersand);
  check_equal(ampersand_mentions.size(), 1, "ampersand title count");
  if (ampersand_mentions.size() == 1) {
    check_equal(ampersand_mentions[0].raw_title.value_or(""), "The Bell Jar & Other Stories",
                "ampersand title decoded");
    check(ampersand_mentions[0].excerpt.find("The Bell Jar & Other Stories") != std::string::npos,
          "ampersand excerpt decoded");
  }
}

void negative_phone_number_shaped_isbn_ten_yield_nothing() {
  check_equal(scan("Call the front desk at 212-637-2322 tonight").size(), 0,
              "212 phone number mentions");
  check_equal(scan("Reservations 800-669-3907").size(), 0, "800 phone number mentions");
  check_equal(scan("Employment Counselor Regal Domestics, Inc. 301-770-4995 301-770-4998 fax")
                  .size(),
              0, "301 phone and fax number mentions");
}

void labelled_and_grouped_isbn_ten_still_pass() {
  const std::string_view hash = "ISBN # 0689711999";
  const auto hash_mentions = scan(hash);
  check_equal(hash_mentions.size(), 1, "hash labelled isbn10 count");
  if (hash_mentions.size() == 1) {
    check_equal(hash_mentions[0].isbn10.value_or(""), "0689711999", "hash labelled isbn10 digits");
    check_equal(hash_mentions[0].isbn13.value_or(""), "9780689711992",
                "hash labelled isbn10 isbn13");
    check_equal(hash_mentions[0].char_offset, hash.find("0689711999"),
                "hash labelled isbn10 offset");
  }

  const std::string_view equals = "ISBN=0195018346";
  const auto equals_mentions = scan(equals);
  check_equal(equals_mentions.size(), 1, "equals labelled isbn10 count");
  if (equals_mentions.size() == 1) {
    check_equal(equals_mentions[0].isbn10.value_or(""), "0195018346",
                "equals labelled isbn10 digits");
    check_equal(equals_mentions[0].isbn13.value_or(""), "9780195018349",
                "equals labelled isbn10 isbn13");
    check_equal(equals_mentions[0].char_offset, equals.find("0195018346"),
                "equals labelled isbn10 offset");
  }

  const std::string_view grouped = "The 0-306-40615-2 edition sits on the shelf.";
  const auto grouped_mentions = scan(grouped);
  check_equal(grouped_mentions.size(), 1, "three hyphen isbn10 count");
  if (grouped_mentions.size() == 1) {
    check_equal(grouped_mentions[0].isbn10.value_or(""), "0306406152",
                "three hyphen isbn10 digits");
    check_equal(grouped_mentions[0].isbn13.value_or(""), "9780306406157",
                "three hyphen isbn10 isbn13");
    check_equal(grouped_mentions[0].char_offset, grouped.find("0-306-40615-2"),
                "three hyphen isbn10 offset");
  }
}

void negative_calendar_date_and_html_titles_yield_nothing() {
  check_equal(scan("Monday, December 17, 2012 12:11 PM").size(), 0,
              "bare weekday timestamp mentions");
  check_equal(scan("Ordered: Monday, December 17, 2012 12:11 PM\n").size(), 0,
              "ordered weekday timestamp mentions");
  check_equal(scan("Date ordered: June 8, 2017 Kits ordered: 30\n").size(), 0,
              "month day year line mentions");
  check_equal(scan("</td></tr><tr><td>December 04, 2018</td>").size(), 0,
              "html date line mentions");
  check_equal(scan("<tr><td>Date ordered:</td></tr><tr><td>December 04, 2018</td></tr>")
                  .size(),
              0, "html table date row mentions");
  check_equal(scan("Ordered: October 1964\n").size(), 1, "october 1964 title kept");
}

}

int main() {
  amazon_receipt_extracts_hardcover_and_paperback_titles();
  amazon_format_line_before_sold_by_yields_one_title();
  email_recommendation_captures_title_and_author();
  email_copy_of_is_a_mention_with_author();
  recommendation_without_quotes_uses_title_case_phrase();
  quoted_recommendation_without_author_has_no_author();
  reading_mentions_carry_mention_confidence();
  book_called_phrase_is_a_mention();
  apostrophe_inside_title_is_preserved();
  rare_book_memo_classifies_first_and_annotated_editions();
  signed_and_limited_editions_are_rare_book_invoices();
  draft_manuscript_is_a_manuscript_signal();
  duplicate_titles_within_hundred_chars_collapse();
  same_title_far_apart_stays_separate();
  implausible_titles_are_rejected();
  isbn_mentions_are_hard_coded();
  repeated_isbn_is_deduplicated();
  empty_and_whitespace_documents_yield_nothing();
  document_metadata_and_repeatability();
  recommendation_triggers_cover_must_read_suggest_and_read_this();
  kindle_and_book_titled_lines_are_recognized();
  quoted_title_with_field_label_is_preserved();
  unquoted_title_stops_before_by_author();
  multi_word_connectors_keep_the_whole_title();
  curly_quotes_are_accepted();
  amazon_possessive_classifies_isbn_as_order();
  company_suffixes_are_rejected();
  repeated_title_keeps_each_separate_window();
  negative_business_email_yields_nothing();
  negative_flight_log_yields_nothing();
  negative_legal_boilerplate_yields_nothing();
  long_document_excerpt_is_centered_and_bounded();
  negative_plist_timestamps_yield_nothing();
  negative_account_and_phone_numbers_yield_nothing();
  negative_confidentiality_footer_yields_nothing();
  negative_suggest_prose_yields_nothing();
  negative_reading_clauses_yield_nothing();
  negative_all_caps_headings_yield_nothing();
  isbn_ten_requires_a_label_or_hyphen_grouping();
  isbn_thirteen_keeps_the_979_prefix();
  suggest_with_book_noun_is_a_recommendation();
  html_entities_decode_in_titles_and_excerpts();
  negative_phone_number_shaped_isbn_ten_yield_nothing();
  labelled_and_grouped_isbn_ten_still_pass();
  negative_calendar_date_and_html_titles_yield_nothing();

  if (failures == 0) {
    std::printf("test_heuristics: all checks passed\n");
    return 0;
  }
  std::fprintf(stderr, "test_heuristics: %d failed checks\n", failures);
  return 1;
}
