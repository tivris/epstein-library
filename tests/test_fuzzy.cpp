#include "epstein_library/fuzzy.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

void fail(const std::string& label, const std::string& detail) {
  ++g_failures;
  std::cerr << "FAIL: " << label << "\n  " << detail << "\n";
}

std::string quoted(std::string_view text) { return "\"" + std::string(text) + "\""; }

void check_true(const std::string& label, bool condition) {
  ++g_checks;
  if (!condition) {
    fail(label, "expected true, got false");
  }
}

void check_text(const std::string& label, std::string_view actual, std::string_view expected) {
  ++g_checks;
  if (actual != expected) {
    fail(label, "expected " + quoted(expected) + ", got " + quoted(actual));
  }
}

void check_count(const std::string& label, std::size_t actual, std::size_t expected) {
  ++g_checks;
  if (actual != expected) {
    fail(label, "expected " + std::to_string(expected) + ", got " + std::to_string(actual));
  }
}

void check_close(const std::string& label, double actual, double expected, double tolerance) {
  ++g_checks;
  if (!(std::abs(actual - expected) <= tolerance)) {
    fail(label, "expected " + std::to_string(expected) + " +/- " + std::to_string(tolerance) +
                    ", got " + std::to_string(actual));
  }
}

void check_at_least(const std::string& label, double actual, double minimum) {
  ++g_checks;
  if (!(actual >= minimum)) {
    fail(label, "expected >= " + std::to_string(minimum) + ", got " + std::to_string(actual));
  }
}

void check_at_most(const std::string& label, double actual, double maximum) {
  ++g_checks;
  if (!(actual <= maximum)) {
    fail(label, "expected <= " + std::to_string(maximum) + ", got " + std::to_string(actual));
  }
}

std::vector<el::catalog::CatalogEntry> make_catalog() {
  const std::vector<std::string> titles = {
      "Warped Passages",
      "On the Shortness of Life",
      "Why We Get Sick",
      "Lolita",
      "The Annals of Unsolved Crime",
      "On War",
      "The Selfish Gene",
      "Thinking, Fast and Slow",
      "The Structure of Scientific Revolutions",
      "Godel, Escher, Bach: An Eternal Golden Braid",
      "The Feynman Lectures on Physics",
      "A Brief History of Time",
      "The Man Who Mistook His Wife for a Hat",
      "Silent Spring",
      "The Double Helix",
      "Guns, Germs, and Steel",
      "The Origin of Species",
      "Cosmos",
      "The Emperor of All Maladies",
      "The Sixth Extinction",
  };
  std::vector<el::catalog::CatalogEntry> entries;
  entries.reserve(titles.size());
  for (std::size_t i = 0; i < titles.size(); ++i) {
    el::catalog::CatalogEntry entry;
    entry.id = "bk-" + std::to_string(i + 1);
    entry.title = titles[i];
    entry.authors = {"author-" + std::to_string(i + 1)};
    entries.push_back(std::move(entry));
  }
  return entries;
}

el::catalog::BibliographicIndex make_index() {
  el::catalog::BibliographicIndex index;
  for (auto& entry : make_catalog()) {
    index.add(std::move(entry));
  }
  return index;
}

const std::string& title_of(const el::catalog::BibliographicIndex& index, std::size_t entry_index) {
  return index.at(entry_index).title;
}

void test_normalize_articles_and_punctuation() {
  using el::catalog::normalize_bibliographic_text;
  check_text("normalize: The World According to Pimm!",
             normalize_bibliographic_text("The World According to Pimm!"), "world according to pimm");
  check_text("normalize: padded A Tale: of Two Cities",
             normalize_bibliographic_text("  A  Tale: of Two Cities "), "tale of two cities");
  check_text("normalize: An Inquiry into the Nature of Things",
             normalize_bibliographic_text("An Inquiry into the Nature of Things"),
             "inquiry into the nature of things");
  check_text("normalize: lowercase and punctuation", normalize_bibliographic_text("Dune"), "dune");
  check_text("normalize: digits survive", normalize_bibliographic_text("Catch-22"), "catch 22");
  check_text("normalize: year only", normalize_bibliographic_text("1984"), "1984");
  check_text("normalize: repeated hyphens",
             normalize_bibliographic_text("Man--in--the--High--Castle"), "man in the high castle");
  check_text("normalize: tabs and newlines",
             normalize_bibliographic_text("\tThe Lord\n of   the Rings "), "lord of the rings");
  check_text("normalize: article stripped once",
             normalize_bibliographic_text("the the hobbit"), "the hobbit");
  check_text("normalize: article-sounding word kept",
             normalize_bibliographic_text("Theatre of War"), "theatre of war");
  check_text("normalize: leading spaces then article",
             normalize_bibliographic_text("   an   inquiry  "), "inquiry");
  check_text("normalize: apostrophe separates",
             normalize_bibliographic_text("Ender's Game"), "ender s game");
  check_text("normalize: unmapped symbol separates",
             normalize_bibliographic_text("Caf\xc3\xa9 \xe2\x80\x94 Bar"), "cafe bar");
  check_text("normalize: superscript separates", normalize_bibliographic_text("M\xc2\xb2"), "m");
}

void test_normalize_accent_folding() {
  using el::catalog::normalize_bibliographic_text;
  check_text("fold: cafe acute", normalize_bibliographic_text("Café Society"), "cafe society");
  check_text("fold: cafe acute upper", normalize_bibliographic_text("CAFÉ SOCIETY"),
             "cafe society");
  check_text("fold: cafe grave", normalize_bibliographic_text("Cafè"), "cafe");
  check_text("fold: cafe circumflex", normalize_bibliographic_text("Cafê"), "cafe");
  check_text("fold: cafe diaeresis", normalize_bibliographic_text("Cafë"), "cafe");
  check_text("fold: a variants", normalize_bibliographic_text("cá cà câ cä cã"),
             "ca ca ca ca ca");
  check_text("fold: a variants upper", normalize_bibliographic_text("CÁ CÀ CÂ CÄ CÃ"),
             "ca ca ca ca ca");
  check_text("fold: i variants", normalize_bibliographic_text("í ì î ï"), "i i i i");
  check_text("fold: i variants upper", normalize_bibliographic_text("Í Ì Î Ï"), "i i i i");
  check_text("fold: o variants", normalize_bibliographic_text("ó ò ô ö õ"), "o o o o o");
  check_text("fold: o variants upper", normalize_bibliographic_text("Ó Ò Ô Ö Õ"), "o o o o o");
  check_text("fold: u variants", normalize_bibliographic_text("ú ù û ü"), "u u u u");
  check_text("fold: u variants upper", normalize_bibliographic_text("Ú Ù Û Ü"), "u u u u");
  check_text("fold: enye", normalize_bibliographic_text("Señor Niño"), "senor nino");
  check_text("fold: cedilla", normalize_bibliographic_text("François Garçon"), "francois garcon");
  check_text("fold: sharp s", normalize_bibliographic_text("Straße"), "strasse");
  check_text("fold: garcia marquez", normalize_bibliographic_text("García Márquez"),
             "garcia marquez");
  check_text("fold: garcia marquez upper", normalize_bibliographic_text("GARCÍA MÁRQUEZ"),
             "garcia marquez");
  check_text("fold: extended a", normalize_bibliographic_text("bĀ bā bĂ bă"), "ba ba ba ba");
  check_text("fold: extended c", normalize_bibliographic_text("Ć ć Č č"), "c c c c");
  check_text("fold: extended e", normalize_bibliographic_text("Ē ē Ě ě"), "e e e e");
  check_text("fold: polish lodz", normalize_bibliographic_text("Łódź"), "lodz");
  check_text("fold: polish lodz upper", normalize_bibliographic_text("ŁÓDŹ"), "lodz");
  check_text("fold: czech dvorak", normalize_bibliographic_text("Dvořák"), "dvorak");
  check_text("fold: oeuvre ligature", normalize_bibliographic_text("Œuvre"), "oeuvre");
  check_text("fold: aesop ligature", normalize_bibliographic_text("Æsop"), "aesop");
  check_text("fold: dutch ij ligature", normalize_bibliographic_text("Ĳsselmeer"), "ijsselmeer");
  check_text("fold: article stripped after folding",
             normalize_bibliographic_text("À la Recherche du Temps Perdu"),
             "la recherche du temps perdu");
  check_text("fold: cafe equals cafe", normalize_bibliographic_text("Café Society"),
             normalize_bibliographic_text("Cafe Society"));
  check_close("fold: cafe trigram identity",
              el::catalog::trigram_similarity("Café Society", "Cafe Society"), 1.0, 1e-12);
  check_count("fold: cafe levenshtein identity",
              el::catalog::levenshtein_distance(normalize_bibliographic_text("Café"), "cafe"), 0);
  check_text("fold: idempotent on folded latin",
             normalize_bibliographic_text(normalize_bibliographic_text("Café Straße")),
             "cafe strasse");
}

void test_normalize_edge_cases() {
  using el::catalog::normalize_bibliographic_text;
  check_text("normalize: empty", normalize_bibliographic_text(""), "");
  check_text("normalize: blank", normalize_bibliographic_text("   \t\n "), "");
  check_text("normalize: punctuation only", normalize_bibliographic_text("!!! ... ???"), "");
  check_text("normalize: lone article the", normalize_bibliographic_text("the"), "the");
  check_text("normalize: lone article a", normalize_bibliographic_text("A"), "a");
  check_text("normalize: lone article an", normalize_bibliographic_text("an"), "an");
  check_text("normalize: article with no remainder is kept",
             normalize_bibliographic_text("  The  "), "the");
  const std::vector<std::string> samples = {"The World According to Pimm!", "  A  Tale: of Two Cities ",
                                            "", "the", "An O'Brien Book", "1984", "Catch-22",
                                            "Café Straße", "Łódź"};
  for (const std::string& sample : samples) {
    const std::string once = normalize_bibliographic_text(sample);
    const std::string twice = normalize_bibliographic_text(once);
    check_text("normalize: idempotent for " + quoted(sample), twice, once);
  }
}

void test_levenshtein_known_pairs() {
  using el::catalog::levenshtein_distance;
  check_count("levenshtein: identical words", levenshtein_distance("lolita", "lolita"), 0);
  check_count("levenshtein: transposition", levenshtein_distance("lolita", "loilta"), 2);
  check_count("levenshtein: kitten sitting", levenshtein_distance("kitten", "sitting"), 3);
  check_count("levenshtein: flaw lawn", levenshtein_distance("flaw", "lawn"), 2);
  check_count("levenshtein: saturday sunday", levenshtein_distance("saturday", "sunday"), 3);
  check_count("levenshtein: one substitution", levenshtein_distance("abc", "abd"), 1);
  check_count("levenshtein: reversal of two", levenshtein_distance("ab", "ba"), 2);
  check_count("levenshtein: single insertion", levenshtein_distance("on war", "on wars"), 1);
  check_count("levenshtein: single deletion", levenshtein_distance("cosmos", "cosmo"), 1);
  check_count("levenshtein: empty vs empty", levenshtein_distance("", ""), 0);
  check_count("levenshtein: empty vs word", levenshtein_distance("", "lolita"), 6);
  check_count("levenshtein: word vs empty", levenshtein_distance("lolita", ""), 6);
  check_count("levenshtein: empty vs single", levenshtein_distance("", "x"), 1);
}

void test_levenshtein_invariants() {
  using el::catalog::levenshtein_distance;
  const std::vector<std::pair<std::string, std::string>> pairs = {
      {"warped passages", "warped pasages"},
      {"the annals of unsolved crime", "the anals of unsolvd crime"},
      {"on the shortness of life", "on the shortnes of life"},
      {"why we get sick", "why we get sik"},
      {"guns germs and steel", "guns germ and steel"},
      {"", "cosmos"},
  };
  for (const auto& [left, right] : pairs) {
    check_count("levenshtein: symmetry " + quoted(left) + "/" + quoted(right),
                levenshtein_distance(left, right), levenshtein_distance(right, left));
    const std::size_t longest = std::max(left.size(), right.size());
    check_true("levenshtein: within maximum length " + quoted(left) + "/" + quoted(right),
               levenshtein_distance(left, right) <= longest);
    check_true("levenshtein: triangle lower bound " + quoted(left) + "/" + quoted(right),
               levenshtein_distance(left, right) >= longest - std::min(left.size(), right.size()));
  }
}

void test_trigram_similarity_ranges() {
  using el::catalog::trigram_similarity;
  check_close("trigram: identical title", trigram_similarity("Lolita", "Lolita"), 1.0, 1e-12);
  check_close("trigram: identical after normalization",
              trigram_similarity("The Selfish Gene", "selfish gene!"), 1.0, 1e-12);
  check_close("trigram: both empty", trigram_similarity("", ""), 1.0, 1e-12);
  check_close("trigram: both punctuation", trigram_similarity("!!!", "???"), 1.0, 1e-12);
  check_close("trigram: one empty left", trigram_similarity("", "Lolita"), 0.0, 1e-12);
  check_close("trigram: one empty right", trigram_similarity("Lolita", ""), 0.0, 1e-12);
  check_close("trigram: single different letters", trigram_similarity("a", "b"), 0.0, 1e-12);
  check_close("trigram: single same letter", trigram_similarity("a", "a"), 1.0, 1e-12);
  check_at_least("trigram: ocr annals above 0.6",
                 trigram_similarity("The Annals of Unsolved Crime", "The Anals of Unsolvd Crime"),
                 0.6);
  check_at_least("trigram: ocr warped above 0.6",
                 trigram_similarity("Warped Passages", "Warped Pasages"), 0.6);
  check_at_most("trigram: unrelated below 0.2",
                trigram_similarity("Warped Passages", "Why We Get Sick"), 0.2);
  check_at_most("trigram: unrelated long below 0.2",
                trigram_similarity("On the Shortness of Life", "Quantum Chromodynamics"), 0.2);
  const std::vector<std::pair<std::string, std::string>> pairs = {
      {"Warped Passages", "Warped Pasages"},
      {"On War", "On War"},
      {"Silent Spring", "The Sixth Extinction"},
      {"", "Cosmos"},
      {"Godel, Escher, Bach", "Godel Escher Bach"},
  };
  for (const auto& [left, right] : pairs) {
    const double forward = trigram_similarity(left, right);
    const double backward = trigram_similarity(right, left);
    check_close("trigram: symmetry " + quoted(left) + "/" + quoted(right), forward, backward, 1e-12);
    check_true("trigram: lower bound " + quoted(left) + "/" + quoted(right), forward >= 0.0);
    check_true("trigram: upper bound " + quoted(left) + "/" + quoted(right), forward <= 1.0);
  }
}

void test_index_accessors() {
  el::catalog::BibliographicIndex index;
  check_count("index: empty size", index.size(), 0);
  check_true("index: empty query is empty", index.query("Lolita", 5, 0.5).empty());

  for (auto& entry : make_catalog()) {
    index.add(std::move(entry));
  }
  check_count("index: size after adds", index.size(), 20);
  check_text("index: first title", index.at(0).title, "Warped Passages");
  check_text("index: first id", index.at(0).id, "bk-1");
  check_text("index: first author", index.at(0).authors.at(0), "author-1");
  check_text("index: normalized title drops article", index.at(4).normalized_title,
             "annals of unsolved crime");
  check_text("index: normalized title lowercases", index.at(10).normalized_title,
             "feynman lectures on physics");
  check_text("index: normalized title keeps digits", index.at(8).normalized_title,
             "structure of scientific revolutions");

  el::catalog::CatalogEntry pre_normalized;
  pre_normalized.title = "Ignored Title";
  pre_normalized.normalized_title = "kept as given";
  index.add(std::move(pre_normalized));
  check_count("index: size after pre-normalized add", index.size(), 21);
  check_text("index: pre-normalized title preserved", index.at(20).normalized_title, "kept as given");

  el::catalog::CatalogEntry derived;
  derived.title = "  The   Hidden: Life of Trees ";
  index.add(std::move(derived));
  check_text("index: normalized title derived on add", index.at(21).normalized_title,
             "hidden life of trees");

  el::catalog::CatalogEntry supplied;
  supplied.title = "Ignored Title";
  supplied.normalized_title = "  The   Hidden: Life  ";
  index.add(std::move(supplied));
  check_count("index: size after supplied normalized add", index.size(), 23);
  check_text("index: supplied normalized title is renormalized", index.at(22).normalized_title,
             "hidden life");
  const auto supplied_match = index.query("The Hidden Life", 1, 1.0);
  check_count("index: renormalized entry is queryable", supplied_match.size(), 1);
  if (!supplied_match.empty()) {
    check_count("index: renormalized entry index", supplied_match.front().entry_index, 22);
  }
}

void test_index_out_of_range() {
  el::catalog::BibliographicIndex index;
  index.add(el::catalog::CatalogEntry{"bk-1", "Cosmos", {}, ""});
  check_text("index: at zero is valid", index.at(0).title, "Cosmos");
  bool threw = false;
  try {
    static_cast<void>(index.at(1));
  } catch (const std::out_of_range&) {
    threw = true;
  }
  check_true("index: at past end throws out_of_range", threw);

  bool empty_threw = false;
  el::catalog::BibliographicIndex empty;
  try {
    static_cast<void>(empty.at(0));
  } catch (const std::out_of_range&) {
    empty_threw = true;
  }
  check_true("index: at on empty throws out_of_range", empty_threw);
}

void test_index_ranks_ocr_queries() {
  const el::catalog::BibliographicIndex index = make_index();

  const auto warped = index.query("Warped Pasages", 5, 0.5);
  check_count("query: warped typos match count", warped.size(), 1);
  if (!warped.empty()) {
    check_text("query: warped typos top-1", title_of(index, warped.front().entry_index),
               "Warped Passages");
    check_count("query: warped typos entry index", warped.front().entry_index, 0);
    check_at_least("query: warped typos score", warped.front().score, 0.8);
    check_at_most("query: warped typos score ceiling", warped.front().score, 1.0);
  }

  const auto annals = index.query("Annals of Unsolvd Crime", 5, 0.5);
  check_count("query: annals typos match count", annals.size(), 1);
  if (!annals.empty()) {
    check_text("query: annals typos top-1", title_of(index, annals.front().entry_index),
               "The Annals of Unsolved Crime");
    check_count("query: annals typos entry index", annals.front().entry_index, 4);
    check_at_least("query: annals typos score", annals.front().score, 0.8);
  }

  const auto shortness = index.query("On the Shortnes of Life", 5, 0.5);
  check_count("query: shortness typos match count", shortness.size(), 1);
  if (!shortness.empty()) {
    check_text("query: shortness typos top-1", title_of(index, shortness.front().entry_index),
               "On the Shortness of Life");
    check_at_least("query: shortness typos score", shortness.front().score, 0.9);
  }

  const auto sick = index.query("why we get sik", 5, 0.5);
  check_count("query: sick typos match count", sick.size(), 1);
  if (!sick.empty()) {
    check_text("query: sick typos top-1", title_of(index, sick.front().entry_index),
               "Why We Get Sick");
  }

  const auto exact = index.query("Lolita", 5, 0.5);
  check_count("query: exact title match count", exact.size(), 1);
  if (!exact.empty()) {
    check_count("query: exact title entry index", exact.front().entry_index, 3);
    check_close("query: exact title score", exact.front().score, 1.0, 1e-12);
  }

  const auto article_free = index.query("Annals of Unsolved Crime", 5, 0.5);
  check_count("query: article-free match count", article_free.size(), 1);
  if (!article_free.empty()) {
    check_count("query: article-free entry index", article_free.front().entry_index, 4);
    check_close("query: article-free score", article_free.front().score, 1.0, 1e-12);
  }

  const auto normalized_input = index.query("  the  WAR of the worlds  ", 3, 0.0);
  for (const auto& match : normalized_input) {
    check_true("query: scores stay in range", match.score >= 0.0 && match.score <= 1.0);
  }
}

void test_index_rejects_unrelated_queries() {
  const el::catalog::BibliographicIndex index = make_index();
  check_true("query: quantum chromodynamics is empty",
             index.query("Quantum Chromodynamics", 5, 0.5).empty());
  check_true("query: advanced compiler design is empty",
             index.query("Advanced Compiler Design", 5, 0.5).empty());
  check_true("query: empty query is empty", index.query("", 5, 0.0).empty());
  check_true("query: punctuation query is empty", index.query("?!?!", 5, 0.0).empty());
  check_true("query: unrelated at min_score 0.9 is empty",
             index.query("Quantum Chromodynamics", 5, 0.9).empty());

  el::catalog::BibliographicIndex empty_index;
  check_true("query: empty index stays empty", empty_index.query("Lolita", 5, 0.0).empty());
}

void test_index_limits_and_ordering() {
  const el::catalog::BibliographicIndex index = make_index();

  check_true("query: top_k zero returns nothing", index.query("Lolita", 0, 0.0).empty());

  const auto top_one = index.query("Lolita", 1, 0.0);
  check_count("query: top_k one", top_one.size(), 1);

  const auto top_three = index.query("Lolita", 3, 0.0);
  check_count("query: top_k three", top_three.size(), 3);
  for (std::size_t i = 1; i < top_three.size(); ++i) {
    check_true("query: scores are non-increasing",
               top_three[i - 1].score >= top_three[i].score);
  }

  const auto everything = index.query("Lolita", 1000, 0.0);
  check_count("query: all entries scored", everything.size(), 20);
  for (std::size_t i = 1; i < everything.size(); ++i) {
    check_true("query: full ranking is non-increasing",
               everything[i - 1].score >= everything[i].score);
  }

  check_true("query: min_score above one returns nothing", index.query("Lolita", 5, 1.5).empty());
  const auto only_perfect = index.query("Lolita", 5, 1.0);
  check_count("query: min_score one keeps exact", only_perfect.size(), 1);

  const auto lowered = index.query("Annals of Unsolvd Crime", 5, 0.7);
  check_count("query: min_score filters weak candidates", lowered.size(), 1);
  const auto raised = index.query("Annals of Unsolvd Crime", 5, 0.95);
  check_true("query: min_score removes near matches", raised.empty());
}

void test_index_breaks_ties_by_entry_index() {
  el::catalog::BibliographicIndex index;
  index.add(el::catalog::CatalogEntry{"bk-a", "Lolita", {}, ""});
  index.add(el::catalog::CatalogEntry{"bk-b", "Cosmos", {}, ""});
  index.add(el::catalog::CatalogEntry{"bk-c", "Lolita", {}, ""});
  index.add(el::catalog::CatalogEntry{"bk-d", "The Lolita Reader", {}, ""});

  const auto matches = index.query("Lolita", 4, 0.0);
  check_count("tie: all four scored", matches.size(), 4);
  if (matches.size() == 4) {
    check_count("tie: smallest index first", matches[0].entry_index, 0);
    check_count("tie: duplicate second", matches[1].entry_index, 2);
    check_close("tie: equal scores", matches[0].score, matches[1].score, 1e-12);
    check_count("tie: longer title third", matches[2].entry_index, 3);
    check_count("tie: weakest title last", matches[3].entry_index, 1);
  }
}

void test_index_handles_degenerate_titles() {
  el::catalog::BibliographicIndex index;
  index.add(el::catalog::CatalogEntry{"bk-1", "!!! ???", {}, ""});
  index.add(el::catalog::CatalogEntry{"bk-2", "Cosmos", {}, ""});
  index.add(el::catalog::CatalogEntry{"bk-3", "A", {}, ""});
  check_text("degenerate: punctuation title normalizes to empty", index.at(0).normalized_title, "");
  check_text("degenerate: single article title is kept", index.at(2).normalized_title, "a");

  const auto filtered = index.query("Lolita", 5, 0.5);
  check_count("degenerate: weak titles filtered out", filtered.size(), 0);

  const auto unfiltered = index.query("Lolita", 5, 0.0);
  check_count("degenerate: all entries scored at zero threshold", unfiltered.size(), 3);
  if (unfiltered.size() == 3) {
    check_count("degenerate: empty title ranks last", unfiltered[2].entry_index, 0);
    check_close("degenerate: empty title scores zero", unfiltered[2].score, 0.0, 1e-12);
  }

  const auto single = index.query("a", 3, 0.0);
  check_count("degenerate: single letter query matches three", single.size(), 3);
  if (!single.empty()) {
    check_count("degenerate: single letter best entry", single.front().entry_index, 2);
    check_close("degenerate: single letter exact score", single.front().score, 1.0, 1e-12);
  }
}

void test_index_uses_postings_for_large_catalogs() {
  el::catalog::BibliographicIndex index;
  for (std::size_t i = 0; i < 150; ++i) {
    el::catalog::CatalogEntry filler;
    filler.id = "fill-" + std::to_string(i);
    filler.title = "Synthetic Ledger Entry " + std::to_string(i) + " Appendix";
    index.add(std::move(filler));
  }
  const std::size_t warped_index = index.size();
  index.add(el::catalog::CatalogEntry{"bk-w", "Warped Passages", {}, ""});
  for (std::size_t i = 150; i < 300; ++i) {
    el::catalog::CatalogEntry filler;
    filler.id = "fill-" + std::to_string(i);
    filler.title = "Synthetic Ledger Entry " + std::to_string(i) + " Appendix";
    index.add(std::move(filler));
  }
  check_count("large index: size", index.size(), 301);

  const auto typos = index.query("Warped Pasages", 5, 0.5);
  check_count("large index: typo match count", typos.size(), 1);
  if (!typos.empty()) {
    check_count("large index: typo entry index", typos.front().entry_index, warped_index);
    check_text("large index: typo top-1", title_of(index, typos.front().entry_index),
               "Warped Passages");
    check_at_least("large index: typo score", typos.front().score, 0.8);
  }

  const auto exact = index.query("Synthetic Ledger Entry 42 Appendix", 3, 0.99);
  check_count("large index: exact filler match count", exact.size(), 1);
  if (!exact.empty()) {
    check_count("large index: exact filler entry index", exact.front().entry_index, 42);
    check_close("large index: exact filler score", exact.front().score, 1.0, 1e-12);
  }

  const auto unrelated = index.query("Quantum Chromodynamics", 5, 0.5);
  check_true("large index: unrelated is empty", unrelated.empty());
}

}

el::catalog::BibliographicIndex build_sized_index(std::size_t target_size) {
  el::catalog::BibliographicIndex index;
  for (auto& entry : make_catalog()) {
    index.add(std::move(entry));
  }
  std::size_t filler = 0;
  while (index.size() < target_size) {
    el::catalog::CatalogEntry entry;
    entry.id = "fill-" + std::to_string(filler);
    entry.title = "Synthetic Ledger Entry " + std::to_string(filler) + " Appendix";
    index.add(std::move(entry));
    ++filler;
  }
  return index;
}

void test_postings_threshold_matches_full_scan() {
  const el::catalog::BibliographicIndex small = build_sized_index(128);
  const el::catalog::BibliographicIndex large = build_sized_index(129);
  check_count("threshold: full scan size", small.size(), 128);
  check_count("threshold: postings size", large.size(), 129);

  const std::vector<std::string> queries = {"Lolita",
                                            "Warped Pasages",
                                            "Annals of Unsolvd Crime",
                                            "The Selfish Gene",
                                            "On War",
                                            "Guns Germs and Steel",
                                            "Godel Escher Bach",
                                            "Silent Spring"};
  for (const std::string& query : queries) {
    const auto small_matches = small.query(query, 5, 0.5);
    const auto large_matches = large.query(query, 5, 0.5);
    check_count("threshold: count matches for " + quoted(query), large_matches.size(),
                small_matches.size());
    const std::size_t common = std::min(small_matches.size(), large_matches.size());
    for (std::size_t position = 0; position < common; ++position) {
      check_count("threshold: entry matches for " + quoted(query),
                  large_matches[position].entry_index, small_matches[position].entry_index);
      check_close("threshold: score matches for " + quoted(query), large_matches[position].score,
                  small_matches[position].score, 1e-12);
    }
  }

  const auto exact_small = small.query("Synthetic Ledger Entry 7 Appendix", 3, 0.99);
  const auto exact_large = large.query("Synthetic Ledger Entry 7 Appendix", 3, 0.99);
  check_count("threshold: exact small count", exact_small.size(), 1);
  check_count("threshold: exact large count", exact_large.size(), 1);
  if (!exact_small.empty() && !exact_large.empty()) {
    check_count("threshold: exact entry agrees", exact_large.front().entry_index,
                exact_small.front().entry_index);
  }
}

void test_postings_index_uses_renormalized_titles() {
  el::catalog::BibliographicIndex index;
  for (std::size_t filler = 0; filler < 200; ++filler) {
    el::catalog::CatalogEntry entry;
    entry.id = "fill-" + std::to_string(filler);
    entry.title = "Synthetic Ledger Entry " + std::to_string(filler) + " Appendix";
    index.add(std::move(entry));
  }
  el::catalog::CatalogEntry supplied;
  supplied.id = "bk-supplied";
  supplied.title = "Ignored Title";
  supplied.normalized_title = "  The   Hidden: Life  ";
  index.add(std::move(supplied));
  check_text("postings: supplied title is renormalized", index.at(200).normalized_title,
             "hidden life");

  const auto exact = index.query("The Hidden Life", 3, 1.0);
  check_count("postings: renormalized override is found", exact.size(), 1);
  if (!exact.empty()) {
    check_count("postings: renormalized override index", exact.front().entry_index, 200);
    check_close("postings: renormalized override score", exact.front().score, 1.0, 1e-12);
  }
}

void test_large_index_common_trigram_query() {
  el::catalog::BibliographicIndex index;
  for (std::size_t i = 0; i < 2000; ++i) {
    el::catalog::CatalogEntry entry;
    entry.id = "bulk-" + std::to_string(i);
    entry.title = "The Book of the Dead Volume " + std::to_string(i);
    index.add(std::move(entry));
  }
  check_count("bulk: size", index.size(), 2000);

  const auto start = std::chrono::steady_clock::now();
  const auto common = index.query("The Book of the Dead", 5, 0.5);
  const long long elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                                std::chrono::steady_clock::now() - start)
                                .count();
  check_count("bulk: common trigram match count", common.size(), 5);
  check_true("bulk: common trigram query is fast", elapsed < 500);
  check_at_least("bulk: common trigram top score", common.empty() ? 0.0 : common.front().score, 0.6);

  const auto capped = index.query("The Book of the Dead", 4000, 0.0);
  check_count("bulk: candidate scan is capped", capped.size(), 200);

  const auto exact = index.query("The Book of the Dead Volume 1999", 5, 0.5);
  check_count("bulk: exact tail query count", exact.size(), 5);
  if (!exact.empty()) {
    check_count("bulk: exact tail entry index", exact.front().entry_index, 1999);
    check_close("bulk: exact tail score", exact.front().score, 1.0, 1e-12);
  }

  const auto middle = index.query("The Book of the Dead Volume 42", 5, 0.5);
  if (!middle.empty()) {
    check_count("bulk: exact middle entry index", middle.front().entry_index, 42);
    check_close("bulk: exact middle score", middle.front().score, 1.0, 1e-12);
  }

  const auto unrelated = index.query("Quantum Chromodynamics", 5, 0.5);
  check_true("bulk: unrelated query is empty", unrelated.empty());
}

int main() {
  test_normalize_articles_and_punctuation();
  test_normalize_accent_folding();
  test_normalize_edge_cases();
  test_levenshtein_known_pairs();
  test_levenshtein_invariants();
  test_trigram_similarity_ranges();
  test_index_accessors();
  test_index_out_of_range();
  test_index_ranks_ocr_queries();
  test_index_rejects_unrelated_queries();
  test_index_limits_and_ordering();
  test_index_breaks_ties_by_entry_index();
  test_index_handles_degenerate_titles();
  test_index_uses_postings_for_large_catalogs();
  test_postings_threshold_matches_full_scan();
  test_postings_index_uses_renormalized_titles();
  test_large_index_common_trigram_query();

  std::cout << "test_fuzzy: " << g_checks << " checks, " << g_failures << " failures\n";
  return g_failures == 0 ? 0 : 1;
}
