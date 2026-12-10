cmake_minimum_required(VERSION 3.20)
project(epstein_library VERSION 0.2.0 LANGUAGES C CXX)

set(CMAKE_C_STANDARD 17)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

find_package(PkgConfig REQUIRED)
find_package(CURL REQUIRED)
find_package(nlohmann_json REQUIRED)
find_package(simdjson REQUIRED)
pkg_check_modules(RE2 REQUIRED IMPORTED_TARGET re2)

find_path(DUCKDB_INCLUDE_DIR duckdb.hpp HINTS /opt/homebrew/include /usr/local/include)
find_library(DUCKDB_LIBRARY duckdb HINTS /opt/homebrew/lib /usr/local/lib)
if(NOT DUCKDB_INCLUDE_DIR OR NOT DUCKDB_LIBRARY)
  message(FATAL_ERROR "DuckDB library/headers not found")
endif()

add_library(el_warnings INTERFACE)
target_compile_options(el_warnings INTERFACE
  $<$<CXX_COMPILER_ID:Clang,AppleClang,GNU>:-Wall -Wextra -Wpedantic>
)

add_library(el_common STATIC
  src/common/isbn.cpp
  src/common/jsonl.cpp
)
target_include_directories(el_common PUBLIC include)
target_link_libraries(el_common PUBLIC nlohmann_json::nlohmann_json simdjson::simdjson)
target_link_libraries(el_common PRIVATE el_warnings)

add_library(el_text STATIC
  src/text/heuristics.cpp
  src/text/scanner.cpp
)
target_include_directories(el_text PUBLIC include ${DUCKDB_INCLUDE_DIR})
target_link_libraries(el_text PUBLIC el_common PkgConfig::RE2 ${DUCKDB_LIBRARY})
target_link_libraries(el_text PRIVATE el_warnings)

add_library(el_vision STATIC
  src/vision/sharpness.cpp
  src/vision/triage.cpp
)
target_include_directories(el_vision PUBLIC include)
target_link_libraries(el_vision PUBLIC el_common)
target_link_libraries(el_vision PRIVATE el_warnings)

add_library(el_catalog STATIC
  src/catalog/fuzzy.cpp
  src/catalog/openlibrary.cpp
  src/catalog/reconcile.cpp
)
target_include_directories(el_catalog PUBLIC include)
target_link_libraries(el_catalog PUBLIC el_common CURL::libcurl)
target_link_libraries(el_catalog PRIVATE el_warnings)

add_executable(epstein-library
  src/main.cpp
)
target_link_libraries(epstein-library PRIVATE
  el_text
  el_vision
  el_catalog
  el_warnings
)

enable_testing()

function(el_add_test target_name src_file link_lib)
  add_executable(${target_name} ${src_file})
  target_link_libraries(${target_name} PRIVATE ${link_lib} el_warnings)
  add_test(NAME ${target_name} COMMAND ${target_name})
endfunction()

el_add_test(test_isbn tests/test_isbn.cpp el_common)
el_add_test(test_jsonl tests/test_jsonl.cpp el_common)
el_add_test(test_heuristics tests/test_heuristics.cpp el_text)
el_add_test(test_scanner tests/test_scanner.cpp el_text)
el_add_test(test_sharpness tests/test_sharpness.cpp el_vision)
el_add_test(test_fuzzy tests/test_fuzzy.cpp el_catalog)
el_add_test(test_openlibrary tests/test_openlibrary.cpp el_catalog)
el_add_test(test_reconcile tests/test_reconcile.cpp el_catalog)
