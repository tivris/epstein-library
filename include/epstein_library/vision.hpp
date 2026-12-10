#pragma once

#include <filesystem>

namespace el::vision {

struct TriageOptions {
  std::filesystem::path input_dir;
  std::filesystem::path output_path;
  double min_sharpness = 60.0;
};

int run_triage(const TriageOptions& opts);

}
