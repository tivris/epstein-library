#include "epstein_library/vision.hpp"

#include <iostream>

namespace el::vision {

int run_triage(const TriageOptions& opts) {
  std::cout << "[vision] triage stub: input=" << opts.input_dir
            << " output=" << opts.output_path
            << " min_sharpness=" << opts.min_sharpness << "\n";
  return 0;
}

}  // namespace el::vision
