#pragma once

#include <cstddef>
#include <cstdint>

namespace el::vision {

struct SharpnessMetrics {
  int width = 0;
  int height = 0;
  double laplacian_variance = 0.0;
  double tenengrad_mean = 0.0;
};

struct SpineGateConfig {
  int min_width_px = 24;
  int min_height_px = 64;
  double min_laplacian_variance = 60.0;
  double min_tenengrad_mean = 200.0;
};

SharpnessMetrics compute_sharpness(const std::uint8_t* gray, int width, int height, std::size_t row_stride_px = 0);
bool passes_spine_gate(const SharpnessMetrics& metrics, const SpineGateConfig& config);

}
