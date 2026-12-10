#include "epstein_library/sharpness.hpp"

#include <cstddef>
#include <cstdint>
#include <span>

namespace el::vision {
namespace {

constexpr int kSmallestMeasurableExtent = 3;

struct GrayView {
  std::span<const std::uint8_t> pixels;
  int width = 0;
  int height = 0;
  std::size_t stride = 0;

  int at(int x, int y) const {
    const std::size_t index = static_cast<std::size_t>(y) * stride + static_cast<std::size_t>(x);
    return static_cast<int>(pixels[index]);
  }

  std::size_t interior_count() const {
    return static_cast<std::size_t>(width - 2) * static_cast<std::size_t>(height - 2);
  }
};

bool measurable(int width, int height) {
  return width >= kSmallestMeasurableExtent && height >= kSmallestMeasurableExtent;
}

int laplacian_at(const GrayView& view, int x, int y) {
  const int neighbours = view.at(x - 1, y) + view.at(x + 1, y) + view.at(x, y - 1) + view.at(x, y + 1);
  return neighbours - 4 * view.at(x, y);
}

int tenengrad_at(const GrayView& view, int x, int y) {
  const int gradient_x = (view.at(x + 1, y - 1) + 2 * view.at(x + 1, y) + view.at(x + 1, y + 1)) -
                         (view.at(x - 1, y - 1) + 2 * view.at(x - 1, y) + view.at(x - 1, y + 1));
  const int gradient_y = (view.at(x - 1, y + 1) + 2 * view.at(x, y + 1) + view.at(x + 1, y + 1)) -
                         (view.at(x - 1, y - 1) + 2 * view.at(x, y - 1) + view.at(x + 1, y - 1));
  return gradient_x * gradient_x + gradient_y * gradient_y;
}

double laplacian_variance(const GrayView& view) {
  double total = 0.0;
  double total_squares = 0.0;
  for (int y = 1; y < view.height - 1; ++y) {
    for (int x = 1; x < view.width - 1; ++x) {
      const double value = static_cast<double>(laplacian_at(view, x, y));
      total += value;
      total_squares += value * value;
    }
  }
  const double count = static_cast<double>(view.interior_count());
  const double mean = total / count;
  const double variance = total_squares / count - mean * mean;
  return variance > 0.0 ? variance : 0.0;
}

double tenengrad_mean(const GrayView& view) {
  double total = 0.0;
  for (int y = 1; y < view.height - 1; ++y) {
    for (int x = 1; x < view.width - 1; ++x) {
      total += static_cast<double>(tenengrad_at(view, x, y));
    }
  }
  return total / static_cast<double>(view.interior_count());
}

}

SharpnessMetrics compute_sharpness(const std::uint8_t* gray, int width, int height, std::size_t row_stride_px) {
  if (gray == nullptr || !measurable(width, height)) {
    return {width, height, 0.0, 0.0};
  }
  const std::size_t stride = row_stride_px == 0 ? static_cast<std::size_t>(width) : row_stride_px;
  if (stride < static_cast<std::size_t>(width)) {
    return {width, height, 0.0, 0.0};
  }
  const GrayView view{std::span<const std::uint8_t>(gray, stride * static_cast<std::size_t>(height)), width, height,
                      stride};
  return {width, height, laplacian_variance(view), tenengrad_mean(view)};
}

bool passes_spine_gate(const SharpnessMetrics& metrics, const SpineGateConfig& config) {
  return metrics.width >= config.min_width_px && metrics.height >= config.min_height_px &&
         metrics.laplacian_variance >= config.min_laplacian_variance &&
         metrics.tenengrad_mean >= config.min_tenengrad_mean;
}

}
