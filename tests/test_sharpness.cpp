#include "epstein_library/sharpness.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using el::vision::SharpnessMetrics;
using el::vision::SpineGateConfig;
using GrayImage = std::vector<std::uint8_t>;

constexpr int kSpineWidth = 40;
constexpr int kSpineHeight = 100;

std::string describe(double value) {
  char buffer[32] = {};
  std::snprintf(buffer, sizeof(buffer), "%.10g", value);
  return buffer;
}

struct Report {
  int checks = 0;
  int failures = 0;

  void check(bool holds, const std::string& claim) {
    ++checks;
    if (holds) {
      return;
    }
    ++failures;
    std::printf("  FAIL %s\n", claim.c_str());
  }

  void close(double actual, double expected, double tolerance, const std::string& claim) {
    check(std::abs(actual - expected) <= tolerance,
          claim + ": expected " + describe(expected) + ", measured " + describe(actual));
  }

  void above(double actual, double bound, const std::string& claim) {
    check(actual >= bound, claim + ": expected at least " + describe(bound) + ", measured " + describe(actual));
  }

  void below(double actual, double bound, const std::string& claim) {
    check(actual < bound, claim + ": expected below " + describe(bound) + ", measured " + describe(actual));
  }
};

std::size_t index_of(int width, int x, int y) {
  return static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x);
}

GrayImage filled(int width, int height, std::uint8_t level) {
  return GrayImage(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), level);
}

GrayImage ink_stripes(int width, int height, int stroke) {
  GrayImage image = filled(width, height, 255);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      if ((x / stroke) % 2 == 1) {
        image[index_of(width, x, y)] = 0;
      }
    }
  }
  return image;
}

GrayImage vertical_step(int width, int height, int first_bright_column) {
  GrayImage image = filled(width, height, 0);
  for (int y = 0; y < height; ++y) {
    for (int x = first_bright_column; x < width; ++x) {
      image[index_of(width, x, y)] = 255;
    }
  }
  return image;
}

GrayImage horizontal_step(int width, int height, int first_bright_row) {
  GrayImage image = filled(width, height, 0);
  for (int y = first_bright_row; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      image[index_of(width, x, y)] = 255;
    }
  }
  return image;
}

GrayImage box_blur(const GrayImage& source, int width, int height) {
  GrayImage blurred(source.size(), 0);
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      int total = 0;
      for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
          const int source_x = std::clamp(x + dx, 0, width - 1);
          const int source_y = std::clamp(y + dy, 0, height - 1);
          total += source[index_of(width, source_x, source_y)];
        }
      }
      blurred[index_of(width, x, y)] = static_cast<std::uint8_t>((total + 4) / 9);
    }
  }
  return blurred;
}

void null_pointer_reports_zero_energy(Report& report) {
  const SharpnessMetrics metrics = el::vision::compute_sharpness(nullptr, kSpineWidth, kSpineHeight);
  report.check(metrics.width == kSpineWidth && metrics.height == kSpineHeight,
               "null pointer echoes requested dimensions");
  report.close(metrics.laplacian_variance, 0.0, 0.0, "null pointer laplacian variance");
  report.close(metrics.tenengrad_mean, 0.0, 0.0, "null pointer tenengrad mean");
  report.check(!el::vision::passes_spine_gate(metrics, SpineGateConfig{}),
               "null pointer fails the default spine gate");
}

void images_smaller_than_three_pixels_on_an_axis_are_never_measured(Report& report) {
  const struct {
    int width;
    int height;
  } sizes[] = {{2, 100}, {100, 2}, {2, 2}, {1, 1}, {0, 0}, {3, 2}, {2, 3}};
  for (const auto& size : sizes) {
    const GrayImage image = ink_stripes(std::max(size.width, 1), std::max(size.height, 1), 1);
    const std::string label = std::to_string(size.width) + "x" + std::to_string(size.height);
    const SharpnessMetrics metrics = el::vision::compute_sharpness(image.data(), size.width, size.height);
    report.check(metrics.width == size.width && metrics.height == size.height,
                 label + " echoes requested dimensions");
    report.close(metrics.laplacian_variance, 0.0, 0.0, label + " laplacian variance");
    report.close(metrics.tenengrad_mean, 0.0, 0.0, label + " tenengrad mean");
    report.check(!el::vision::passes_spine_gate(metrics, SpineGateConfig{}),
                 label + " fails the default spine gate");
  }
}

void uniform_gray_field_has_no_sharpness(Report& report) {
  const GrayImage flat = filled(kSpineWidth, kSpineHeight, 128);
  const SharpnessMetrics metrics = el::vision::compute_sharpness(flat.data(), kSpineWidth, kSpineHeight);
  report.check(metrics.width == kSpineWidth && metrics.height == kSpineHeight,
               "uniform field echoes dimensions");
  report.close(metrics.laplacian_variance, 0.0, 0.0, "uniform field laplacian variance");
  report.close(metrics.tenengrad_mean, 0.0, 0.0, "uniform field tenengrad mean");
  report.check(!el::vision::passes_spine_gate(metrics, SpineGateConfig{}),
               "uniform field fails the default spine gate");
}

void step_edge_matches_hand_computed_kernels(Report& report) {
  const GrayImage vertical = vertical_step(6, 5, 2);
  const SharpnessMetrics vertical_metrics = el::vision::compute_sharpness(vertical.data(), 6, 5);
  report.close(vertical_metrics.laplacian_variance, 32512.5, 1e-9, "vertical step laplacian variance");
  report.close(vertical_metrics.tenengrad_mean, 520200.0, 1e-9, "vertical step tenengrad mean");

  const GrayImage horizontal = horizontal_step(5, 6, 2);
  const SharpnessMetrics horizontal_metrics = el::vision::compute_sharpness(horizontal.data(), 5, 6);
  report.close(horizontal_metrics.laplacian_variance, 32512.5, 1e-9, "horizontal step laplacian variance");
  report.close(horizontal_metrics.tenengrad_mean, 520200.0, 1e-9, "horizontal step tenengrad mean");
}

void single_interior_pixel_reports_zero_variance(Report& report) {
  GrayImage image = filled(3, 3, 0);
  image[index_of(3, 1, 1)] = 255;
  image[index_of(3, 2, 1)] = 255;
  const SharpnessMetrics metrics = el::vision::compute_sharpness(image.data(), 3, 3);
  report.close(metrics.laplacian_variance, 0.0, 0.0, "3x3 edge laplacian variance");
  report.close(metrics.tenengrad_mean, 260100.0, 1e-9, "3x3 edge tenengrad mean");
  report.check(!el::vision::passes_spine_gate(metrics, SpineGateConfig{}), "3x3 edge fails the default spine gate");
}

void sharp_text_like_stripes_pass_the_default_spine_gate(Report& report) {
  const SpineGateConfig defaults{};
  const GrayImage sharp = ink_stripes(kSpineWidth, kSpineHeight, 3);
  const SharpnessMetrics metrics = el::vision::compute_sharpness(sharp.data(), kSpineWidth, kSpineHeight);
  report.check(metrics.width == kSpineWidth && metrics.height == kSpineHeight, "sharp stripes echo dimensions");
  report.above(metrics.laplacian_variance, defaults.min_laplacian_variance,
               "sharp stripes clear the default laplacian floor");
  report.above(metrics.tenengrad_mean, defaults.min_tenengrad_mean, "sharp stripes clear the default tenengrad floor");
  report.check(el::vision::passes_spine_gate(metrics, defaults), "sharp 40x100 stripes pass the default spine gate");
}

void box_blurring_lowers_both_metrics_at_every_pass(Report& report) {
  const SpineGateConfig defaults{};
  const GrayImage sharp = ink_stripes(kSpineWidth, kSpineHeight, 3);
  const SharpnessMetrics sharp_metrics = el::vision::compute_sharpness(sharp.data(), kSpineWidth, kSpineHeight);
  report.above(sharp_metrics.laplacian_variance, defaults.min_laplacian_variance,
               "sharp stripes clear the default laplacian floor");
  report.above(sharp_metrics.tenengrad_mean, defaults.min_tenengrad_mean,
               "sharp stripes clear the default tenengrad floor");

  double previous_laplacian = sharp_metrics.laplacian_variance;
  double previous_tenengrad = sharp_metrics.tenengrad_mean;
  GrayImage blurred = sharp;
  for (int pass = 1; pass <= 3; ++pass) {
    blurred = box_blur(blurred, kSpineWidth, kSpineHeight);
    const SharpnessMetrics metrics = el::vision::compute_sharpness(blurred.data(), kSpineWidth, kSpineHeight);
    const std::string label = "blur pass " + std::to_string(pass);
    report.below(metrics.laplacian_variance, previous_laplacian, label + " lowers laplacian variance");
    report.below(metrics.tenengrad_mean, previous_tenengrad, label + " lowers tenengrad mean");
    previous_laplacian = metrics.laplacian_variance;
    previous_tenengrad = metrics.tenengrad_mean;
  }
}

void twelve_pixel_spine_is_refused_however_sharp(Report& report) {
  constexpr int kNarrowWidth = 12;
  const SpineGateConfig defaults{};
  const GrayImage sharp = ink_stripes(kNarrowWidth, kSpineHeight, 3);
  const SharpnessMetrics metrics = el::vision::compute_sharpness(sharp.data(), kNarrowWidth, kSpineHeight);
  report.check(metrics.width == kNarrowWidth && metrics.height == kSpineHeight, "narrow spine echoes dimensions");
  report.above(metrics.laplacian_variance, defaults.min_laplacian_variance,
               "narrow spine still measures sharp laplacian variance");
  report.above(metrics.tenengrad_mean, defaults.min_tenengrad_mean,
               "narrow spine still measures sharp tenengrad mean");
  report.check(!el::vision::passes_spine_gate(metrics, defaults), "12x100 sharp spine fails the default gate on width");

  SpineGateConfig narrowed = defaults;
  narrowed.min_width_px = kNarrowWidth;
  report.check(el::vision::passes_spine_gate(metrics, narrowed),
               "12x100 sharp spine passes once the width floor drops to 12");
}

void short_spine_is_refused_however_sharp(Report& report) {
  constexpr int kShortHeight = 50;
  const SpineGateConfig defaults{};
  const GrayImage sharp = ink_stripes(kSpineWidth, kShortHeight, 3);
  const SharpnessMetrics metrics = el::vision::compute_sharpness(sharp.data(), kSpineWidth, kShortHeight);
  report.check(metrics.width == kSpineWidth && metrics.height == kShortHeight, "short spine echoes dimensions");
  report.above(metrics.laplacian_variance, defaults.min_laplacian_variance,
               "short spine still measures sharp laplacian variance");
  report.above(metrics.tenengrad_mean, defaults.min_tenengrad_mean, "short spine still measures sharp tenengrad mean");
  report.check(!el::vision::passes_spine_gate(metrics, defaults), "40x50 sharp spine fails the default gate on height");

  SpineGateConfig shortened = defaults;
  shortened.min_height_px = kShortHeight;
  report.check(el::vision::passes_spine_gate(metrics, shortened),
               "40x50 sharp spine passes once the height floor drops to 50");
}

void gate_accepts_exact_thresholds_and_refuses_one_step_below(Report& report) {
  const SpineGateConfig defaults{};
  const SharpnessMetrics at_threshold{defaults.min_width_px, defaults.min_height_px,
                                      defaults.min_laplacian_variance, defaults.min_tenengrad_mean};
  report.check(el::vision::passes_spine_gate(at_threshold, defaults),
               "metrics exactly on every default threshold pass");
  report.check(!el::vision::passes_spine_gate({defaults.min_width_px - 1, defaults.min_height_px,
                                               defaults.min_laplacian_variance, defaults.min_tenengrad_mean},
                                              defaults),
               "one pixel under the default width floor fails");
  report.check(!el::vision::passes_spine_gate({defaults.min_width_px, defaults.min_height_px - 1,
                                               defaults.min_laplacian_variance, defaults.min_tenengrad_mean},
                                              defaults),
               "one pixel under the default height floor fails");
  report.check(!el::vision::passes_spine_gate({defaults.min_width_px, defaults.min_height_px,
                                               defaults.min_laplacian_variance - 0.001,
                                               defaults.min_tenengrad_mean},
                                              defaults),
               "laplacian variance just under the floor fails");
  report.check(!el::vision::passes_spine_gate({defaults.min_width_px, defaults.min_height_px,
                                               defaults.min_laplacian_variance,
                                               defaults.min_tenengrad_mean - 0.001},
                                              defaults),
               "tenengrad mean just under the floor fails");
  report.check(el::vision::passes_spine_gate({400, 800, 1000000.0, 1000000.0}, defaults),
               "a large sharp metrics record passes the default gate");
}

void a_strict_config_refuses_a_sharp_default_sized_spine(Report& report) {
  const GrayImage sharp = ink_stripes(kSpineWidth, kSpineHeight, 3);
  const SharpnessMetrics metrics = el::vision::compute_sharpness(sharp.data(), kSpineWidth, kSpineHeight);
  SpineGateConfig strict{};
  strict.min_laplacian_variance = metrics.laplacian_variance + 1.0;
  report.check(!el::vision::passes_spine_gate(metrics, strict), "a raised laplacian floor refuses an otherwise sharp spine");
  strict = SpineGateConfig{};
  strict.min_tenengrad_mean = metrics.tenengrad_mean + 1.0;
  report.check(!el::vision::passes_spine_gate(metrics, strict), "a raised tenengrad floor refuses an otherwise sharp spine");
  strict = SpineGateConfig{};
  strict.min_width_px = kSpineWidth + 1;
  report.check(!el::vision::passes_spine_gate(metrics, strict), "a raised width floor refuses an otherwise sharp spine");
}

void padded_row_stride_matches_the_dense_measurement(Report& report) {
  constexpr int kWidth = 6;
  constexpr int kHeight = 5;
  constexpr std::size_t kStride = 11;
  const GrayImage dense = vertical_step(kWidth, kHeight, 2);
  GrayImage padded(kStride * static_cast<std::size_t>(kHeight), 17);
  for (int y = 0; y < kHeight; ++y) {
    for (int x = 0; x < kWidth; ++x) {
      padded[static_cast<std::size_t>(y) * kStride + static_cast<std::size_t>(x)] = dense[index_of(kWidth, x, y)];
    }
  }

  const SharpnessMetrics dense_metrics =
      el::vision::compute_sharpness(dense.data(), kWidth, kHeight, static_cast<std::size_t>(kWidth));
  const SharpnessMetrics padded_metrics = el::vision::compute_sharpness(padded.data(), kWidth, kHeight, kStride);
  report.check(padded_metrics.width == kWidth && padded_metrics.height == kHeight,
               "padded stride echoes requested dimensions");
  report.close(padded_metrics.laplacian_variance, dense_metrics.laplacian_variance, 0.0,
               "padded stride laplacian variance matches the dense measurement");
  report.close(padded_metrics.tenengrad_mean, dense_metrics.tenengrad_mean, 0.0,
               "padded stride tenengrad mean matches the dense measurement");

  const SharpnessMetrics narrow_stride =
      el::vision::compute_sharpness(dense.data(), kWidth, kHeight, static_cast<std::size_t>(kWidth) - 1);
  report.check(narrow_stride.width == kWidth && narrow_stride.height == kHeight,
               "narrow stride echoes requested dimensions");
  report.close(narrow_stride.laplacian_variance, 0.0, 0.0, "narrow stride reports zero laplacian variance");
  report.close(narrow_stride.tenengrad_mean, 0.0, 0.0, "narrow stride reports zero tenengrad mean");
  report.check(!el::vision::passes_spine_gate(narrow_stride, SpineGateConfig{}),
               "narrow stride fails the default spine gate");
}

void four_by_four_field_reports_an_exact_variance(Report& report) {
  GrayImage image = filled(4, 4, 0);
  image[index_of(4, 2, 1)] = 255;
  image[index_of(4, 1, 2)] = 255;
  const SharpnessMetrics metrics = el::vision::compute_sharpness(image.data(), 4, 4);
  report.check(metrics.width == 4 && metrics.height == 4, "4x4 field echoes dimensions");
  report.close(metrics.laplacian_variance, 585225.0, 1e-9, "4x4 hand computed laplacian variance");
  report.above(metrics.tenengrad_mean, 0.0, "4x4 hand computed tenengrad mean is non-zero");
}

void blurring_flips_the_default_spine_gate(Report& report) {
  const SpineGateConfig defaults{};
  const GrayImage sharp = ink_stripes(kSpineWidth, kSpineHeight, 3);
  const SharpnessMetrics sharp_metrics = el::vision::compute_sharpness(sharp.data(), kSpineWidth, kSpineHeight);
  report.check(el::vision::passes_spine_gate(sharp_metrics, defaults),
               "sharp stripes start inside the default spine gate");

  GrayImage blurred = sharp;
  bool fell_outside = false;
  for (int pass = 1; pass <= 8 && !fell_outside; ++pass) {
    blurred = box_blur(blurred, kSpineWidth, kSpineHeight);
    const SharpnessMetrics metrics = el::vision::compute_sharpness(blurred.data(), kSpineWidth, kSpineHeight);
    fell_outside = !el::vision::passes_spine_gate(metrics, defaults);
  }
  report.check(fell_outside, "repeated box blurring pushes the same image outside the default spine gate");
}

struct Case {
  const char* name;
  void (*body)(Report&);
};

constexpr Case kCases[] = {
    {"null pointer reports zero energy", null_pointer_reports_zero_energy},
    {"images smaller than 3x3 on an axis are never measured", images_smaller_than_three_pixels_on_an_axis_are_never_measured},
    {"uniform gray field has no sharpness", uniform_gray_field_has_no_sharpness},
    {"step edge matches hand computed laplacian and sobel kernels", step_edge_matches_hand_computed_kernels},
    {"single interior pixel reports zero variance", single_interior_pixel_reports_zero_variance},
    {"sharp text-like stripes pass the default spine gate", sharp_text_like_stripes_pass_the_default_spine_gate},
    {"box blurring lowers both metrics at every pass", box_blurring_lowers_both_metrics_at_every_pass},
    {"12px spine is refused however sharp", twelve_pixel_spine_is_refused_however_sharp},
    {"short spine is refused however sharp", short_spine_is_refused_however_sharp},
    {"gate accepts exact thresholds and refuses one step below", gate_accepts_exact_thresholds_and_refuses_one_step_below},
    {"a strict config refuses a sharp default sized spine", a_strict_config_refuses_a_sharp_default_sized_spine},
    {"padded row stride matches the dense measurement", padded_row_stride_matches_the_dense_measurement},
    {"4x4 field reports an exact variance", four_by_four_field_reports_an_exact_variance},
    {"blurring flips the default spine gate", blurring_flips_the_default_spine_gate},
};

}

int main() {
  Report report;
  for (const Case& test_case : kCases) {
    const int failures_before = report.failures;
    test_case.body(report);
    std::printf("[%s] %s\n", report.failures == failures_before ? " ok " : "FAIL", test_case.name);
  }
  std::printf("\n%d checks, %d failed\n", report.checks, report.failures);
  return report.failures == 0 ? 0 : 1;
}
