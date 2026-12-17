// Copyright (c) 2026 Ssnrgz. MIT License.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace yolo_detection
{

/// One detected object, expressed in the pixel coordinates of the ORIGINAL image.
struct Detection
{
  cv::Rect2f box;   ///< top-left x/y, width, height (pixels, original image)
  float score{0.F}; ///< class confidence in [0, 1]
  int class_id{-1}; ///< index into the label list
};

/// Geometry needed to map network-space coordinates back to the original image.
struct LetterboxInfo
{
  float scale{1.F};          ///< original -> network scale factor (same for x and y)
  float pad_x{0.F};          ///< left padding in network pixels
  float pad_y{0.F};          ///< top padding in network pixels
  cv::Size original_size{};  ///< size of the image before letterboxing
  cv::Size network_size{};   ///< network input size (width, height)
};

/// Raw model output. YOLO11 detect heads produce [1, 4 + num_classes, num_anchors]
/// (or the transposed [1, num_anchors, 4 + num_classes]); the decoder handles both.
struct TensorView
{
  const float * data{nullptr};
  std::vector<std::int64_t> shape;
};

struct PostprocessConfig
{
  float score_threshold{0.5F};
  float iou_threshold{0.45F};
  std::size_t max_detections{100};
  bool class_agnostic_nms{false};
  /// Number of classes the model is expected to predict (0 = unknown). Used to
  /// tell [4+C, N] from [N, 4+C] unambiguously instead of guessing by size.
  int num_classes{0};
};

}  // namespace yolo_detection
