// Copyright (c) 2026 Ssnrgz. MIT License.
//
// Pure, ROS-independent pre/post-processing for YOLO11 detection models.
// Everything here is deterministic and unit-tested (see test/).
#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "yolo_detection/types.hpp"

namespace yolo_detection
{

/// Resize `image` into `network_size` keeping the aspect ratio and padding the rest
/// with gray (114), exactly as the model was trained. Returns the padded image and
/// fills `info` with what is needed to undo the transform.
cv::Mat letterbox(const cv::Mat & image, const cv::Size & network_size, LetterboxInfo & info);

/// Turn a letterboxed BGR uint8 image into a 1x3xHxW float32 RGB blob in [0, 1].
cv::Mat toBlob(const cv::Mat & letterboxed_bgr);

/// Shape of a YOLO11 detect-head output after squeezing the batch dimension.
struct OutputLayout
{
  bool channels_first{true};  ///< [4+C, N] (true) or [N, 4+C] (false)
  int num_classes{0};
  int num_anchors{0};
};

/// Inspect an output tensor. With `expected_classes` > 0 the axis of size
/// 4 + expected_classes is the channel axis (throws std::invalid_argument when no
/// axis matches); with 0 the smaller axis is assumed to be the channel axis.
OutputLayout describeOutput(const TensorView & output, int expected_classes = 0);

/// Decode raw head output into candidate boxes (network coordinates, before NMS).
/// Accepts [1, 4+C, N] and [1, N, 4+C]; throws std::invalid_argument otherwise.
std::vector<Detection> decode(
  const TensorView & output, float score_threshold, int expected_classes = 0);

/// Intersection over union of two boxes; 0 when either box is empty.
float iou(const cv::Rect2f & a, const cv::Rect2f & b);

/// Greedy non-maximum suppression. Per class by default, across classes when
/// `class_agnostic` is true. Output is sorted by descending score.
std::vector<Detection> nonMaximumSuppression(
  std::vector<Detection> candidates, float iou_threshold, std::size_t max_detections,
  bool class_agnostic);

/// Map boxes from network (letterboxed) space back to the original image and clip.
/// Boxes that end up with zero area are dropped.
std::vector<Detection> unletterbox(const std::vector<Detection> & detections, const LetterboxInfo & info);

/// decode -> NMS -> unletterbox in one call.
std::vector<Detection> postprocess(
  const TensorView & output, const LetterboxInfo & info, const PostprocessConfig & config);

}  // namespace yolo_detection
