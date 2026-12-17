// Copyright (c) 2026 Ssnrgz. MIT License.
#include "yolo_detection/processing.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>

#include <opencv2/imgproc.hpp>

namespace yolo_detection
{

namespace
{
constexpr int kBoxChannels = 4;     // cx, cy, w, h
const cv::Scalar kPadColor(114, 114, 114);
}  // namespace

cv::Mat letterbox(const cv::Mat & image, const cv::Size & network_size, LetterboxInfo & info)
{
  if (image.empty()) {
    throw std::invalid_argument("letterbox: empty image");
  }
  if (network_size.width <= 0 || network_size.height <= 0) {
    throw std::invalid_argument("letterbox: network size must be positive");
  }

  const float scale = std::min(
    static_cast<float>(network_size.width) / static_cast<float>(image.cols),
    static_cast<float>(network_size.height) / static_cast<float>(image.rows));

  const int resized_w = std::max(1, static_cast<int>(std::lround(image.cols * scale)));
  const int resized_h = std::max(1, static_cast<int>(std::lround(image.rows * scale)));
  const int pad_w = network_size.width - resized_w;
  const int pad_h = network_size.height - resized_h;
  const int left = pad_w / 2;
  const int top = pad_h / 2;

  cv::Mat resized;
  if (resized_w == image.cols && resized_h == image.rows) {
    resized = image;
  } else {
    cv::resize(image, resized, cv::Size(resized_w, resized_h), 0, 0, cv::INTER_LINEAR);
  }

  cv::Mat out;
  cv::copyMakeBorder(
    resized, out, top, pad_h - top, left, pad_w - left, cv::BORDER_CONSTANT, kPadColor);

  info.scale = scale;
  info.pad_x = static_cast<float>(left);
  info.pad_y = static_cast<float>(top);
  info.original_size = image.size();
  info.network_size = network_size;
  return out;
}

cv::Mat toBlob(const cv::Mat & letterboxed_bgr)
{
  if (letterboxed_bgr.empty() || letterboxed_bgr.type() != CV_8UC3) {
    throw std::invalid_argument("toBlob: expected a non-empty CV_8UC3 image");
  }
  const int h = letterboxed_bgr.rows;
  const int w = letterboxed_bgr.cols;

  cv::Mat rgb_float;
  cv::cvtColor(letterboxed_bgr, rgb_float, cv::COLOR_BGR2RGB);
  rgb_float.convertTo(rgb_float, CV_32FC3, 1.0 / 255.0);

  const int dims[] = {1, 3, h, w};
  cv::Mat blob(4, dims, CV_32F);
  // HWC -> CHW: wrap each output plane in a Mat header and let OpenCV split into it.
  std::vector<cv::Mat> planes;
  planes.reserve(3);
  for (int c = 0; c < 3; ++c) {
    planes.emplace_back(h, w, CV_32F, blob.ptr<float>(0, c));
  }
  cv::split(rgb_float, planes);
  return blob;
}

OutputLayout describeOutput(const TensorView & output, int expected_classes)
{
  if (output.data == nullptr) {
    throw std::invalid_argument("decode: null tensor");
  }

  // Squeeze a leading batch dimension of 1.
  std::vector<std::int64_t> shape = output.shape;
  if (shape.size() == 3 && shape[0] == 1) {
    shape.erase(shape.begin());
  }
  if (shape.size() != 2) {
    throw std::invalid_argument(
            "decode: expected output of rank 2 or [1, A, B], got rank " +
            std::to_string(output.shape.size()));
  }

  OutputLayout layout;
  if (expected_classes > 0) {
    const std::int64_t channels = kBoxChannels + expected_classes;
    if (shape[0] == channels) {
      layout.channels_first = true;
    } else if (shape[1] == channels) {
      layout.channels_first = false;
    } else {
      throw std::invalid_argument(
              "decode: output shape [" + std::to_string(shape[0]) + ", " +
              std::to_string(shape[1]) + "] has no axis of size 4 + " +
              std::to_string(expected_classes) + " classes");
    }
  } else {
    // YOLO11 exports [4 + C, N] where N (anchors, 8400 at 640x640) >> 4 + C.
    layout.channels_first = shape[0] <= shape[1];
  }
  const auto num_channels = static_cast<int>(layout.channels_first ? shape[0] : shape[1]);
  layout.num_anchors = static_cast<int>(layout.channels_first ? shape[1] : shape[0]);
  layout.num_classes = num_channels - kBoxChannels;
  if (layout.num_classes < 1) {
    throw std::invalid_argument(
            "decode: need at least 5 channels (4 box + 1 class), got " +
            std::to_string(num_channels) +
            ". Was the model exported with nms=True? Export with nms=False.");
  }
  return layout;
}

std::vector<Detection> decode(
  const TensorView & output, float score_threshold, int expected_classes)
{
  const OutputLayout layout = describeOutput(output, expected_classes);
  const bool channels_first = layout.channels_first;
  const int num_classes = layout.num_classes;
  const int num_anchors = layout.num_anchors;
  const int num_channels = num_classes + kBoxChannels;

  const float * d = output.data;
  auto at = [&](int channel, int anchor) -> float {
      return channels_first ? d[static_cast<std::size_t>(channel) * num_anchors + anchor] :
             d[static_cast<std::size_t>(anchor) * num_channels + channel];
    };

  std::vector<Detection> candidates;
  for (int a = 0; a < num_anchors; ++a) {
    int best_class = 0;
    float best_score = at(kBoxChannels, a);
    for (int c = 1; c < num_classes; ++c) {
      const float s = at(kBoxChannels + c, a);
      if (s > best_score) {
        best_score = s;
        best_class = c;
      }
    }
    if (best_score < score_threshold) {
      continue;
    }
    const float cx = at(0, a);
    const float cy = at(1, a);
    const float w = at(2, a);
    const float h = at(3, a);
    if (w <= 0.F || h <= 0.F) {
      continue;
    }
    Detection det;
    det.box = cv::Rect2f(cx - w * 0.5F, cy - h * 0.5F, w, h);
    det.score = best_score;
    det.class_id = best_class;
    candidates.push_back(det);
  }
  return candidates;
}

float iou(const cv::Rect2f & a, const cv::Rect2f & b)
{
  const float inter = (a & b).area();
  const float uni = a.area() + b.area() - inter;
  return uni > 0.F ? inter / uni : 0.F;
}

std::vector<Detection> nonMaximumSuppression(
  std::vector<Detection> candidates, float iou_threshold, std::size_t max_detections,
  bool class_agnostic)
{
  std::stable_sort(
    candidates.begin(), candidates.end(),
    [](const Detection & l, const Detection & r) {return l.score > r.score;});

  std::vector<Detection> kept;
  for (const auto & cand : candidates) {
    if (kept.size() >= max_detections) {
      break;
    }
    const bool suppressed = std::any_of(
      kept.begin(), kept.end(), [&](const Detection & k) {
        return (class_agnostic || k.class_id == cand.class_id) &&
        iou(k.box, cand.box) > iou_threshold;
      });
    if (!suppressed) {
      kept.push_back(cand);
    }
  }
  return kept;
}

std::vector<Detection> unletterbox(
  const std::vector<Detection> & detections, const LetterboxInfo & info)
{
  if (info.scale <= 0.F) {
    throw std::invalid_argument("unletterbox: scale must be positive");
  }
  const cv::Rect2f bounds(
    0.F, 0.F, static_cast<float>(info.original_size.width),
    static_cast<float>(info.original_size.height));

  std::vector<Detection> out;
  out.reserve(detections.size());
  for (const auto & det : detections) {
    Detection mapped = det;
    mapped.box = cv::Rect2f(
      (det.box.x - info.pad_x) / info.scale, (det.box.y - info.pad_y) / info.scale,
      det.box.width / info.scale, det.box.height / info.scale) & bounds;
    if (mapped.box.area() > 0.F) {
      out.push_back(mapped);
    }
  }
  return out;
}

std::vector<Detection> postprocess(
  const TensorView & output, const LetterboxInfo & info, const PostprocessConfig & config)
{
  auto candidates = decode(output, config.score_threshold, config.num_classes);
  auto kept = nonMaximumSuppression(
    std::move(candidates), config.iou_threshold, config.max_detections,
    config.class_agnostic_nms);
  return unletterbox(kept, info);
}

}  // namespace yolo_detection
