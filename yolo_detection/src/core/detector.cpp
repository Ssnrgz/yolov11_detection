// Copyright (c) 2026 Ssnrgz. MIT License.
#include "yolo_detection/detector.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <utility>

#include <opencv2/imgproc.hpp>

#include "yolo_detection/processing.hpp"

namespace yolo_detection
{

namespace
{

std::string trim(const std::string & s)
{
  const auto first = s.find_first_not_of(" \t\r\n");
  if (first == std::string::npos) {
    return "";
  }
  const auto last = s.find_last_not_of(" \t\r\n");
  return s.substr(first, last - first + 1);
}

double msSince(std::chrono::steady_clock::time_point start)
{
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

}  // namespace

std::vector<std::string> loadLabels(const std::string & path)
{
  std::ifstream file(path);
  if (!file) {
    throw std::runtime_error("labels file not found or unreadable: '" + path + "'");
  }
  std::vector<std::string> labels;
  std::string line;
  while (std::getline(file, line)) {
    line = trim(line);
    if (!line.empty() && line.front() != '#') {
      labels.push_back(line);
    }
  }
  if (labels.empty()) {
    throw std::runtime_error("labels file '" + path + "' contains no class names");
  }
  return labels;
}

std::set<int> resolveClassFilter(
  const std::vector<std::string> & labels, const std::vector<std::string> & allowed)
{
  std::set<int> ids;
  for (const auto & raw : allowed) {
    const std::string name = trim(raw);
    if (name.empty()) {
      continue;
    }
    const auto it = std::find(labels.begin(), labels.end(), name);
    if (it == labels.end()) {
      throw std::invalid_argument("allowed class '" + name + "' is not in the labels file");
    }
    ids.insert(static_cast<int>(std::distance(labels.begin(), it)));
  }
  return ids;
}

Detector::Detector(DetectorConfig config)
: Detector(config, createBackend(config.backend))
{
}

Detector::Detector(DetectorConfig config, std::unique_ptr<InferenceBackend> backend)
: config_(std::move(config)), backend_(std::move(backend))
{
  if (!backend_) {
    throw std::invalid_argument("Detector: backend must not be null");
  }
  if (config_.labels.empty()) {
    throw std::invalid_argument("Detector: at least one label is required");
  }
  const auto & pp = config_.postprocess;
  if (pp.score_threshold < 0.F || pp.score_threshold > 1.F ||
    pp.iou_threshold < 0.F || pp.iou_threshold > 1.F)
  {
    throw std::invalid_argument("Detector: thresholds must be within [0, 1]");
  }
  class_filter_ = resolveClassFilter(config_.labels, config_.allowed_classes);
  config_.postprocess.num_classes = static_cast<int>(config_.labels.size());
}

std::string Detector::labelFor(int class_id) const
{
  if (class_id >= 0 && static_cast<std::size_t>(class_id) < config_.labels.size()) {
    return config_.labels[static_cast<std::size_t>(class_id)];
  }
  return "class_" + std::to_string(class_id);
}

void Detector::checkClassCount(const TensorView & output) const
{
  try {
    describeOutput(output, static_cast<int>(config_.labels.size()));
  } catch (const std::invalid_argument & e) {
    throw ConfigurationError(
            "labels file and model disagree: " + std::string(e.what()) +
            ". Each line of the labels file must be one class, in training order.");
  }
}

std::vector<Detection> Detector::detect(const cv::Mat & bgr)
{
  if (bgr.empty() || bgr.type() != CV_8UC3) {
    throw std::invalid_argument("Detector::detect: expected a non-empty BGR8 image");
  }

  auto t0 = std::chrono::steady_clock::now();
  LetterboxInfo info;
  const cv::Mat padded = letterbox(bgr, backend_->inputSize(), info);
  const cv::Mat blob = toBlob(padded);
  timing_.preprocess_ms = msSince(t0);

  t0 = std::chrono::steady_clock::now();
  const TensorView output = backend_->infer(blob);
  timing_.inference_ms = msSince(t0);

  t0 = std::chrono::steady_clock::now();
  if (!class_count_checked_) {
    checkClassCount(output);  // once: a mismatch is a configuration error, not per-frame
    class_count_checked_ = true;
  }
  auto detections = postprocess(output, info, config_.postprocess);
  if (!class_filter_.empty()) {
    detections.erase(
      std::remove_if(
        detections.begin(), detections.end(),
        [this](const Detection & d) {return class_filter_.count(d.class_id) == 0;}),
      detections.end());
  }
  timing_.postprocess_ms = msSince(t0);
  return detections;
}

void drawDetections(
  cv::Mat & image, const std::vector<Detection> & detections,
  const std::vector<std::string> & labels)
{
  // A small fixed palette, indexed by class id, keeps colors stable across frames.
  static const cv::Scalar kPalette[] = {
    {56, 56, 255}, {151, 157, 255}, {31, 112, 255}, {29, 178, 255}, {49, 210, 207},
    {10, 249, 72}, {23, 204, 146}, {134, 219, 61}, {52, 147, 26}, {187, 212, 0},
  };
  constexpr int kPaletteSize = sizeof(kPalette) / sizeof(kPalette[0]);

  const int thickness = std::max(1, static_cast<int>(std::lround(std::min(image.cols, image.rows) / 400.0)));
  for (const auto & det : detections) {
    const cv::Scalar color = kPalette[(det.class_id < 0 ? 0 : det.class_id) % kPaletteSize];
    const cv::Rect box(det.box);
    cv::rectangle(image, box, color, thickness);

    const std::string name = (det.class_id >= 0 && static_cast<std::size_t>(det.class_id) < labels.size()) ?
      labels[static_cast<std::size_t>(det.class_id)] : "class_" + std::to_string(det.class_id);
    char text[128];
    std::snprintf(text, sizeof(text), "%s %.0f%%", name.c_str(), det.score * 100.F);

    int baseline = 0;
    const cv::Size size = cv::getTextSize(text, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
    // Put the tag above the box, or inside it when the box touches the top edge.
    const int top = box.y - size.height - baseline >= 0 ? box.y - size.height - baseline : box.y;
    cv::rectangle(
      image, cv::Rect(box.x, top, size.width, size.height + baseline), color, cv::FILLED);
    cv::putText(
      image, text, cv::Point(box.x, top + size.height), cv::FONT_HERSHEY_SIMPLEX, 0.5,
      cv::Scalar(255, 255, 255), 1, cv::LINE_AA);
  }
}

}  // namespace yolo_detection
