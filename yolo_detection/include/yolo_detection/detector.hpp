// Copyright (c) 2026 Ssnrgz. MIT License.
//
// High-level, ROS-independent detector: letterbox -> backend -> decode/NMS ->
// class filter. Both the ROS 1 and the ROS 2 node are thin wrappers around it.
#pragma once

#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "yolo_detection/backend.hpp"
#include "yolo_detection/types.hpp"

namespace yolo_detection
{

/// A setup problem that will not fix itself frame by frame (e.g. the labels file
/// does not match the model). Nodes treat it as fatal instead of logging forever.
class ConfigurationError : public std::runtime_error
{
public:
  using std::runtime_error::runtime_error;
};

/// Read one class name per line. Blank lines and lines starting with '#' are
/// skipped; surrounding whitespace is trimmed. Throws if the file is missing or empty.
std::vector<std::string> loadLabels(const std::string & path);

/// Map allowed class *names* to ids. An empty `allowed` list means "all classes".
/// Throws std::invalid_argument for a name that is not in `labels`, so typos in
/// the parameter file fail loudly instead of silently filtering everything out.
std::set<int> resolveClassFilter(
  const std::vector<std::string> & labels, const std::vector<std::string> & allowed);

struct DetectorConfig
{
  BackendConfig backend;
  PostprocessConfig postprocess;
  std::vector<std::string> labels;          ///< one entry per model class
  std::vector<std::string> allowed_classes; ///< empty = keep all
};

struct DetectionTiming
{
  double preprocess_ms{0.0};
  double inference_ms{0.0};
  double postprocess_ms{0.0};
  double totalMs() const {return preprocess_ms + inference_ms + postprocess_ms;}
};

class Detector
{
public:
  /// Builds the backend from config.backend.
  explicit Detector(DetectorConfig config);
  /// Uses the given backend (dependency injection, e.g. a fake in unit tests).
  Detector(DetectorConfig config, std::unique_ptr<InferenceBackend> backend);

  /// Detect objects in a BGR8 image. Boxes are in the image's pixel coordinates.
  std::vector<Detection> detect(const cv::Mat & bgr);

  const std::vector<std::string> & labels() const {return config_.labels;}
  std::string labelFor(int class_id) const;
  std::string backendName() const {return backend_->name();}
  cv::Size inputSize() const {return backend_->inputSize();}
  const DetectionTiming & lastTiming() const {return timing_;}

private:
  void checkClassCount(const TensorView & output) const;

  DetectorConfig config_;
  std::unique_ptr<InferenceBackend> backend_;
  std::set<int> class_filter_;
  DetectionTiming timing_;
  bool class_count_checked_{false};
};

/// Draw boxes and "label score%" tags onto `image` in place.
void drawDetections(
  cv::Mat & image, const std::vector<Detection> & detections,
  const std::vector<std::string> & labels);

}  // namespace yolo_detection
