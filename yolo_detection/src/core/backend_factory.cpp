// Copyright (c) 2026 Ssnrgz. MIT License.
#include <algorithm>
#include <cctype>
#include <fstream>
#include <stdexcept>

#include "yolo_detection/backend.hpp"

namespace yolo_detection
{

// Defined in opencv_dnn_backend.cpp / onnxruntime_backend.cpp.
std::unique_ptr<InferenceBackend> makeOpenCvDnnBackend(const BackendConfig & config);
#ifdef YOLO_DETECTION_HAS_ONNXRUNTIME
std::unique_ptr<InferenceBackend> makeOnnxRuntimeBackend(const BackendConfig & config);
#endif

BackendType parseBackendType(const std::string & name)
{
  std::string n = name;
  std::transform(
    n.begin(), n.end(), n.begin(),
    [](unsigned char c) {return static_cast<char>(std::tolower(c));});
  if (n == "auto" || n.empty()) {
    return BackendType::kAuto;
  }
  if (n == "onnxruntime" || n == "ort") {
    return BackendType::kOnnxRuntime;
  }
  if (n == "opencv" || n == "opencv_dnn" || n == "dnn") {
    return BackendType::kOpenCvDnn;
  }
  throw std::invalid_argument(
          "unknown backend '" + name + "' (expected auto, onnxruntime or opencv)");
}

bool onnxRuntimeAvailable()
{
#ifdef YOLO_DETECTION_HAS_ONNXRUNTIME
  return true;
#else
  return false;
#endif
}

std::unique_ptr<InferenceBackend> createBackend(const BackendConfig & config)
{
  // Fail early with a clear message instead of a runtime-specific stack trace.
  if (!std::ifstream(config.model_path).good()) {
    throw std::runtime_error("model file not found or unreadable: '" + config.model_path + "'");
  }

  switch (config.type) {
    case BackendType::kOnnxRuntime:
#ifdef YOLO_DETECTION_HAS_ONNXRUNTIME
      return makeOnnxRuntimeBackend(config);
#else
      throw std::runtime_error(
              "backend 'onnxruntime' requested but this build has no ONNX Runtime; "
              "rebuild with -DONNXRUNTIME_ROOT=/path/to/onnxruntime or use backend 'opencv'");
#endif
    case BackendType::kOpenCvDnn:
      return makeOpenCvDnnBackend(config);
    case BackendType::kAuto:
    default:
#ifdef YOLO_DETECTION_HAS_ONNXRUNTIME
      return makeOnnxRuntimeBackend(config);
#else
      if (config.warn) {
        config.warn(
          "built without ONNX Runtime; using OpenCV DNN. YOLO11 needs OpenCV >= 4.7 "
          "for DNN import (ROS Noetic ships 4.2), prefer ONNX Runtime there.");
      }
      return makeOpenCvDnnBackend(config);
#endif
  }
}

}  // namespace yolo_detection
