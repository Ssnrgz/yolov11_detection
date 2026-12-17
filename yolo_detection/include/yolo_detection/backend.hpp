// Copyright (c) 2026 Ssnrgz. MIT License.
//
// Inference backends hide *how* the network runs (ONNX Runtime, OpenCV DNN, or a
// fake in unit tests) behind one small interface, so the detector and the ROS
// nodes never depend on a specific runtime.
#pragma once

#include <functional>
#include <memory>
#include <string>

#include <opencv2/core.hpp>

#include "yolo_detection/types.hpp"

namespace yolo_detection
{

enum class BackendType { kAuto, kOnnxRuntime, kOpenCvDnn };

/// "auto" | "onnxruntime" | "opencv" (case-insensitive). Throws on anything else.
BackendType parseBackendType(const std::string & name);

struct BackendConfig
{
  std::string model_path;
  BackendType type{BackendType::kAuto};
  bool use_gpu{false};
  /// Used when the model has a dynamic input shape, and always by OpenCV DNN.
  cv::Size input_size{640, 640};
  int num_threads{0};  ///< 0 = runtime default
  /// Receives human-readable warnings (e.g. "CUDA unavailable, using CPU").
  std::function<void(const std::string &)> warn;
};

class InferenceBackend
{
public:
  virtual ~InferenceBackend() = default;

  /// Network input size (width, height) the blob must have.
  virtual cv::Size inputSize() const = 0;

  /// Run the network on a 1x3xHxW float blob. The returned view stays valid
  /// until the next call to infer() or until the backend is destroyed.
  virtual TensorView infer(const cv::Mat & blob) = 0;

  /// e.g. "onnxruntime (CUDA)" or "opencv-dnn (CPU)"; useful in logs.
  virtual std::string name() const = 0;
};

/// True if this build was compiled with ONNX Runtime support.
bool onnxRuntimeAvailable();

/// Create the requested backend. kAuto prefers ONNX Runtime (it supports every
/// YOLO11 operator) and falls back to OpenCV DNN. Throws std::runtime_error if
/// the model cannot be loaded.
std::unique_ptr<InferenceBackend> createBackend(const BackendConfig & config);

}  // namespace yolo_detection
