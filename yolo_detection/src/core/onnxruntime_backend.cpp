// Copyright (c) 2026 Ssnrgz. MIT License.
#include <array>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <onnxruntime_cxx_api.h>

#include "yolo_detection/backend.hpp"

namespace yolo_detection
{

namespace
{

class OnnxRuntimeBackend : public InferenceBackend
{
public:
  explicit OnnxRuntimeBackend(const BackendConfig & config)
  : env_(ORT_LOGGING_LEVEL_WARNING, "yolo_detection")
  {
    Ort::SessionOptions options;
    options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    if (config.num_threads > 0) {
      options.SetIntraOpNumThreads(config.num_threads);
    }

    if (config.use_gpu) {
      try {
        OrtCUDAProviderOptions cuda_options{};
        options.AppendExecutionProvider_CUDA(cuda_options);
        device_ = "CUDA";
      } catch (const Ort::Exception & e) {
        if (config.warn) {
          config.warn(std::string("CUDA execution provider unavailable, using CPU: ") + e.what());
        }
      }
    }

    try {
      session_ = std::make_unique<Ort::Session>(env_, config.model_path.c_str(), options);
    } catch (const Ort::Exception & e) {
      throw std::runtime_error(
              "ONNX Runtime could not load '" + config.model_path + "': " + e.what());
    }

    if (session_->GetInputCount() != 1 || session_->GetOutputCount() < 1) {
      throw std::runtime_error("expected a model with exactly one input and at least one output");
    }

    Ort::AllocatorWithDefaultOptions allocator;
    input_name_ = session_->GetInputNameAllocated(0, allocator).get();
    output_name_ = session_->GetOutputNameAllocated(0, allocator).get();

    // [1, 3, H, W]; dynamic dimensions are reported as -1.
    const auto shape = session_->GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    if (shape.size() != 4 || (shape[1] != 3 && shape[1] != -1)) {
      throw std::runtime_error("expected a [1, 3, H, W] image input");
    }
    input_size_ = config.input_size;
    if (shape[2] > 0 && shape[3] > 0) {
      const cv::Size model_size(static_cast<int>(shape[3]), static_cast<int>(shape[2]));
      if (model_size != config.input_size && config.warn) {
        config.warn(
          "model has a fixed input of " + std::to_string(model_size.width) + "x" +
          std::to_string(model_size.height) + "; ignoring the configured input size");
      }
      input_size_ = model_size;
    }
  }

  cv::Size inputSize() const override {return input_size_;}

  TensorView infer(const cv::Mat & blob) override
  {
    if (!blob.isContinuous() || blob.type() != CV_32F || blob.dims != 4) {
      throw std::invalid_argument("onnxruntime backend: expected a continuous 4-D float blob");
    }
    const std::array<std::int64_t, 4> shape{1, 3, blob.size[2], blob.size[3]};
    const auto memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    // ORT does not modify the input buffer; the const_cast only satisfies the API.
    Ort::Value input = Ort::Value::CreateTensor<float>(
      memory, const_cast<float *>(blob.ptr<float>()), blob.total(), shape.data(), shape.size());

    const char * input_names[] = {input_name_.c_str()};
    const char * output_names[] = {output_name_.c_str()};
    outputs_ = session_->Run(Ort::RunOptions{nullptr}, input_names, &input, 1, output_names, 1);

    TensorView view;
    view.data = outputs_.front().GetTensorData<float>();
    view.shape = outputs_.front().GetTensorTypeAndShapeInfo().GetShape();
    return view;
  }

  std::string name() const override
  {
    return "onnxruntime " + std::string(Ort::GetVersionString()) + " (" + device_ + ")";
  }

private:
  Ort::Env env_;  // must outlive session_
  std::unique_ptr<Ort::Session> session_;
  std::vector<Ort::Value> outputs_;
  std::string input_name_;
  std::string output_name_;
  cv::Size input_size_;
  std::string device_{"CPU"};
};

}  // namespace

std::unique_ptr<InferenceBackend> makeOnnxRuntimeBackend(const BackendConfig & config)
{
  return std::make_unique<OnnxRuntimeBackend>(config);
}

}  // namespace yolo_detection
