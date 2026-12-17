// Copyright (c) 2026 Ssnrgz. MIT License.
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <opencv2/core/cuda.hpp>
#include <opencv2/dnn.hpp>

#include "yolo_detection/backend.hpp"

namespace yolo_detection
{

namespace
{

class OpenCvDnnBackend : public InferenceBackend
{
public:
  explicit OpenCvDnnBackend(const BackendConfig & config)
  : input_size_(config.input_size)
  {
    try {
      net_ = cv::dnn::readNetFromONNX(config.model_path);
    } catch (const cv::Exception & e) {
      throw std::runtime_error(
              "OpenCV " CV_VERSION " could not import '" + config.model_path + "': " + e.what() +
              " (YOLO11 needs OpenCV >= 4.7 for DNN, or use the onnxruntime backend)");
    }
    if (net_.empty()) {
      throw std::runtime_error("OpenCV DNN returned an empty network for " + config.model_path);
    }

    if (config.use_gpu) {
      if (cv::cuda::getCudaEnabledDeviceCount() > 0) {
        net_.setPreferableBackend(cv::dnn::DNN_BACKEND_CUDA);
        net_.setPreferableTarget(cv::dnn::DNN_TARGET_CUDA);
        device_ = "CUDA";
      } else if (config.warn) {
        config.warn("use_gpu=true but OpenCV was built without CUDA; running on CPU");
      }
    }
    if (device_ == "CPU") {
      net_.setPreferableBackend(cv::dnn::DNN_BACKEND_OPENCV);
      net_.setPreferableTarget(cv::dnn::DNN_TARGET_CPU);
    }
  }

  cv::Size inputSize() const override {return input_size_;}

  TensorView infer(const cv::Mat & blob) override
  {
    net_.setInput(blob);
    output_ = net_.forward();
    if (!output_.isContinuous()) {
      output_ = output_.clone();
    }
    TensorView view;
    view.data = output_.ptr<float>();
    for (int i = 0; i < output_.dims; ++i) {
      view.shape.push_back(output_.size[i]);
    }
    return view;
  }

  std::string name() const override {return "opencv-dnn " CV_VERSION " (" + device_ + ")";}

private:
  cv::dnn::Net net_;
  cv::Mat output_;
  cv::Size input_size_;
  std::string device_{"CPU"};
};

}  // namespace

std::unique_ptr<InferenceBackend> makeOpenCvDnnBackend(const BackendConfig & config)
{
  return std::make_unique<OpenCvDnnBackend>(config);
}

}  // namespace yolo_detection
