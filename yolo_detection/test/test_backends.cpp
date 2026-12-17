// Copyright (c) 2026 Ssnrgz. MIT License.
//
// Runs every backend compiled into this build on a real (tiny, hand-made) ONNX
// file: test/data/tiny_yolo.onnx, see test/make_tiny_onnx.py. Each of its 4 anchors
// outputs (cx=320, cy=320, w=100, h=50, class0=0.9, class1=0.1) in network space.
#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "yolo_detection/detector.hpp"

namespace
{

const std::string kModel = std::string(YOLO_TEST_DATA_DIR) + "/tiny_yolo.onnx";

std::vector<yolo_detection::BackendType> compiledBackends()
{
  std::vector<yolo_detection::BackendType> types{yolo_detection::BackendType::kOpenCvDnn};
  if (yolo_detection::onnxRuntimeAvailable()) {
    types.push_back(yolo_detection::BackendType::kOnnxRuntime);
  }
  return types;
}

}  // namespace

TEST(Backends, TinyModelRunsEndToEndOnEveryCompiledBackend)
{
  for (const auto type : compiledBackends()) {
    yolo_detection::DetectorConfig config;
    config.backend.model_path = kModel;
    config.backend.type = type;
    config.labels = {"stop", "yield"};
    yolo_detection::Detector detector(config);
    SCOPED_TRACE(detector.backendName());

    EXPECT_EQ(detector.inputSize(), cv::Size(640, 640));
    // 640x480 frame -> letterbox pads 80 px top and bottom.
    const auto dets = detector.detect(cv::Mat(480, 640, CV_8UC3, cv::Scalar::all(60)));
    ASSERT_EQ(dets.size(), 1U);  // 4 identical anchors -> NMS keeps one
    EXPECT_EQ(dets[0].class_id, 0);
    EXPECT_NEAR(dets[0].score, 0.9F, 1e-5);
    EXPECT_NEAR(dets[0].box.x, 270.F, 1e-3);
    EXPECT_NEAR(dets[0].box.y, 215.F, 1e-3);
    EXPECT_NEAR(dets[0].box.width, 100.F, 1e-3);
    EXPECT_NEAR(dets[0].box.height, 50.F, 1e-3);
  }
}

TEST(Backends, OnnxRuntimeRequestWithoutSupportIsExplained)
{
  if (yolo_detection::onnxRuntimeAvailable()) {
    GTEST_SKIP() << "built with ONNX Runtime";
  }
  yolo_detection::BackendConfig config;
  config.model_path = kModel;
  config.type = yolo_detection::BackendType::kOnnxRuntime;
  EXPECT_THROW(yolo_detection::createBackend(config), std::runtime_error);
}
