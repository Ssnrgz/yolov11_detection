// Copyright (c) 2026 Ssnrgz. MIT License.
//
// Detector tests with a fake backend: they exercise the full pipeline
// (letterbox -> infer -> decode -> NMS -> unletterbox -> class filter)
// without needing a model file or an inference runtime.
#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

#include "yolo_detection/detector.hpp"

using yolo_detection::Detector;
using yolo_detection::DetectorConfig;
using yolo_detection::TensorView;

namespace
{

/// Returns a fixed [1, 4 + C, N] tensor and records the blob it was given.
class FakeBackend : public yolo_detection::InferenceBackend
{
public:
  FakeBackend(int num_classes, std::vector<std::vector<float>> anchors)
  : num_classes_(num_classes)
  {
    const std::size_t channels = 4 + static_cast<std::size_t>(num_classes);
    data_.assign(channels * anchors.size(), 0.F);
    for (std::size_t a = 0; a < anchors.size(); ++a) {
      for (std::size_t c = 0; c < channels; ++c) {
        data_[c * anchors.size() + a] = anchors[a][c];
      }
    }
    shape_ = {1, static_cast<std::int64_t>(channels), static_cast<std::int64_t>(anchors.size())};
  }

  cv::Size inputSize() const override {return {640, 640};}

  TensorView infer(const cv::Mat & blob) override
  {
    last_blob_shape = {blob.size[0], blob.size[1], blob.size[2], blob.size[3]};
    return TensorView{data_.data(), shape_};
  }

  std::string name() const override {return "fake";}

  std::vector<int> last_blob_shape;

private:
  int num_classes_;
  std::vector<float> data_;
  std::vector<std::int64_t> shape_;
};

DetectorConfig config(std::vector<std::string> labels, std::vector<std::string> allowed = {})
{
  DetectorConfig c;
  c.labels = std::move(labels);
  c.allowed_classes = std::move(allowed);
  c.postprocess.score_threshold = 0.5F;
  c.postprocess.iou_threshold = 0.45F;
  return c;
}

// Two signs in network space for a 1280x720 frame (scale 0.5, pad_y 140).
std::vector<std::vector<float>> twoSigns()
{
  return {
    {100, 240, 40, 40, 0.95F, 0.01F},  // "stop"  at original (160, 160)-(240, 240)
    {400, 300, 20, 20, 0.02F, 0.80F},  // "yield" at original (780, 300)-(820, 340)
    {101, 241, 40, 40, 0.70F, 0.01F},  // duplicate of the first -> NMS removes it
  };
}

}  // namespace

TEST(Detector, FullPipelineMapsBoxesToOriginalImage)
{
  auto backend = std::make_unique<FakeBackend>(2, twoSigns());
  FakeBackend * raw = backend.get();
  Detector detector(config({"stop", "yield"}), std::move(backend));

  const cv::Mat frame(720, 1280, CV_8UC3, cv::Scalar::all(0));
  const auto dets = detector.detect(frame);

  EXPECT_EQ(raw->last_blob_shape, (std::vector<int>{1, 3, 640, 640}));
  ASSERT_EQ(dets.size(), 2U);
  EXPECT_EQ(detector.labelFor(dets[0].class_id), "stop");
  EXPECT_NEAR(dets[0].box.x, 160.F, 1e-3);
  EXPECT_NEAR(dets[0].box.y, 160.F, 1e-3);
  EXPECT_NEAR(dets[0].box.width, 80.F, 1e-3);
  EXPECT_EQ(detector.labelFor(dets[1].class_id), "yield");
  EXPECT_NEAR(dets[1].box.x, 780.F, 1e-3);
  EXPECT_NEAR(dets[1].box.y, 300.F, 1e-3);
  EXPECT_GE(detector.lastTiming().totalMs(), 0.0);
}

TEST(Detector, ClassFilterKeepsOnlyAllowedNames)
{
  Detector detector(
    config({"stop", "yield"}, {"yield"}), std::make_unique<FakeBackend>(2, twoSigns()));
  const auto dets = detector.detect(cv::Mat(720, 1280, CV_8UC3, cv::Scalar::all(0)));
  ASSERT_EQ(dets.size(), 1U);
  EXPECT_EQ(dets[0].class_id, 1);
}

TEST(Detector, UnknownAllowedClassFailsFast)
{
  EXPECT_THROW(
    Detector(config({"stop", "yield"}, {"stpo"}), std::make_unique<FakeBackend>(2, twoSigns())),
    std::invalid_argument);
}

TEST(Detector, LabelCountMismatchIsReported)
{
  Detector detector(
    config({"stop", "yield", "parking"}), std::make_unique<FakeBackend>(2, twoSigns()));
  EXPECT_THROW(
    detector.detect(cv::Mat(720, 1280, CV_8UC3, cv::Scalar::all(0))), std::runtime_error);
}

TEST(Detector, RejectsNonBgrInput)
{
  Detector detector(config({"stop", "yield"}), std::make_unique<FakeBackend>(2, twoSigns()));
  EXPECT_THROW(detector.detect(cv::Mat(10, 10, CV_8UC1)), std::invalid_argument);
}

TEST(Labels, SkipsBlankAndCommentLinesAndTrims)
{
  const std::string path = ::testing::TempDir() + "yolo_labels_test.txt";
  {
    std::ofstream f(path);
    f << "# traffic signs\n  stop \n\n\tyield\r\n";
  }
  const auto labels = yolo_detection::loadLabels(path);
  std::remove(path.c_str());
  EXPECT_EQ(labels, (std::vector<std::string>{"stop", "yield"}));
}

TEST(Labels, MissingFileThrows)
{
  EXPECT_THROW(yolo_detection::loadLabels("/nonexistent/labels.txt"), std::runtime_error);
}

TEST(Backend, ParsesNamesAndRejectsUnknown)
{
  using yolo_detection::BackendType;
  EXPECT_EQ(yolo_detection::parseBackendType("AUTO"), BackendType::kAuto);
  EXPECT_EQ(yolo_detection::parseBackendType("onnxruntime"), BackendType::kOnnxRuntime);
  EXPECT_EQ(yolo_detection::parseBackendType("opencv"), BackendType::kOpenCvDnn);
  EXPECT_THROW(yolo_detection::parseBackendType("tensorflow"), std::invalid_argument);
}

TEST(Backend, MissingModelFileHasClearError)
{
  yolo_detection::BackendConfig cfg;
  cfg.model_path = "/nonexistent/model.onnx";
  try {
    yolo_detection::createBackend(cfg);
    FAIL() << "expected an exception";
  } catch (const std::runtime_error & e) {
    EXPECT_NE(std::string(e.what()).find("/nonexistent/model.onnx"), std::string::npos);
  }
}

TEST(Draw, DoesNotThrowNearImageEdges)
{
  cv::Mat img(100, 100, CV_8UC3, cv::Scalar::all(0));
  std::vector<yolo_detection::Detection> dets = {
    {{0.F, 0.F, 30.F, 30.F}, 0.9F, 0}, {{80.F, 85.F, 20.F, 15.F}, 0.5F, 7}};
  EXPECT_NO_THROW(yolo_detection::drawDetections(img, dets, {"stop"}));
  EXPECT_GT(cv::countNonZero(img.reshape(1)), 0);
}
