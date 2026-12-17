// Copyright (c) 2026 Ssnrgz. MIT License.
//
// The conversion templates must work with both vision_msgs layouts. These
// stand-in structs mirror the generated message fields, so both code paths are
// tested on every platform, even where only one ROS version is installed.
#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <vector>

#include "yolo_detection/ros_conversions.hpp"

namespace
{

struct FakeHeader
{
  std::string frame_id;
};

namespace noetic
{
struct Pose2D {double x{}, y{}, theta{};};
struct BoundingBox2D {Pose2D center; double size_x{}, size_y{};};
struct ObjectHypothesisWithPose {std::int64_t id{-1}; double score{};};
struct Detection2D
{
  FakeHeader header;
  std::vector<ObjectHypothesisWithPose> results;
  BoundingBox2D bbox;
};
struct Detection2DArray {FakeHeader header; std::vector<Detection2D> detections;};
}  // namespace noetic

namespace humble
{
struct Point2D {double x{}, y{};};
struct Pose2D {Point2D position; double theta{};};
struct BoundingBox2D {Pose2D center; double size_x{}, size_y{};};
struct ObjectHypothesis {std::string class_id; double score{};};
struct ObjectHypothesisWithPose {ObjectHypothesis hypothesis;};
struct Detection2D
{
  FakeHeader header;
  std::vector<ObjectHypothesisWithPose> results;
  BoundingBox2D bbox;
  std::string id;
};
struct Detection2DArray {FakeHeader header; std::vector<Detection2D> detections;};
}  // namespace humble

class NullBackend : public yolo_detection::InferenceBackend
{
public:
  cv::Size inputSize() const override {return {640, 640};}
  yolo_detection::TensorView infer(const cv::Mat &) override {return {};}
  std::string name() const override {return "null";}
};

yolo_detection::Detector makeDetector()
{
  yolo_detection::DetectorConfig config;
  config.labels = {"stop", "yield"};
  return yolo_detection::Detector(config, std::make_unique<NullBackend>());
}

const std::vector<yolo_detection::Detection> kDetections = {
  {{10.F, 20.F, 30.F, 40.F}, 0.75F, 1},
};

}  // namespace

TEST(RosConversions, NoeticLayoutUsesNumericIdAndFlatCenter)
{
  const auto detector = makeDetector();
  const auto msg = yolo_detection::ros_compat::toDetectionArray<noetic::Detection2DArray>(
    FakeHeader{"camera"}, kDetections, detector);

  EXPECT_EQ(msg.header.frame_id, "camera");
  ASSERT_EQ(msg.detections.size(), 1U);
  const auto & d = msg.detections[0];
  EXPECT_EQ(d.header.frame_id, "camera");
  ASSERT_EQ(d.results.size(), 1U);
  EXPECT_EQ(d.results[0].id, 1);
  EXPECT_DOUBLE_EQ(d.results[0].score, 0.75);
  EXPECT_DOUBLE_EQ(d.bbox.center.x, 25.0);
  EXPECT_DOUBLE_EQ(d.bbox.center.y, 40.0);
  EXPECT_DOUBLE_EQ(d.bbox.size_x, 30.0);
  EXPECT_DOUBLE_EQ(d.bbox.size_y, 40.0);
}

TEST(RosConversions, HumbleLayoutUsesClassNameAndNestedCenter)
{
  const auto detector = makeDetector();
  const auto msg = yolo_detection::ros_compat::toDetectionArray<humble::Detection2DArray>(
    FakeHeader{"camera"}, kDetections, detector);

  ASSERT_EQ(msg.detections.size(), 1U);
  const auto & d = msg.detections[0];
  EXPECT_EQ(d.results[0].hypothesis.class_id, "yield");
  EXPECT_DOUBLE_EQ(d.results[0].hypothesis.score, 0.75);
  EXPECT_DOUBLE_EQ(d.bbox.center.position.x, 25.0);
  EXPECT_DOUBLE_EQ(d.bbox.center.position.y, 40.0);
}

TEST(RosConversions, EmptyInputGivesEmptyArrayWithHeader)
{
  const auto detector = makeDetector();
  const auto msg = yolo_detection::ros_compat::toDetectionArray<humble::Detection2DArray>(
    FakeHeader{"cam"}, {}, detector);
  EXPECT_EQ(msg.header.frame_id, "cam");
  EXPECT_TRUE(msg.detections.empty());
}
