// Copyright (c) 2026 Ssnrgz. MIT License.
//
// Fill vision_msgs/Detection2DArray from core detections, for BOTH ROS 1 and ROS 2.
//
// The message layout differs between distributions:
//   ROS 1 Noetic : ObjectHypothesisWithPose{int64 id, float64 score},
//                  BoundingBox2D.center is geometry_msgs/Pose2D{x, y, theta}
//   ROS 2 Humble : ObjectHypothesisWithPose{hypothesis{string class_id, float64 score}},
//                  BoundingBox2D.center is vision_msgs/Pose2D{position{x, y}, theta}
// Instead of two copies of the same logic, the functions below are templates that
// detect the available fields at compile time. This header includes no ROS headers.
#pragma once

#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "yolo_detection/detector.hpp"
#include "yolo_detection/types.hpp"

namespace yolo_detection
{
namespace ros_compat
{

template<typename T, typename = void>
struct HasNestedHypothesis : std::false_type {};
template<typename T>
struct HasNestedHypothesis<T, std::void_t<decltype(std::declval<T &>().hypothesis)>>
  : std::true_type {};

template<typename T, typename = void>
struct HasCenterPosition : std::false_type {};
template<typename T>
struct HasCenterPosition<T, std::void_t<decltype(std::declval<T &>().center.position)>>
  : std::true_type {};

template<typename T, typename = void>
struct HasHeader : std::false_type {};
template<typename T>
struct HasHeader<T, std::void_t<decltype(std::declval<T &>().header)>>
  : std::true_type {};

/// Set class + score on an ObjectHypothesisWithPose of any vision_msgs version.
template<typename Hypothesis>
void setHypothesis(Hypothesis & h, int class_id, const std::string & class_name, double score)
{
  if constexpr (HasNestedHypothesis<Hypothesis>::value) {
    h.hypothesis.class_id = class_name;
    h.hypothesis.score = score;
  } else if constexpr (std::is_arithmetic_v<std::decay_t<decltype(h.id)>>) {
    h.id = class_id;  // numeric id (Noetic): consumers map it with the labels file
    h.score = score;
  } else {
    h.id = class_name;
    h.score = score;
  }
}

/// Set center/size on a BoundingBox2D of any vision_msgs version.
template<typename BoundingBox>
void setBoundingBox(BoundingBox & b, const cv::Rect2f & r)
{
  const double cx = static_cast<double>(r.x) + static_cast<double>(r.width) / 2.0;
  const double cy = static_cast<double>(r.y) + static_cast<double>(r.height) / 2.0;
  if constexpr (HasCenterPosition<BoundingBox>::value) {
    b.center.position.x = cx;
    b.center.position.y = cy;
  } else {
    b.center.x = cx;
    b.center.y = cy;
  }
  b.center.theta = 0.0;
  b.size_x = r.width;
  b.size_y = r.height;
}

/// Build a Detection2DArray (ROS 1 or ROS 2 type) stamped with the image header.
template<typename DetectionArray, typename Header>
DetectionArray toDetectionArray(
  const Header & header, const std::vector<Detection> & detections, const Detector & detector)
{
  using Detection2D = typename decltype(DetectionArray::detections)::value_type;
  using Hypothesis = typename decltype(Detection2D::results)::value_type;

  DetectionArray out;
  out.header = header;
  out.detections.reserve(detections.size());
  for (const auto & det : detections) {
    Detection2D msg;
    if constexpr (HasHeader<Detection2D>::value) {
      msg.header = header;
    }
    Hypothesis hypothesis;
    setHypothesis(hypothesis, det.class_id, detector.labelFor(det.class_id), det.score);
    msg.results.push_back(std::move(hypothesis));
    setBoundingBox(msg.bbox, det.box);
    out.detections.push_back(std::move(msg));
  }
  return out;
}

}  // namespace ros_compat
}  // namespace yolo_detection
