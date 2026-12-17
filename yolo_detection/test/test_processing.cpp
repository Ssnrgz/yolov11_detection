// Copyright (c) 2026 Ssnrgz. MIT License.
#include <gtest/gtest.h>

#include <vector>

#include <opencv2/core.hpp>

#include "yolo_detection/processing.hpp"

using yolo_detection::Detection;
using yolo_detection::LetterboxInfo;
using yolo_detection::TensorView;

namespace
{

// Build a channels-first [1, 4 + C, N] tensor from per-anchor rows {cx, cy, w, h, s0, s1, ...}.
std::vector<float> channelsFirst(const std::vector<std::vector<float>> & anchors)
{
  const std::size_t channels = anchors.front().size();
  std::vector<float> data(channels * anchors.size());
  for (std::size_t a = 0; a < anchors.size(); ++a) {
    for (std::size_t c = 0; c < channels; ++c) {
      data[c * anchors.size() + a] = anchors[a][c];
    }
  }
  return data;
}

}  // namespace

TEST(Letterbox, WideImageIsPaddedTopAndBottom)
{
  const cv::Mat img(480, 640, CV_8UC3, cv::Scalar(10, 20, 30));
  LetterboxInfo info;
  const cv::Mat out = yolo_detection::letterbox(img, {640, 640}, info);

  EXPECT_EQ(out.size(), cv::Size(640, 640));
  EXPECT_FLOAT_EQ(info.scale, 1.F);
  EXPECT_FLOAT_EQ(info.pad_x, 0.F);
  EXPECT_FLOAT_EQ(info.pad_y, 80.F);
  EXPECT_EQ(out.at<cv::Vec3b>(0, 0), cv::Vec3b(114, 114, 114));      // padding
  EXPECT_EQ(out.at<cv::Vec3b>(320, 320), cv::Vec3b(10, 20, 30));     // image
  EXPECT_EQ(out.at<cv::Vec3b>(639, 639), cv::Vec3b(114, 114, 114));  // padding
}

TEST(Letterbox, KeepsAspectRatioWhenDownscaling)
{
  const cv::Mat img(1080, 1920, CV_8UC3, cv::Scalar::all(0));
  LetterboxInfo info;
  const cv::Mat out = yolo_detection::letterbox(img, {640, 640}, info);

  EXPECT_EQ(out.size(), cv::Size(640, 640));
  EXPECT_NEAR(info.scale, 1.F / 3.F, 1e-6);
  EXPECT_FLOAT_EQ(info.pad_x, 0.F);
  EXPECT_FLOAT_EQ(info.pad_y, 140.F);  // (640 - 360) / 2
}

TEST(Letterbox, RejectsEmptyImage)
{
  LetterboxInfo info;
  EXPECT_THROW(yolo_detection::letterbox(cv::Mat(), {640, 640}, info), std::invalid_argument);
}

TEST(ToBlob, ProducesNormalizedRgbChw)
{
  cv::Mat img(2, 3, CV_8UC3, cv::Scalar(255, 0, 51));  // B=255, G=0, R=51
  const cv::Mat blob = yolo_detection::toBlob(img);

  ASSERT_EQ(blob.dims, 4);
  EXPECT_EQ(blob.size[0], 1);
  EXPECT_EQ(blob.size[1], 3);
  EXPECT_EQ(blob.size[2], 2);
  EXPECT_EQ(blob.size[3], 3);
  const float * p = blob.ptr<float>();
  const int plane = 2 * 3;
  EXPECT_NEAR(p[0], 0.2F, 1e-6);          // R plane
  EXPECT_NEAR(p[plane], 0.F, 1e-6);       // G plane
  EXPECT_NEAR(p[2 * plane], 1.F, 1e-6);   // B plane
}

TEST(Decode, ChannelsFirstPicksBestClassAndThresholds)
{
  // 3 anchors, 2 classes.
  const auto data = channelsFirst({
      {100, 100, 20, 40, 0.10F, 0.90F},  // class 1, kept
      {50, 50, 10, 10, 0.30F, 0.20F},    // below threshold
      {10, 10, 4, 4, 0.60F, 0.10F},      // class 0, kept
    });
  const TensorView view{data.data(), {1, 6, 3}};

  const auto dets = yolo_detection::decode(view, 0.5F, 2);
  ASSERT_EQ(dets.size(), 2U);
  EXPECT_EQ(dets[0].class_id, 1);
  EXPECT_FLOAT_EQ(dets[0].score, 0.9F);
  EXPECT_FLOAT_EQ(dets[0].box.x, 90.F);
  EXPECT_FLOAT_EQ(dets[0].box.y, 80.F);
  EXPECT_FLOAT_EQ(dets[0].box.width, 20.F);
  EXPECT_FLOAT_EQ(dets[0].box.height, 40.F);
  EXPECT_EQ(dets[1].class_id, 0);
}

TEST(Decode, TransposedLayoutGivesSameResult)
{
  const std::vector<std::vector<float>> anchors = {
    {100, 100, 20, 40, 0.10F, 0.90F}, {50, 50, 10, 10, 0.30F, 0.20F}, {10, 10, 4, 4, 0.6F, 0.1F},
    {1, 1, 1, 1, 0, 0}, {1, 1, 1, 1, 0, 0}, {1, 1, 1, 1, 0, 0}, {1, 1, 1, 1, 0, 0},
  };
  std::vector<float> rows;
  for (const auto & a : anchors) {
    rows.insert(rows.end(), a.begin(), a.end());
  }
  const auto cf = channelsFirst(anchors);

  const auto a = yolo_detection::decode(TensorView{rows.data(), {1, 7, 6}}, 0.5F);
  const auto b = yolo_detection::decode(TensorView{cf.data(), {1, 6, 7}}, 0.5F);
  ASSERT_EQ(a.size(), b.size());
  for (std::size_t i = 0; i < a.size(); ++i) {
    EXPECT_EQ(a[i].class_id, b[i].class_id);
    EXPECT_EQ(a[i].box, b[i].box);
  }
}

TEST(Decode, ExpectedClassCountDisambiguatesLayout)
{
  // 2 anchors, 6 classes: [10, 2]. A size-based guess would pick the wrong axis.
  std::vector<std::vector<float>> anchors = {
    {10, 10, 4, 4, 0, 0, 0, 0, 0.9F, 0}, {30, 30, 4, 4, 0, 0, 0, 0, 0, 0.1F}};
  const auto data = channelsFirst(anchors);
  const TensorView view{data.data(), {1, 10, 2}};

  const auto dets = yolo_detection::decode(view, 0.5F, 6);
  ASSERT_EQ(dets.size(), 1U);
  EXPECT_EQ(dets[0].class_id, 4);
  EXPECT_THROW(yolo_detection::decode(view, 0.5F, 5), std::invalid_argument);
}

TEST(Decode, RejectsEndToEndExportWithTooFewChannels)
{
  const std::vector<float> data(4 * 10, 0.F);
  EXPECT_THROW(
    yolo_detection::decode(TensorView{data.data(), {1, 4, 10}}, 0.5F), std::invalid_argument);
  EXPECT_THROW(
    yolo_detection::decode(TensorView{data.data(), {2, 2, 2, 5}}, 0.5F), std::invalid_argument);
}

TEST(Iou, KnownValues)
{
  EXPECT_FLOAT_EQ(yolo_detection::iou({0, 0, 10, 10}, {0, 0, 10, 10}), 1.F);
  EXPECT_FLOAT_EQ(yolo_detection::iou({0, 0, 10, 10}, {20, 20, 5, 5}), 0.F);
  EXPECT_NEAR(yolo_detection::iou({0, 0, 10, 10}, {5, 0, 10, 10}), 50.F / 150.F, 1e-6);
  EXPECT_FLOAT_EQ(yolo_detection::iou({0, 0, 0, 0}, {0, 0, 0, 0}), 0.F);
}

TEST(Nms, SuppressesOverlapsPerClassOnly)
{
  std::vector<Detection> c(4);
  c[0] = {{0, 0, 10, 10}, 0.9F, 0};
  c[1] = {{1, 1, 10, 10}, 0.8F, 0};    // overlaps c0, same class -> removed
  c[2] = {{1, 1, 10, 10}, 0.7F, 1};    // overlaps c0, other class -> kept
  c[3] = {{50, 50, 10, 10}, 0.6F, 0};  // no overlap -> kept

  const auto kept = yolo_detection::nonMaximumSuppression(c, 0.5F, 100, false);
  ASSERT_EQ(kept.size(), 3U);
  EXPECT_FLOAT_EQ(kept[0].score, 0.9F);
  EXPECT_FLOAT_EQ(kept[1].score, 0.7F);
  EXPECT_FLOAT_EQ(kept[2].score, 0.6F);

  const auto agnostic = yolo_detection::nonMaximumSuppression(c, 0.5F, 100, true);
  EXPECT_EQ(agnostic.size(), 2U);
}

TEST(Nms, SortsByScoreAndCapsCount)
{
  std::vector<Detection> c = {
    {{0, 0, 1, 1}, 0.2F, 0}, {{10, 0, 1, 1}, 0.9F, 0}, {{20, 0, 1, 1}, 0.5F, 0}};
  const auto kept = yolo_detection::nonMaximumSuppression(c, 0.5F, 2, false);
  ASSERT_EQ(kept.size(), 2U);
  EXPECT_FLOAT_EQ(kept[0].score, 0.9F);
  EXPECT_FLOAT_EQ(kept[1].score, 0.5F);
}

TEST(Unletterbox, RoundTripsAndClips)
{
  const cv::Mat img(1080, 1920, CV_8UC3, cv::Scalar::all(0));
  LetterboxInfo info;
  yolo_detection::letterbox(img, {640, 640}, info);

  // A box at (300, 300) in the original -> (100, 240) in network space.
  Detection d{{100.F, 240.F, 30.F, 20.F}, 0.9F, 0};
  Detection off_image{{-50.F, 0.F, 40.F, 100.F}, 0.8F, 0};  // fully in the padding
  const auto out = yolo_detection::unletterbox({d, off_image}, info);

  ASSERT_EQ(out.size(), 1U);
  EXPECT_NEAR(out[0].box.x, 300.F, 1e-3);
  EXPECT_NEAR(out[0].box.y, 300.F, 1e-3);
  EXPECT_NEAR(out[0].box.width, 90.F, 1e-3);
  EXPECT_NEAR(out[0].box.height, 60.F, 1e-3);

  Detection edge{{630.F, 250.F, 40.F, 40.F}, 0.9F, 0};  // runs off the right edge
  const auto clipped = yolo_detection::unletterbox({edge}, info);
  ASSERT_EQ(clipped.size(), 1U);
  EXPECT_NEAR(clipped[0].box.x + clipped[0].box.width, 1920.F, 1e-3);
}
