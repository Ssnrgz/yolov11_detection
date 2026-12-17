// Copyright (c) 2026 Ssnrgz. MIT License.
//
// ROS 1 (Noetic) wrapper around yolo_detection::Detector. Same parameters,
// topics and behaviour as the ROS 2 node; only the middleware calls differ.
#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>
#include <opencv2/highgui.hpp>
#include <ros/ros.h>
#include <sensor_msgs/Image.h>
#include <vision_msgs/Detection2DArray.h>

#include "yolo_detection/detector.hpp"
#include "yolo_detection/ros_conversions.hpp"

namespace yolo_detection
{

class YoloDetectionNode
{
public:
  YoloDetectionNode(ros::NodeHandle & nh, ros::NodeHandle & pnh)
  : it_(nh), private_it_(pnh)
  {
    std::string image_topic;
    std::string transport;
    std::string model_path;
    std::string labels_path;
    std::string backend;
    pnh.param<std::string>("image_topic", image_topic, "/camera/image_raw");
    pnh.param<std::string>("image_transport", transport, "raw");
    pnh.param<std::string>("model_path", model_path, "");
    pnh.param<std::string>("labels_path", labels_path, "");
    pnh.param<std::string>("backend", backend, "auto");
    if (model_path.empty() || labels_path.empty()) {
      throw std::invalid_argument("parameters '~model_path' and '~labels_path' are required");
    }

    DetectorConfig config;
    config.backend.model_path = model_path;
    config.backend.type = parseBackendType(backend);
    pnh.param("use_gpu", config.backend.use_gpu, false);
    std::vector<int> input_size;
    pnh.param("input_size", input_size, std::vector<int>{640, 640});
    if (input_size.size() != 2 || input_size[0] <= 0 || input_size[1] <= 0) {
      throw std::invalid_argument("~input_size must be [width, height] with positive values");
    }
    config.backend.input_size = cv::Size(input_size[0], input_size[1]);
    pnh.param("num_threads", config.backend.num_threads, 0);
    config.backend.warn = [](const std::string & msg) {ROS_WARN_STREAM(msg);};

    double score_threshold = 0.5;
    double iou_threshold = 0.45;
    int max_detections = 100;
    pnh.param("score_threshold", score_threshold, score_threshold);
    pnh.param("iou_threshold", iou_threshold, iou_threshold);
    pnh.param("max_detections", max_detections, max_detections);
    if (max_detections <= 0) {
      throw std::invalid_argument("~max_detections must be positive");
    }
    config.postprocess.score_threshold = static_cast<float>(score_threshold);
    config.postprocess.iou_threshold = static_cast<float>(iou_threshold);
    config.postprocess.max_detections = static_cast<std::size_t>(max_detections);
    pnh.param("class_agnostic_nms", config.postprocess.class_agnostic_nms, false);
    pnh.param("allowed_classes", config.allowed_classes, std::vector<std::string>{});
    pnh.param("show_window", show_window_, false);

    config.labels = loadLabels(labels_path);
    detector_ = std::make_unique<Detector>(config);

    ROS_INFO(
      "backend: %s | input %dx%d | %zu classes | listening on %s (%s)",
      detector_->backendName().c_str(), detector_->inputSize().width,
      detector_->inputSize().height, detector_->labels().size(),
      image_topic.c_str(), transport.c_str());

    detections_pub_ = pnh.advertise<vision_msgs::Detection2DArray>("detections", 10);
    annotated_pub_ = private_it_.advertise("annotated_image", 1);
    // Queue size 1: always process the newest frame, never a backlog of stale ones.
    image_sub_ = it_.subscribe(
      image_topic, 1, &YoloDetectionNode::onImage, this,
      image_transport::TransportHints(transport));
  }

  ~YoloDetectionNode()
  {
    if (show_window_) {
      cv::destroyAllWindows();
    }
  }

private:
  void onImage(const sensor_msgs::ImageConstPtr & msg)
  {
    cv_bridge::CvImageConstPtr frame;
    try {
      frame = cv_bridge::toCvShare(msg, "bgr8");  // converts rgb8, mono8, bgra8, ...
    } catch (const cv_bridge::Exception & e) {
      ROS_ERROR_THROTTLE(5.0, "cv_bridge: %s", e.what());
      return;
    }

    std::vector<Detection> detections;
    try {
      detections = detector_->detect(frame->image);
    } catch (const ConfigurationError & e) {
      ROS_FATAL("%s", e.what());
      ros::shutdown();
      return;
    } catch (const std::exception & e) {
      ROS_ERROR_THROTTLE(5.0, "detection failed: %s", e.what());
      return;
    }

    detections_pub_.publish(
      ros_compat::toDetectionArray<vision_msgs::Detection2DArray>(
        msg->header, detections, *detector_));

    // Drawing costs CPU: only do it when someone is looking.
    if (show_window_ || annotated_pub_.getNumSubscribers() > 0) {
      cv::Mat canvas = frame->image.clone();
      drawDetections(canvas, detections, detector_->labels());
      if (annotated_pub_.getNumSubscribers() > 0) {
        annotated_pub_.publish(cv_bridge::CvImage(msg->header, "bgr8", canvas).toImageMsg());
      }
      if (show_window_) {
        cv::imshow("yolo_detection", canvas);
        cv::waitKey(1);
      }
    }

    reportStats();
  }

  void reportStats()
  {
    if (frames_ == 0 && inference_ms_sum_ == 0.0) {
      stats_start_ = std::chrono::steady_clock::now();  // window starts at the first frame
    }
    ++frames_;
    inference_ms_sum_ += detector_->lastTiming().inference_ms;
    const double elapsed =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - stats_start_).count();
    if (elapsed >= 5.0) {
      ROS_INFO("%.1f FPS | inference %.1f ms avg", frames_ / elapsed, inference_ms_sum_ / frames_);
      frames_ = 0;
      inference_ms_sum_ = 0.0;
    }
  }

  image_transport::ImageTransport it_;
  image_transport::ImageTransport private_it_;
  std::unique_ptr<Detector> detector_;
  ros::Publisher detections_pub_;
  image_transport::Publisher annotated_pub_;
  image_transport::Subscriber image_sub_;
  bool show_window_{false};
  std::chrono::steady_clock::time_point stats_start_;
  int frames_{0};
  double inference_ms_sum_{0.0};
};

}  // namespace yolo_detection

int main(int argc, char ** argv)
{
  ros::init(argc, argv, "yolo_detection");
  ros::NodeHandle nh;
  ros::NodeHandle pnh("~");
  try {
    yolo_detection::YoloDetectionNode node(nh, pnh);
    ros::spin();
  } catch (const std::exception & e) {
    ROS_FATAL("yolo_detection: %s", e.what());
    return 1;
  }
  return 0;
}
