// Copyright (c) 2026 Ssnrgz. MIT License.
//
// ROS 2 (Humble) wrapper around yolo_detection::Detector, built as a component
// so it can run in the same process as a camera driver (zero-copy intra-process).
#include <chrono>
#include <memory>
#include <string>
#include <vector>

#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.hpp>
#include <opencv2/highgui.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_components/register_node_macro.hpp>
#include <sensor_msgs/msg/image.hpp>
#include <vision_msgs/msg/detection2_d_array.hpp>

#include "yolo_detection/detector.hpp"
#include "yolo_detection/ros_conversions.hpp"

namespace yolo_detection
{

class YoloDetectionNode : public rclcpp::Node
{
public:
  explicit YoloDetectionNode(const rclcpp::NodeOptions & options)
  : rclcpp::Node("yolo_detection", options)
  {
    const auto image_topic = declare_parameter<std::string>("image_topic", "/camera/image_raw");
    const auto transport = declare_parameter<std::string>("image_transport", "raw");
    const auto model_path = declare_parameter<std::string>("model_path", "");
    const auto labels_path = declare_parameter<std::string>("labels_path", "");

    DetectorConfig config;
    config.backend.model_path = model_path;
    config.backend.type = parseBackendType(declare_parameter<std::string>("backend", "auto"));
    config.backend.use_gpu = declare_parameter<bool>("use_gpu", false);
    const auto input_size = declare_parameter<std::vector<int64_t>>("input_size", {640, 640});
    if (input_size.size() != 2 || input_size[0] <= 0 || input_size[1] <= 0) {
      throw std::invalid_argument("input_size must be [width, height] with positive values");
    }
    config.backend.input_size =
      cv::Size(static_cast<int>(input_size[0]), static_cast<int>(input_size[1]));
    config.backend.num_threads = static_cast<int>(declare_parameter<int64_t>("num_threads", 0));
    config.backend.warn = [this](const std::string & msg) {RCLCPP_WARN(get_logger(), "%s", msg.c_str());};

    config.postprocess.score_threshold =
      static_cast<float>(declare_parameter<double>("score_threshold", 0.5));
    config.postprocess.iou_threshold =
      static_cast<float>(declare_parameter<double>("iou_threshold", 0.45));
    config.postprocess.max_detections =
      static_cast<std::size_t>(declare_parameter<int64_t>("max_detections", 100));
    config.postprocess.class_agnostic_nms = declare_parameter<bool>("class_agnostic_nms", false);
    config.allowed_classes =
      declare_parameter<std::vector<std::string>>("allowed_classes", std::vector<std::string>{});
    show_window_ = declare_parameter<bool>("show_window", false);

    if (model_path.empty() || labels_path.empty()) {
      throw std::invalid_argument("parameters 'model_path' and 'labels_path' are required");
    }
    config.labels = loadLabels(labels_path);
    detector_ = std::make_unique<Detector>(config);

    RCLCPP_INFO(
      get_logger(), "backend: %s | input %dx%d | %zu classes | listening on %s (%s)",
      detector_->backendName().c_str(), detector_->inputSize().width,
      detector_->inputSize().height, detector_->labels().size(),
      image_topic.c_str(), transport.c_str());

    detections_pub_ = create_publisher<vision_msgs::msg::Detection2DArray>(
      "~/detections", rclcpp::QoS(10));
    annotated_pub_ = image_transport::create_publisher(this, "~/annotated_image");
    // Sensor-data QoS: keep only the newest frame, never queue stale images.
    image_sub_ = image_transport::create_subscription(
      this, image_topic,
      [this](const sensor_msgs::msg::Image::ConstSharedPtr & msg) {onImage(msg);},
      transport, rmw_qos_profile_sensor_data);
  }

  ~YoloDetectionNode() override
  {
    if (show_window_) {
      cv::destroyAllWindows();
    }
  }

private:
  void onImage(const sensor_msgs::msg::Image::ConstSharedPtr & msg)
  {
    cv_bridge::CvImageConstPtr frame;
    try {
      frame = cv_bridge::toCvShare(msg, "bgr8");  // converts rgb8, mono8, bgra8, ...
    } catch (const cv_bridge::Exception & e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "cv_bridge: %s", e.what());
      return;
    }

    std::vector<Detection> detections;
    try {
      detections = detector_->detect(frame->image);
    } catch (const ConfigurationError & e) {
      RCLCPP_FATAL(get_logger(), "%s", e.what());
      rclcpp::shutdown();
      return;
    } catch (const std::exception & e) {
      RCLCPP_ERROR_THROTTLE(get_logger(), *get_clock(), 5000, "detection failed: %s", e.what());
      return;
    }

    detections_pub_->publish(
      ros_compat::toDetectionArray<vision_msgs::msg::Detection2DArray>(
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
      RCLCPP_INFO(
        get_logger(), "%.1f FPS | inference %.1f ms avg", frames_ / elapsed,
        inference_ms_sum_ / frames_);
      frames_ = 0;
      inference_ms_sum_ = 0.0;
    }
  }

  std::unique_ptr<Detector> detector_;
  rclcpp::Publisher<vision_msgs::msg::Detection2DArray>::SharedPtr detections_pub_;
  image_transport::Publisher annotated_pub_;
  image_transport::Subscriber image_sub_;
  bool show_window_{false};
  std::chrono::steady_clock::time_point stats_start_;
  int frames_{0};
  double inference_ms_sum_{0.0};
};

}  // namespace yolo_detection

RCLCPP_COMPONENTS_REGISTER_NODE(yolo_detection::YoloDetectionNode)
