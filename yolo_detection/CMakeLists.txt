cmake_minimum_required(VERSION 3.10)
project(yolo_detection VERSION 2.0.0 LANGUAGES CXX)

# One package, three build modes, chosen from $ROS_VERSION (set by every ROS setup.bash):
#   1 -> catkin  (ROS 1 Noetic)     2 -> ament_cmake (ROS 2 Humble)
#   unset or -DYOLO_STANDALONE=ON  -> core library + unit tests only, no ROS
option(YOLO_STANDALONE "Build only the ROS-independent core and its tests" OFF)
option(YOLO_WITH_ONNXRUNTIME "Use ONNX Runtime if it is found" ON)
set(ONNXRUNTIME_ROOT "$ENV{ONNXRUNTIME_ROOT}" CACHE PATH "ONNX Runtime install prefix")

if(YOLO_STANDALONE OR NOT DEFINED ENV{ROS_VERSION})
  set(YOLO_BUILD_MODE "standalone")
elseif("$ENV{ROS_VERSION}" STREQUAL "1")
  set(YOLO_BUILD_MODE "ros1")
elseif("$ENV{ROS_VERSION}" STREQUAL "2")
  set(YOLO_BUILD_MODE "ros2")
else()
  message(FATAL_ERROR "Unsupported ROS_VERSION='$ENV{ROS_VERSION}'")
endif()
message(STATUS "yolo_detection: build mode = ${YOLO_BUILD_MODE}")

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(OpenCV REQUIRED COMPONENTS core imgproc dnn highgui)
message(STATUS "yolo_detection: OpenCV ${OpenCV_VERSION}")

# ---------------------------------------------------------------- ONNX Runtime
set(YOLO_HAS_ONNXRUNTIME OFF)
if(YOLO_WITH_ONNXRUNTIME)
  find_path(ONNXRUNTIME_INCLUDE_DIR onnxruntime_cxx_api.h
    HINTS ${ONNXRUNTIME_ROOT}/include /usr/local/onnxruntime/include
    PATH_SUFFIXES onnxruntime onnxruntime/core/session)
  find_library(ONNXRUNTIME_LIBRARY onnxruntime
    HINTS ${ONNXRUNTIME_ROOT}/lib /usr/local/onnxruntime/lib)
  if(ONNXRUNTIME_INCLUDE_DIR AND ONNXRUNTIME_LIBRARY)
    set(YOLO_HAS_ONNXRUNTIME ON)
    message(STATUS "yolo_detection: ONNX Runtime ${ONNXRUNTIME_LIBRARY}")
  else()
    message(WARNING
      "yolo_detection: ONNX Runtime not found, only the OpenCV DNN backend will be built. "
      "Set ONNXRUNTIME_ROOT to enable it.")
  endif()
endif()

# ------------------------------------------------------------- core library
# Static and position-independent: linked into the ROS 1 executable and into the
# ROS 2 component (a shared library), with no extra library to install.
add_library(yolo_detection_core STATIC
  src/core/processing.cpp
  src/core/detector.cpp
  src/core/backend_factory.cpp
  src/core/opencv_dnn_backend.cpp)
set_target_properties(yolo_detection_core PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(yolo_detection_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_include_directories(yolo_detection_core SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS})
target_link_libraries(yolo_detection_core PUBLIC ${OpenCV_LIBS})
if(YOLO_HAS_ONNXRUNTIME)
  target_sources(yolo_detection_core PRIVATE src/core/onnxruntime_backend.cpp)
  target_compile_definitions(yolo_detection_core PRIVATE YOLO_DETECTION_HAS_ONNXRUNTIME)
  target_include_directories(yolo_detection_core SYSTEM PRIVATE ${ONNXRUNTIME_INCLUDE_DIR})
  target_link_libraries(yolo_detection_core PRIVATE ${ONNXRUNTIME_LIBRARY})
endif()

set(YOLO_TEST_SOURCES
  test/test_processing.cpp
  test/test_detector.cpp
  test/test_ros_conversions.cpp
  test/test_backends.cpp)
set(YOLO_TEST_DEFINITIONS YOLO_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/test/data")

# ===================================================================== ROS 1
if(YOLO_BUILD_MODE STREQUAL "ros1")
  find_package(catkin REQUIRED COMPONENTS
    roscpp sensor_msgs vision_msgs cv_bridge image_transport)
  catkin_package(CATKIN_DEPENDS roscpp sensor_msgs vision_msgs cv_bridge image_transport)

  add_executable(yolo_detection_node src/ros1/yolo_detection_node.cpp)
  target_include_directories(yolo_detection_node SYSTEM PRIVATE ${catkin_INCLUDE_DIRS})
  target_link_libraries(yolo_detection_node yolo_detection_core ${catkin_LIBRARIES})
  add_dependencies(yolo_detection_node ${catkin_EXPORTED_TARGETS})

  install(TARGETS yolo_detection_node
    RUNTIME DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION})
  install(DIRECTORY launch config models
    DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION})

  if(CATKIN_ENABLE_TESTING)
    catkin_add_gtest(yolo_detection_tests ${YOLO_TEST_SOURCES})
    if(TARGET yolo_detection_tests)  # catkin skips the target when gtest is missing
      # Unlike ament_add_gtest, catkin_add_gtest does not provide main().
      target_link_libraries(yolo_detection_tests yolo_detection_core ${GTEST_MAIN_LIBRARIES})
      target_compile_definitions(yolo_detection_tests PRIVATE ${YOLO_TEST_DEFINITIONS})
    endif()
  endif()

# ===================================================================== ROS 2
elseif(YOLO_BUILD_MODE STREQUAL "ros2")
  find_package(ament_cmake REQUIRED)
  find_package(rclcpp REQUIRED)
  find_package(rclcpp_components REQUIRED)
  find_package(sensor_msgs REQUIRED)
  find_package(vision_msgs REQUIRED)
  find_package(cv_bridge REQUIRED)
  find_package(image_transport REQUIRED)

  add_library(yolo_detection_component SHARED src/ros2/yolo_detection_node.cpp)
  ament_target_dependencies(yolo_detection_component
    rclcpp rclcpp_components sensor_msgs vision_msgs cv_bridge image_transport)
  target_link_libraries(yolo_detection_component yolo_detection_core)
  rclcpp_components_register_node(yolo_detection_component
    PLUGIN "yolo_detection::YoloDetectionNode"
    EXECUTABLE yolo_detection_node)

  install(TARGETS yolo_detection_component
    ARCHIVE DESTINATION lib
    LIBRARY DESTINATION lib
    RUNTIME DESTINATION bin)
  install(DIRECTORY launch config models
    DESTINATION share/${PROJECT_NAME})

  if(BUILD_TESTING)
    find_package(ament_cmake_gtest REQUIRED)
    ament_add_gtest(yolo_detection_tests ${YOLO_TEST_SOURCES})
    target_link_libraries(yolo_detection_tests yolo_detection_core)
    target_compile_definitions(yolo_detection_tests PRIVATE ${YOLO_TEST_DEFINITIONS})
  endif()

  ament_package()

# ================================================================ standalone
else()
  include(CTest)
  if(BUILD_TESTING)
    find_package(GTest REQUIRED)
    add_executable(yolo_detection_tests ${YOLO_TEST_SOURCES})
    target_link_libraries(yolo_detection_tests yolo_detection_core GTest::gtest GTest::gtest_main)
    target_compile_definitions(yolo_detection_tests PRIVATE ${YOLO_TEST_DEFINITIONS})
    include(GoogleTest)
    gtest_discover_tests(yolo_detection_tests)
  endif()
endif()
