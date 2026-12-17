# ROS 2 Humble:  ros2 launch yolo_detection yolo_detection.launch.py model_path:=... labels_path:=...
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    share = get_package_share_directory('yolo_detection')
    args = [
        DeclareLaunchArgument('model_path', default_value=os.path.join(share, 'models', 'model.onnx')),
        DeclareLaunchArgument('labels_path', default_value=os.path.join(share, 'models', 'labels.txt')),
        DeclareLaunchArgument('image_topic', default_value='/camera/image_raw'),
        DeclareLaunchArgument('params_file', default_value=os.path.join(share, 'config', 'params_ros2.yaml')),
    ]
    node = Node(
        package='yolo_detection',
        executable='yolo_detection_node',
        name='yolo_detection',
        output='screen',
        parameters=[
            LaunchConfiguration('params_file'),
            {
                'model_path': LaunchConfiguration('model_path'),
                'labels_path': LaunchConfiguration('labels_path'),
                'image_topic': LaunchConfiguration('image_topic'),
            },
        ],
    )
    return LaunchDescription(args + [node])
