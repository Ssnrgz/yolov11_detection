# yolov11_detection

ROS 1 Noetic üzerinde, ONNX Runtime ile çalışan C++17 YOLOv11 nesne (tabela) tespit düğümü.
*A C++17 YOLOv11 object (traffic sign) detection node for ROS 1 Noetic, using ONNX Runtime.*

![Örnek çıktı](test.png)

## Topic'ler / Topics

| Yön | Topic | Tip |
| :-- | :-- | :-- |
| Giriş / in | `~image_topic` (varsayılan `/camera/image_raw`) | `sensor_msgs/Image` |
| Çıkış / out | `~detections` | `vision_msgs/Detection2DArray` |

Kutular kaynak görüntünün piksel koordinatlarındadır. `results[0].id`, etiket dosyasındaki satır numarasıdır (0'dan başlar). Tespit yoksa boş dizi yayınlanır.
*Boxes are in source-image pixels; `results[0].id` is the zero-based line in the label file. An empty array means nothing was detected.*

## Parametreler / Parameters

| Parametre | Varsayılan | Açıklama |
| :-- | :-- | :-- |
| `model_path` | zorunlu / required | `.onnx` modeli |
| `labels_path` | `models/etiket.txt` (launch) | Her satırda bir sınıf adı |
| `use_gpu` | `false` (launch) | CUDA ile çıkarım |
| `min_confidence` | `0.5` | Güven eşiği |
| `iou_threshold` | `0.45` | NMS IoU eşiği |
| `enable_debug_window` | `true` | OpenCV penceresi (launch: `debug_window`) |

## Kurulum / Build

Gerekenler: ROS Noetic, `ros-noetic-vision-msgs`, OpenCV 4, [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases).

```bash
# yolo_detection klasörünü catkin workspace'inizin src/ dizinine koyun
catkin_make -DONNXRUNTIME_ROOT_DIR=/usr/local/onnxruntime
source devel/setup.bash
```

## Çalıştırma / Run

`models/etiket.txt` dosyasına kendi sınıflarınızı yazın, ardından:

```bash
roslaunch yolo_detection detection.launch model_path:=/path/to/best.onnx image_topic:=/camera/image_raw
```

## Kaynak ve lisans / Credits and license

`include/tools/` altındaki çıkarım kodu (`YOLO11.hpp` ve yardımcı başlıklar), Abdalrahman M. Amer ve katkıcıların [YOLOs-CPP](https://github.com/Geekgineer/YOLOs-CPP) projesinden alınmış ve uyarlanmıştır. ROS düğümü (`src/yolov11_detection.cpp`) bu projeye aittir. Depo, YOLOs-CPP ile uyumlu olarak **AGPL-3.0** ile lisanslıdır.

*The inference code in `include/tools/` is adapted from [YOLOs-CPP](https://github.com/Geekgineer/YOLOs-CPP) by Abdalrahman M. Amer and contributors. The ROS node is original to this project. Licensed under **AGPL-3.0**.*
