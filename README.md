# yolov11_detection

[![CI](https://github.com/Ssnrgz/yolov11_detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Ssnrgz/yolov11_detection/actions/workflows/ci.yml)
![ROS 1 Noetic](https://img.shields.io/badge/ROS%201-Noetic-22314E?logo=ros)
![ROS 2 Humble](https://img.shields.io/badge/ROS%202-Humble-22314E?logo=ros)
![C++17](https://img.shields.io/badge/C%2B%2B-17-00599C?logo=cplusplus)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Tek kaynak koddan hem ROS 1 Noetic hem ROS 2 Humble** için YOLO11 nesne tespiti.
Kamera görüntüsünü alır, `vision_msgs/Detection2DArray` yayınlar; isteğe bağlı olarak kutuların
çizildiği görüntüyü de yayınlar.

*English summary at the [end of this file](#english-summary).*

![Gazebo'da trafik levhası tespiti (v1, Noetic)](docs/gazebo_noetic_v1.png)

---

## Mimari

```
                 ┌──────────────── yolo_detection_core (ROS'tan bağımsız, C++17) ───────────────┐
 sensor_msgs/    │  letterbox ─► toBlob ─► InferenceBackend ─► decode ─► NMS ─► unletterbox ─►  │  vision_msgs/
 Image ─► node ─►│                          ├─ ONNX Runtime (CPU/CUDA)          sınıf filtresi  │─► Detection2DArray
 (ROS 1 / ROS 2) │                          └─ OpenCV DNN   (CPU/CUDA)                          │   + annotated_image
                 └───────────────────────────────────────────────────────────────────────────────┘
```

| Katman | Dosya | Görev |
| --- | --- | --- |
| Çekirdek | `src/core/processing.cpp` | Letterbox, YOLO11 çıktı çözümleme, NMS, koordinatları geri dönüştürme |
| Çekirdek | `src/core/detector.cpp` | Uçtan uca işlem hattı, etiket/sınıf filtresi, zamanlama, çizim |
| Backend | `src/core/onnxruntime_backend.cpp`, `opencv_dnn_backend.cpp` | Ağı çalıştırma (arayüz: `backend.hpp`) |
| ROS 1 | `src/ros1/yolo_detection_node.cpp` | `roscpp` sarmalayıcı |
| ROS 2 | `src/ros2/yolo_detection_node.cpp` | `rclcpp` **component** (kamera sürücüsüyle aynı süreçte çalışabilir) |
| Ortak | `include/yolo_detection/ros_conversions.hpp` | İki ROS sürümündeki farklı `vision_msgs` alanlarını derleme zamanında seçen şablonlar |

### Tasarım kararları

- **ROS'tan bağımsız çekirdek:** Algoritma tek yerde yazıldı, iki düğüm yalnızca ince birer
  sarmalayıcı. Böylece çekirdek ROS kurulmadan derlenip test edilebiliyor.
- **Tek paket, iki derleme sistemi:** `package.xml` format 3 ve `$ROS_VERSION` koşulları
  (REP 149) kullanılıyor. `CMakeLists.txt` aynı ortam değişkenine göre catkin, ament ya da
  ROS'suz (standalone) modda derleniyor.
- **Değiştirilebilir backend:** ONNX Runtime, YOLO11'in tüm operatörlerini destekliyor.
  OpenCV DNN ek bağımlılık istemiyor ama YOLO11 için OpenCV ≥ 4.7 gerekiyor. Noetic 4.2 ile
  geldiği için orada ONNX Runtime önerilir. `backend: auto`, ONNX Runtime varsa onu seçer.
- **En-boy oranı korunur:** Görüntü modelin eğitildiği şekilde letterbox'lanır (gri dolgu),
  kutular orijinal piksel koordinatlarına geri çevrilir. v1'deki 720×480'e ezme ve
  IoU = 0.9 hataları giderildi.
- **Erken ve anlaşılır hata:** Model ya da etiket dosyası eksikse, sınıf adı yanlış yazılmışsa
  (`allowed_classes`) veya etiket sayısı modelle uyuşmuyorsa düğüm açık bir mesajla durur.
  Her karede sessizce hata basmaz.
- **Gerçek zaman:** Yalnızca en yeni kare işlenir (kuyruk 1 / sensor-data QoS). Çizim yalnızca
  `annotated_image`'a abone olan biri varsa yapılır.

## Kurulum

### 1. Bağımlılıklar

```bash
# Çalışma alanınızın src/ klasöründe
git clone https://github.com/Ssnrgz/yolov11_detection.git
cd .. && rosdep install --from-paths src --ignore-src -y
```

ONNX Runtime (önerilir, özellikle Noetic'te):
[resmi sürümlerden](https://github.com/microsoft/onnxruntime/releases) `onnxruntime-linux-<arch>-<sürüm>.tgz`
indirip açın ve derlemeden önce `export ONNXRUNTIME_ROOT=/indirdiğiniz/klasör` yapın.
Bulunamazsa paket yalnızca OpenCV DNN ile derlenir ve CMake bunu uyarı olarak bildirir.

### 2. Derleme

| ROS 1 Noetic | ROS 2 Humble |
| --- | --- |
| `source /opt/ros/noetic/setup.bash`<br>`catkin_make` (veya `catkin build`)<br>`source devel/setup.bash` | `source /opt/ros/humble/setup.bash`<br>`colcon build`<br>`source install/setup.bash` |

Docker ile (her iki dağıtım, ONNX Runtime dahil):

```bash
docker build -f docker/Dockerfile --build-arg ROS_DISTRO=humble -t yolo_detection:humble .
docker build -f docker/Dockerfile --build-arg ROS_DISTRO=noetic -t yolo_detection:noetic .
```

### 3. Model

```bash
pip install ultralytics
yolo export model=best.pt format=onnx imgsz=640 opset=12   # nms=False (varsayılan) olmalı
cp best.onnx yolo_detection/models/model.onnx
cp yolo_detection/models/labels.example.txt yolo_detection/models/labels.txt   # sınıf adlarını eğitim sırasıyla yazın
```

### 4. Çalıştırma

```bash
# ROS 1
roslaunch yolo_detection yolo_detection.launch image_topic:=/camera/image_raw
# ROS 2
ros2 launch yolo_detection yolo_detection.launch.py image_topic:=/camera/image_raw
```

Farklı dosya yolları için launch'a `model_path:=... labels_path:=...` argümanlarını verin.

## Topic'ler

| Yön | Topic | Tip |
| --- | --- | --- |
| Girdi | `image_topic` parametresi (varsayılan `/camera/image_raw`) | `sensor_msgs/Image` (rgb8, bgr8, mono8, bgra8…) |
| Çıktı | `~detections` | `vision_msgs/Detection2DArray` (girdi görüntüsünün `header`'ı ile) |
| Çıktı | `~annotated_image` | `sensor_msgs/Image` (yalnızca abone varsa üretilir) |

> **Sınıf kimliği:** ROS 2'de `results[].hypothesis.class_id` sınıf **adını** taşır.
> Noetic'teki `vision_msgs` sürümünde bu alan sayısaldır (`results[].id`); sınıf adı etiket
> dosyasındaki sıradan bulunur.

## Parametreler

Her iki sürümde adlar ve anlamlar aynı: `config/params_ros1.yaml`, `config/params_ros2.yaml`.

| Parametre | Varsayılan | Açıklama |
| --- | --- | --- |
| `model_path` | *(zorunlu)* | ONNX model dosyası |
| `labels_path` | *(zorunlu)* | Satır başına bir sınıf adı; `#` ile başlayan satırlar yorum |
| `image_topic` | `/camera/image_raw` | Kamera topic'i |
| `image_transport` | `raw` | `raw` veya `compressed` |
| `backend` | `auto` | `auto`, `onnxruntime`, `opencv` |
| `use_gpu` | `false` | CUDA kullan; seçilen backend CUDA'sızsa uyarı verip CPU'ya düşer |
| `input_size` | `[640, 640]` | Yalnızca dinamik girişli modeller ve OpenCV DNN için |
| `num_threads` | `0` | ONNX Runtime iş parçacığı sayısı (0 = varsayılan) |
| `score_threshold` | `0.5` | Minimum güven skoru |
| `iou_threshold` | `0.45` | NMS örtüşme eşiği |
| `max_detections` | `100` | Kare başına en fazla tespit |
| `class_agnostic_nms` | `false` | NMS'i sınıflar arası uygula |
| `allowed_classes` | tümü | Yalnızca bu sınıfları yayınla, ör. `[stop, yield]` |
| `show_window` | `false` | OpenCV penceresi (ekransız robotlarda kapalı tutun) |

## Testler

```bash
# ROS gerekmeden (yalnızca çekirdek)
cmake -S yolo_detection -B build -DYOLO_STANDALONE=ON && cmake --build build -j && ctest --test-dir build
# ROS 2
colcon test --packages-select yolo_detection && colcon test-result --verbose
# ROS 1
catkin_make run_tests && catkin_test_results build/test_results
```

Testler şunları kapsıyor:
- Letterbox ve blob dönüşümü.
- Her iki tensör düzeninde çözümleme.
- NMS: sınıf bazlı ve sınıflar arası.
- Koordinatların geri dönüşümü ve kırpılması.
- Sınıf filtresi ile etiket ve model uyuşmazlığı hataları.
- Noetic ve Humble `vision_msgs` düzenlerine dönüşüm.
- Derlenen her backend'in gerçek bir ONNX dosyası üzerinde çalıştırılması. Model,
  `test/make_tiny_onnx.py` ile elle üretilmiş 379 baytlık bir dosya.

GitHub Actions her push'ta şunları çalıştırır:
- Çekirdek: ONNX Runtime ile ve onsuz.
- Paket: Noetic'te catkin ile, Humble'da colcon ile.

## Yol haritası

- [ ] Jetson için TensorRT execution provider ve FP16
- [ ] ROS 1 nodelet sürümü
- [ ] Rosbag ile tekrarlanabilir performans ölçümü (FPS, gecikme)

---

## English summary

YOLO11 object detection for **ROS 1 Noetic and ROS 2 Humble from one source tree**.

- **Shared core:** The detection pipeline (letterbox, decoding, NMS, inverse mapping) lives in a
  ROS-independent C++17 core. It runs on ONNX Runtime or OpenCV DNN and is covered by unit tests.
- **Thin ROS wrappers:** Each node only adapts the core. Both publish
  `vision_msgs/Detection2DArray` and, when someone subscribes, an annotated image.
- **One package, three build modes:** `$ROS_VERSION` selects catkin, ament or a plain CMake
  build. The plain build needs no ROS.
- **CI:** Builds and tests the core with and without ONNX Runtime, the package on Noetic with
  catkin, and on Humble with colcon.

## Lisans

[MIT](LICENSE)
