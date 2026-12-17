# models/

Bu klasöre kendi modelinizi koyun (git'e eklenmez, bkz. `.gitignore`):

| Dosya | İçerik |
| --- | --- |
| `model.onnx` | `yolo export model=best.pt format=onnx imgsz=640 opset=12` çıktısı (**nms=False**, varsayılan) |
| `labels.txt` | Her satırda bir sınıf adı, eğitimdeki sırayla (`labels.example.txt` dosyasını kopyalayın) |

Başka bir yol kullanmak için launch argümanlarını verin: `model_path:=/yol/model.onnx labels_path:=/yol/labels.txt`.
