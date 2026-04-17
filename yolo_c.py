from ultralytics import YOLO

# 1. 載入官方的預訓練模型 (中型尺寸 m)
# 這是一個具備基礎視覺能力，但還不認識螺絲瑕疵的模型
model = YOLO('yolov8m.pt') 

# 2. 開始訓練：把你的 Roboflow 資料餵給它
model.train(
    data='dataset417/data.yaml', # 指向你 Roboflow 下載的 yaml 檔
    epochs=100,                   # 訓練輪次
    imgsz=640,                    # 影像大小
    device=0                     # 使用 GPU (如果你有 NVIDIA 顯卡)
)