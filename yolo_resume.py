from ultralytics import YOLO

# 載入上次練到一半或練完的模型
# 將已經訓練過的模型接續訓練
model = YOLO('/home/antiz/project/yolo_baseline/runs/detect/train4/weights/last.pt')

# 接續訓練
model.train(resume=True)