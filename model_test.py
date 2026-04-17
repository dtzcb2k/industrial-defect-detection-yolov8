from ultralytics import YOLO

# 載入剛才訓練好的最佳模型
model = YOLO('/mnt/2disk/antiz/桌面/project/yolo_baseline/runs/detect/train3/weights/best.pt')

# 進行預測
results = model.predict(source='你的測試圖片路徑.jpg', save=True, conf=0.5)