import cv2
from ultralytics import YOLO
from pathlib import Path

base_path = Path(__file__).resolve().parent
model = YOLO(f'{base_path}/runs/detect/train/weights/best.pt')

ROI_dir = base_path / "dataset/ROI"
ROI_dir.mkdir(exist_ok=True)

input_dir = base_path /"dataset/dataset512/train/images"
output_dir = base_path /"dataset/ROI/boxing512"
output_dir.mkdir(exist_ok=True)

img_id = 0

for img_path in Path(input_dir).glob("*.jpg"):
    img = cv2.imread(str(img_path))
    results = model(img)[0]

    for box in results.boxes.xyxy:
        x1, y1, x2, y2 = map(int, box)

        crop = img[y1:y2, x1:x2]
        cv2.imwrite(f"{output_dir}/screw_{img_id}.jpg", crop)
        img_id += 1