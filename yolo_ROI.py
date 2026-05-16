import cv2
import numpy as np
from ultralytics import YOLO
from pathlib import Path


base_path = Path(__file__).resolve().parent
model = YOLO(f'{base_path}/runs/detect/train/weights/best.pt')

ROI_dir = base_path / "dataset/ROI"
ROI_dir.mkdir(exist_ok=True)

TARGET_SIZE = (224, 224)
NEUTRAL_BG  = (114, 114, 114)  # ImageNet 灰，對 PatchCore 干擾最小
PAD_RATIO   = 0.15             # YOLO 框外額外擴充 15%，保留邊角裂痕


# ── 工具函式 ──────────────────────────────────────────────────────────────────

def clahe_normalize(img: np.ndarray) -> np.ndarray:
    """CLAHE 光照正規化，強化螺絲紋路細節。"""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def letterbox_resize(img: np.ndarray,
                     target_size: tuple = (224, 224),
                     bg_color: tuple = (114, 114, 114)) -> np.ndarray:
    """
    等比例縮放後置中，多餘區域填灰色。
    螺絲不會被拉伸變形。
    """
    h, w   = img.shape[:2]
    tw, th = target_size
    scale  = min(tw / w, th / h)
    nw     = int(w * scale)
    nh     = int(h * scale)

    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas  = np.full((th, tw, 3), bg_color, dtype=np.uint8)
    x_off   = (tw - nw) // 2
    y_off   = (th - nh) // 2
    canvas[y_off:y_off + nh, x_off:x_off + nw] = resized
    return canvas


def process_roi(crop: np.ndarray) -> np.ndarray:
    """
    ROI 處理流程：
      1. CLAHE 光照正規化
      2. Letterbox resize 到 224x224
    """
    crop = clahe_normalize(crop)
    crop = letterbox_resize(crop, target_size=TARGET_SIZE, bg_color=NEUTRAL_BG)
    return crop


# ── 主流程 ────────────────────────────────────────────────────────────────────

def process_directory(input_dir: Path, output_dir: Path,
                      yolo_model: YOLO, start_id: int = 0) -> int:
    output_dir.mkdir(parents=True, exist_ok=True)
    img_id    = start_id
    img_paths = (list(input_dir.glob("*.jpg")) +
                 list(input_dir.glob("*.png")))

    if not img_paths:
        print(f"[WARN] 找不到圖片：{input_dir}")
        return img_id

    for img_path in img_paths:
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"[WARN] 無法讀取：{img_path}")
            continue

        ih, iw = img.shape[:2]
        results = yolo_model(img, verbose=False)[0]

        if len(results.boxes) == 0:
            print(f"[WARN] 未偵測到螺絲：{img_path.name}")
            continue

        for box in results.boxes.xyxy:
            x1, y1, x2, y2 = map(int, box)

            # 往外擴充 PAD_RATIO，保留邊角裂痕細節
            bh, bw = y2 - y1, x2 - x1
            px = int(bw * PAD_RATIO)
            py = int(bh * PAD_RATIO)
            x1p = max(x1 - px, 0)
            y1p = max(y1 - py, 0)
            x2p = min(x2 + px, iw)
            y2p = min(y2 + py, ih)

            crop = img[y1p:y2p, x1p:x2p]
            if crop.size == 0:
                continue

            processed = process_roi(crop)

            out_path = output_dir / f"screw_{img_id}.jpg"
            cv2.imwrite(str(out_path), processed,
                        [cv2.IMWRITE_JPEG_QUALITY, 95])
            img_id += 1

    print(f"[OK] {input_dir.name} → {img_id - start_id} 張")
    return img_id


if __name__ == "__main__":
    img_id = 0

    # 1. 異常資料
    img_id = process_directory(
        input_dir  = base_path / "dataset/dataset515defect/train/images",
        output_dir = ROI_dir / "boxing515Z",
        yolo_model = model,
        start_id   = img_id,
    )

    # 2. 正常訓練資料
    img_id = process_directory(
        input_dir  = base_path / "dataset/dataset513/train/images",
        output_dir = ROI_dir / "boxing513/screw/train/good",
        yolo_model = model,
        start_id   = img_id,
    )

    # 3. 正常測試資料
    img_id = process_directory(
        input_dir  = base_path / "dataset/dataset513/test/images",
        output_dir = ROI_dir / "boxing513/screw/test/good",
        yolo_model = model,
        start_id   = img_id,
    )

    print(f"\n全部完成，總計 {img_id} 張 ROI 圖片")