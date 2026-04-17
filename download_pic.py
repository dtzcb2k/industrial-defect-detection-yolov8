import gdown
import zipfile
import os

# 經由roboflow處理過的資料集，共700份圖片
URL = "https://drive.google.com/uc?export=download&id=1cHQ7yLwtCcpBrbwWg1AGP_GfQR8OyOl6"
# URL = "https://drive.google.com/uc?id=12V6o9F3dE_WsJ3wQnste-Q1fiDf3zFTa"
ZIP_NAME = "dataset417.zip"
EXTRACT_DIR = "dataset417"

# 下載（自動處理 confirm / redirect / cookie）
gdown.download(URL, ZIP_NAME, quiet=False)

# 解壓
print("Unzipping...")
with zipfile.ZipFile(ZIP_NAME, 'r') as zip_ref:
    zip_ref.extractall(EXTRACT_DIR)

print("Done!")