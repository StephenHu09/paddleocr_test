from paddleocr import PaddleOCR
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'  # 我的电脑因为报某些错误需要加上这个

# PaddleOCR 新版 API 使用方式
# 支持的多语言语种: ch, en, fr, german, korean, japan 等
ocr = PaddleOCR(
    ocr_version="PP-OCRv5",  # 使用 v3 版本（CPU 下最快）
    lang="ch",
    device="gpu",  # 使用 GPU（新版 API，替代 use_gpu=True）
    use_angle_cls=False,  # 是否使用角度分类器
    use_doc_orientation_classify=False,  # Disable doc orientation to keep original coordinates
    use_doc_unwarping=False,             # Disable doc unwarping to keep original coordinates
)

img_path = './4.png'

# 新版 API 使用 predict() 方法
result = ocr.predict(img_path)

# 解析结果
for page in result:
    rec_texts = page.get("rec_texts", [])
    rec_scores = page.get("rec_scores", [])
    rec_polys = page.get("rec_polys", [])

    for text, score, poly in zip(rec_texts, rec_scores, rec_polys):
        print(f"文本: {text}")
        print(f"置信度: {score:.2%}")
        print(f"坐标: {poly}")
        print("-" * 50)
