"""GPU 版本的 OCR 测试脚本，输出格式与 ocr_service.py 一致
使用方式：
    python ocr_gpu.py
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np
from paddleocr import PaddleOCR

os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

Polygon = Sequence[Tuple[float, float]]


@dataclass
class RecognizedLine:
    text: str
    confidence: float
    bounding_box: Polygon


def save_results_to_json(lines: List[RecognizedLine], output_path: str | Path) -> None:
    """保存识别结果为 JSON 文件"""
    path = Path(output_path).expanduser().resolve()
    payload = [asdict(line) for line in lines]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_visualized_image(
    lines: List[RecognizedLine],
    image_path: str | Path,
    output_path: str | Path
) -> None:
    """绘制标注框并保存图片"""
    img = cv2.imread(str(Path(image_path).resolve()))
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")

    for line in lines:
        box = np.array(line.bounding_box, dtype=np.int32).reshape((-1, 1, 2))
        cv2.polylines(img, [box], isClosed=True, color=(0, 255, 0), thickness=2)

    output_file = Path(output_path).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_file), img)


def format_result_lines(lines: List[RecognizedLine]) -> str:
    """格式化输出结果"""
    segments = []
    for index, line in enumerate(lines, start=1):
        segments.append(
            f"[{index:02d}] score={line.confidence:.2%} text='{line.text}' box={list(line.bounding_box)}"
        )
    return "\n".join(segments)


# ==================== 主程序 ====================
if __name__ == "__main__":
    # 配置参数
    IMAGE_PATH = './pic/4.png'
    JSON_OUTPUT = './result/test_gpu.json'
    VISUAL_OUTPUT = './result/test_gpu_visual.jpg'
    OCR_VERSION = "PP-OCRv5"  # PP-OCRv3/v4/v5
    USE_GPU = True

    print(f"初始化 PaddleOCR (版本: {OCR_VERSION}, 设备: {'GPU' if USE_GPU else 'CPU'})...")
    start_time = time.perf_counter()

    # 初始化 OCR 引擎
    ocr = PaddleOCR(
        ocr_version=OCR_VERSION,
        lang="ch",
        device="gpu" if USE_GPU else "cpu",
        use_doc_orientation_classify=False,  # 禁用文档方向分类以保持原始坐标
        use_doc_unwarping=False,             # 禁用文档去畸变以保持原始坐标
        use_textline_orientation=False,      # 禁用文本行方向
    )
    init_time = time.perf_counter() - start_time
    print(f"模型初始化耗时: {init_time:.2f}s")

    # OCR 识别
    print(f"\n开始识别图片: {IMAGE_PATH}")
    ocr_start = time.perf_counter()
    result = ocr.predict(IMAGE_PATH)
    ocr_time = time.perf_counter() - ocr_start
    print(f"OCR 识别耗时: {ocr_time:.2f}s")

    # 解析结果
    lines: List[RecognizedLine] = []
    for page in result:
        rec_texts = page.get("rec_texts", [])
        rec_scores = page.get("rec_scores", [])
        rec_polys = page.get("rec_polys", [])

        for text, score, poly in zip(rec_texts, rec_scores, rec_polys):
            lines.append(
                RecognizedLine(
                    text=text,
                    confidence=float(score),
                    bounding_box=tuple(tuple(map(float, point)) for point in poly),
                )
            )

    # 输出识别结果
    print("\n" + "=" * 60)
    print("识别结果:")
    print("=" * 60)
    print(format_result_lines(lines))

    # 保存 JSON 文件
    save_results_to_json(lines, JSON_OUTPUT)
    print(f"\n✓ JSON 结果已保存: {JSON_OUTPUT}")

    # 保存可视化图片
    save_visualized_image(lines, IMAGE_PATH, VISUAL_OUTPUT)
    print(f"✓ 可视化图片已保存: {VISUAL_OUTPUT}")

    print(f"\n总耗时: {time.perf_counter() - start_time:.2f}s")
    print("=" * 60)
