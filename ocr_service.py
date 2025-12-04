"""Local PaddleOCR wrapper for single-image text recognition.

Usage example:
    python ocr_service.py --image path/to/photo.jpg --json-output result.json --visual-output result_visual.jpg

# 使用v3推理，速度快
    python ocr_service.py --image path/to/photo.jpg --ocr-version PP-OCRv3 --json-output result.json --visual-output result_visual.jpg

"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

import cv2
import numpy as np
from paddleocr import PaddleOCR


Polygon = Sequence[Tuple[float, float]]


@dataclass
class RecognizedLine:
    text: str
    confidence: float
    bounding_box: Polygon


class PaddleOcrService:
    def __init__(self, *, language_code: str = "ch", use_gpu: bool = False, ocr_version: str = "PP-OCRv5") -> None:
        paddle_kwargs: dict[str, object] = {
            "lang": language_code,
            "ocr_version": ocr_version,             # PP-OCRv3/v4/v5 (default uses server models)
            "use_doc_orientation_classify": False,  # Disable doc orientation to keep original coordinates
            "use_doc_unwarping": False,             # Disable doc unwarping to keep original coordinates
            "use_textline_orientation": False,      # Disable textline orientation
            "device": "gpu" if use_gpu else "cpu",  # GPU or CPU device
            "enable_mkldnn": not use_gpu,           # Enable Intel MKL-DNN acceleration (CPU only)
            "cpu_threads": 4,                       # Number of CPU threads (CPU only)
        }

        self._ocr_engine = PaddleOCR(**paddle_kwargs)

    def recognize_image(self, image_path: str | Path) -> List[RecognizedLine]:
        resolved_path = Path(image_path).expanduser().resolve()
        if not resolved_path.exists():
            raise FileNotFoundError(f"Image file not found: {resolved_path}")
        if resolved_path.is_dir():
            raise IsADirectoryError(f"Expected an image file but got directory: {resolved_path}")

        ocr_result = self._ocr_engine.predict(str(resolved_path))
        return self._convert_result(ocr_result)

    @staticmethod
    def _convert_result(raw_result: list) -> List[RecognizedLine]:
        parsed: List[RecognizedLine] = []
        for page in raw_result:
            rec_texts = page.get("rec_texts", [])
            rec_scores = page.get("rec_scores", [])
            rec_polys = page.get("rec_polys", [])

            for text, score, poly in zip(rec_texts, rec_scores, rec_polys):
                parsed.append(
                    RecognizedLine(
                        text=text,
                        confidence=float(score),
                        bounding_box=tuple(tuple(map(float, point)) for point in poly),
                    )
                )
        return parsed


def format_result_lines(lines: List[RecognizedLine]) -> str:
    segments = []
    for index, line in enumerate(lines, start=1):
        segments.append(
            f"[{index:02d}] score={line.confidence:.2%} text='{line.text}' box={list(line.bounding_box)}"
        )
    return "\n".join(segments)


def save_results_to_json(lines: List[RecognizedLine], output_path: str | Path) -> None:
    path = Path(output_path).expanduser().resolve()
    payload = [asdict(line) for line in lines]
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def save_visualized_image(
    lines: List[RecognizedLine],
    image_path: str | Path,
    output_path: str | Path
) -> None:
    """Draw bounding boxes and text on image and save it."""
    img = cv2.imread(str(Path(image_path).resolve()))
    if img is None:
        raise ValueError(f"Failed to load image: {image_path}")

    for line in lines:
        # Convert bounding_box to numpy array with correct shape
        box = np.array(line.bounding_box, dtype=np.int32).reshape((-1, 1, 2))

        # Draw bounding box (green color in BGR)
        cv2.polylines(img, [box], isClosed=True, color=(0, 255, 0), thickness=2)

    output_file = Path(output_path).expanduser().resolve()
    output_file.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_file), img)


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run PaddleOCR on a single image.")
    parser.add_argument("--image", required=True, help="Path to the target image (A4 photo, jpeg/png/etc.)")
    parser.add_argument("--lang", default="ch", help="Language code supported by PaddleOCR (default: ch)")
    parser.add_argument("--ocr-version", default="PP-OCRv5", choices=["PP-OCRv3", "PP-OCRv4", "PP-OCRv5"],
                        help="PP-OCR version (default: PP-OCRv5 server, v3 is fastest)")
    parser.add_argument("--use-gpu", action="store_true", help="Enable GPU acceleration (requires CUDA)")
    parser.add_argument("--json-output", help="Optional path to save recognition result as JSON")
    parser.add_argument("--visual-output", help="Optional path to save visualized image with bounding boxes")
    return parser.parse_args()


def main() -> None:
    import time
    args = parse_arguments()

    start_time = time.perf_counter()
    service = PaddleOcrService(language_code=args.lang, use_gpu=args.use_gpu, ocr_version=args.ocr_version)
    init_time = time.perf_counter() - start_time
    print(f"Model initialization took {init_time:.2f}s")

    ocr_start = time.perf_counter()
    lines = service.recognize_image(args.image)
    ocr_time = time.perf_counter() - ocr_start
    print(f"OCR recognition took {ocr_time:.2f}s")

    print(format_result_lines(lines))

    if args.json_output:
        save_results_to_json(lines, args.json_output)
        print(f"Results saved to {args.json_output}")
    if args.visual_output:
        save_visualized_image(lines, args.image, args.visual_output)
        print(f"Visualized image saved to {args.visual_output}")

    print(f"Total time: {time.perf_counter() - start_time:.2f}s")


if __name__ == "__main__":
    main()
