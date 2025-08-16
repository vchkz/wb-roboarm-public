import cv2
import yaml
import numpy as np
import json
from pathlib import Path

from src.perception.segmentation.classical_segmenter import ClassicalSegmenter


def debug_classical():
    print("--- Отладка ClassicalSegmenter ---")

    # Загрузка конфигурации
    with open("../config.yaml", 'r', encoding="utf-8") as f:
        config = yaml.safe_load(f)

    classical_segmenter = ClassicalSegmenter(config['segmentation']['classical'])

    # Пути к данным
    scene_meta_path = Path("../data/scene_36/scene_meta.json")
    test_image_path = Path("../data/scene_36/bgr_image.png")

    # Чтение ROI из JSON
    with open(scene_meta_path, 'r', encoding="utf-8") as meta_file:
        meta = json.load(meta_file)
    x1, y1, x2, y2 = meta.get('roi', [0, 0, 0, 0])  # (x1, y1, x2, y2)

    # Загрузка изображения и обрезка по ROI
    bgr_image = cv2.imread(str(test_image_path))
    roi_image = bgr_image[y1:y2, x1:x2]

    # Получение маски градиентов для ROI
    gradient_mask = classical_segmenter.get_gradient_mask(roi_image)

    # Визуализация результатов
    cv2.imshow("ROI Image", roi_image)
    cv2.imshow("Gradient Mask", gradient_mask)
    print("\nНажмите любую клавишу для выхода...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    debug_classical()
