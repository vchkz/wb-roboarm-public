# tests/test_fusion_engine.py
import context  # Для корректного импорта из src
import yaml
import cv2
import json
import numpy as np
from pathlib import Path

# --- Компоненты для теста ---
from src.perception.segmentation.classical_segmenter import ClassicalSegmenter
from src.perception.segmentation.fusion_engine import FusionEngine
from src.fakes.fake_nn_segmenter import FakeNNSegmenter

PROJECT_ROOT = Path(__file__).parent.parent
DATA_PATH = PROJECT_ROOT / "data"

def run_fusion_test(scene_id: str, config: dict):
    """
    Функция для теста, отладки и визуализации fusion.
    """
    print(f"\n===== ТЕСТ НА СЦЕНЕ: {scene_id} =====")

    # 1. Инициализация
    classical_segmenter = ClassicalSegmenter(config['segmentation']['classical'])
    # Используем правильный путь
    fake_nn_segmenter = FakeNNSegmenter(data_root_path=str(DATA_PATH))
    fusion_engine = FusionEngine(config['segmentation']['fusion'])

    # 2. Загрузка данных
    scene_path = DATA_PATH / scene_id
    bgr_path = scene_path / "bgr_image.png"
    if not bgr_path.exists():
        raise FileNotFoundError(f"Данные для сцены {scene_id} не найдены")
    image = cv2.imread(str(bgr_path))

    # 3. Получаем masks
    print("[1] Градиентная маска (ClassicalSegmenter)")
    with open(scene_path / "scene_meta.json", 'r', encoding="utf-8") as meta_file:
        meta = json.load(meta_file)
    x1, y1, x2, y2 = meta.get('roi', [0, 0, 0, 0])  # (x1, y1, x2, y2)


    roi_image = image[y1:y2, x1:x2]


    grad_mask = classical_segmenter.get_gradient_mask(roi_image)
    cv2.imshow("Gradient Mask", grad_mask)
    cv2.waitKey(0)

    print("[2] Предсказания NN Segmenter")
    nn_preds = fake_nn_segmenter.predict(scene_id)
    for idx, p in enumerate(nn_preds):
        mask = p['mask']
        # Конвертируем bool в uint8 (0 и 255) для отображения
        display_mask = (mask.astype(np.uint8) * 255)
        cv2.imshow(f"NN Original Mask {idx}", display_mask)
        cv2.waitKey(0)




    print("Финальное fuse")
    fused = fusion_engine.fuse(nn_preds, grad_mask)
    for idx, p in enumerate(fused):
        cv2.imshow(f"Fused Mask {idx}", p['mask'])
        cv2.waitKey(0)

    cv2.destroyAllWindows()
    return fused


if __name__ == "__main__":
    # Загрузка конфига
    with open("../config.yaml", 'r', encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    run_fusion_test("scene_11", cfg)
