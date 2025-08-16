# tests/debug_nn_segmenter.py
import cv2
import context
import yaml
from pathlib import Path
 # Для корректного импорта из src
from src.perception.segmentation.nn_segmenter import NNSegmenter
from src.utils.opencv_utils import draw_detections


def debug_nn():
    print("--- Отладка NNSegmenter ---")

    # 1. Загрузка конфигурации
    with open("../config.yaml", 'r', encoding="utf-8") as f:
        config = yaml.safe_load(f)

    # 2. Инициализация реального NNSegmenter
    nn_segmenter = NNSegmenter(config['segmentation']['nn'])

    # 3. Загрузка тестового изображения
    test_image_path = Path("../data/scene_01/bgr_image.png")
    if not test_image_path.exists():
        print(f"Тестовое изображение не найдено: {test_image_path}")
        return
    bgr_image = cv2.imread(str(test_image_path))

    # 4. Выполнение предсказания
    print(f"Запуск предсказания на {test_image_path}...")
    predictions = nn_segmenter.predict(bgr_image)
    print(f"Найдено объектов: {len(predictions)}")

    # 5. Визуализация и вывод результатов
    if predictions:
        # Функция `draw_detections` должна уметь рисовать маски, bbox и подписи
        vis_image = draw_detections(bgr_image, predictions)

        for i, pred in enumerate(predictions):
            print(f"  Объект #{i}:")
            print(f"    - ID: {pred['class_id']})")
            print(f"    - Уверенность: {pred['confidence']:.2f}")
            print(f"    - Bbox: {pred['bbox']}")

        cv2.imshow("NNSegmenter Detections", vis_image)
        print("\nНажмите любую клавишу для выхода...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    debug_nn()