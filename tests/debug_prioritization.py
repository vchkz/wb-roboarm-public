import sys
from pathlib import Path
import yaml
import cv2
import numpy as np

# Добавляем корневую директорию проекта в sys.path,
# чтобы можно было импортировать модули из 'src'
# __file__ -> tests/debug_prioritization.py
# parent -> tests/
# parent.parent -> корень проекта
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

# --- Импорты из вашего проекта ---
from src.datatypes import Scene, CameraIntrinsics
from src.fakes.fake_camera_realsense import FakeRealSenseCamera
from src.perception.segmentation.hybrid_segmenter import HybridSegmenter
from src.perception.feature_extractor import FeatureExtractor
from src.planning.prioritizer import Prioritizer

# --- Конфигурация теста ---
SCENE_ID_TO_TEST = "scene_46"
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def debug_prioritization_pipeline():
    """
    Выполняет полный конвейер до этапа приоритизации (включительно),
    используя фейковые данные, и визуализирует топ-3 лучших объекта на изображении.
    """
    print("=" * 50)
    print(f"НАЧАЛО ОТЛАДКИ КОНВЕЙЕРА ПРИОРИТИЗАЦИИ")
    print(f"Целевая сцена: {SCENE_ID_TO_TEST}")
    print(f"Конфигурация: {CONFIG_PATH}")
    print("=" * 50)

    # 1. Инициализация из конфига
    print("\n[Шаг 1] Инициализация компонентов...")
    try:
        with open(CONFIG_PATH, 'r', encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        print(f"ОШИБКА: Файл конфигурации не найден по пути: {CONFIG_PATH}")
        return

    # Инициализируем компоненты
    camera = FakeRealSenseCamera(config['camera'], data_root=str(PROJECT_ROOT / "data"))
    segmenter = HybridSegmenter(config['segmentation'])
    feature_extractor = FeatureExtractor(config['feature_extractor'])
    prioritizer = Prioritizer(config['planning']['prioritizer'])
    print("Компоненты успешно инициализированы.")

    # 2. Получение данных со сцены (фейк)
    print(f"\n[Шаг 2] Загрузка данных для сцены '{SCENE_ID_TO_TEST}'...")
    bgr_frame, depth_frame = camera.get_frames(SCENE_ID_TO_TEST)
    if bgr_frame is None or depth_frame is None:
        print(f"ОШИБКА: Не удалось загрузить данные для сцены '{SCENE_ID_TO_TEST}'.")
        return
    print("Кадры успешно загружены.")

    print("\n[Шаг 3] Создание объекта Scene...")
    intrinsics_data = config.get('camera', {}).get('camera_intrinsics')
    if not intrinsics_data:
        print(f"ОШИБКА: Секция 'camera_intrinsics' не найдена в {CONFIG_PATH}")
        return
    try:
        camera_intrinsics = CameraIntrinsics(**intrinsics_data)
        print("Внутренние параметры камеры успешно загружены из config.yaml.")
    except TypeError as e:
        print(
            f"ОШИБКА: Не удалось создать объект CameraIntrinsics. Проверьте ключи в 'camera_intrinsics' в конфиге. Ошибка: {e}")
        return

    scene = Scene(
        bgr_image=bgr_frame,
        depth_image=depth_frame,
        camera_intrinsics=camera_intrinsics
    )

    scene_meta_path = PROJECT_ROOT / "data" / SCENE_ID_TO_TEST / "scene_meta.json"
    if scene_meta_path.exists():
        import json
        with open(scene_meta_path, 'r', encoding="utf-8") as f:
            meta = json.load(f)
            if 'roi' in meta:
                scene.roi = tuple(meta['roi'])
                print(f"Установлен ROI из метаданных: {scene.roi}")

    # 4. Perception
    print("\n[Шаг 4] Запуск конвейера восприятия (Perception)...")
    segmenter.process(scene, scene_id=SCENE_ID_TO_TEST)
    print(f"Сегментация завершена. Найдено объектов: {len(scene.objects)}.")
    feature_extractor.enrich(scene)
    print("Извлечение признаков завершено.")

    # 5. Planning
    print("\n[Шаг 5] Запуск приоритизатора...")
    prioritizer.process(scene)
    print("Приоритизация завершена.")

    # 6. Анализ и визуализация результатов
    print("\n" + "=" * 20 + " РЕЗУЛЬТАТЫ ПРИОРИТИЗАЦИИ " + "=" * 20)

    vis_image = scene.bgr_image.copy()

    if scene.objects:
        sorted_objects = sorted(scene.objects, key=lambda obj: obj.priority_score, reverse=True)
        top_objects = sorted_objects[:3]
        print(f"Топ-{len(top_objects)} объектов для визуализации:")

        colors = [
            ((0, 255, 0), (0, 255, 255)),
            ((255, 255, 0), (255, 255, 255)),
            ((255, 0, 255), (255, 255, 255))
        ]

        for i, obj in enumerate(top_objects):
            rank = i + 1
            contour_color, text_color = colors[i]

            print(f"  - Ранг {rank}: Объект ID {obj.id}, Оценка: {obj.priority_score:.4f}")

            # Рисуем контур объекта
            contour_mask = obj.mask.astype(np.uint8) * 255
            contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis_image, contours, -1, contour_color, 3)

            # Добавляем текст с рангом и оценкой
            x1, y1, _, _ = obj.bbox
            info_text = f"RANK {rank} (Score: {obj.priority_score:.2f})"
            text_pos = (x1, y1 - 10)
            cv2.putText(vis_image, info_text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)

    else:
        print("ЛУЧШАЯ ЦЕЛЬ: Не выбрана (объекты не найдены).")
        cv2.putText(vis_image, "No objects found", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    print("\n[Шаг 6] Отображение результата...")
    print("Нажмите 'q' или любую клавишу в окне, чтобы выйти.")

    cv2.imshow(f"Prioritization Debug - {SCENE_ID_TO_TEST}", vis_image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


if __name__ == "__main__":
    debug_prioritization_pipeline()
