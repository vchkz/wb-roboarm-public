import sys
from pathlib import Path
import yaml
import numpy as np
import cv2
import json

# --- Путь к корню проекта ---
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

# --- Импорты из вашего проекта ---
from src.datatypes import Scene, CameraIntrinsics, DetectedObject  # GraspPose больше не нужен здесь напрямую
from src.fakes.fake_camera_realsense import FakeRealSenseCamera
from src.perception.segmentation.hybrid_segmenter import HybridSegmenter
from src.perception.feature_extractor import FeatureExtractor
from src.planning.prioritizer import Prioritizer
from src.planning.grasp_planner import GraspPlanner
# --- ИЗМЕНЕНИЕ: Импортируем одну, правильную функцию для визуализации ---
from src.utils.pointcloud_utils import show_grasp_3d_debug_window

SCENE_ID_TO_TEST = "scene_64"
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


# --- УДАЛЕНО: Локальные, устаревшие функции `create_grasp_visualizer` и `visualize_scene_3d_color` ---
# Теперь вся логика 3D визуализации находится в `pointcloud_utils.py`, где ей и место.


def debug_pipeline():
    print("[Шаг 1] Загрузка конфигурации...")
    try:
        with open(CONFIG_PATH, 'r', encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        print(f"ОШИБКА: Файл не найден: {CONFIG_PATH}")
        return

    # Инициализация
    print("[Шаг 2] Инициализация модулей...")
    camera = FakeRealSenseCamera(config['camera'], data_root=str(PROJECT_ROOT / "data"))
    segmenter = HybridSegmenter(config['segmentation'])
    feature_extractor = FeatureExtractor(config['feature_extractor'])
    prioritizer = Prioritizer(config['planning']['prioritizer'])
    grasp_planner = GraspPlanner(config['planning']['grasp_planner'])

    print(f"[Шаг 3] Загрузка кадров сцены '{SCENE_ID_TO_TEST}'...")
    bgr, depth = camera.get_frames(SCENE_ID_TO_TEST)
    if bgr is None or depth is None:
        print(f"ОШИБКА: Не удалось загрузить сцену {SCENE_ID_TO_TEST}")
        return

    intr_data = config.get('camera', {}).get('camera_intrinsics')
    if not intr_data:
        print("ОШИБКА: Нет параметров камеры в конфиге.")
        return

    try:
        intr = CameraIntrinsics(**intr_data)
        print(intr)
    except TypeError as e:
        print(f"ОШИБКА: Неверный формат CameraIntrinsics -> {e}")
        return

    scene = Scene(bgr_image=bgr, depth_image=depth, camera_intrinsics=intr)

    meta_path = PROJECT_ROOT / "data" / SCENE_ID_TO_TEST / "scene_meta.json"
    if meta_path.exists():
        with open(meta_path, 'r', encoding="utf-8") as f:
            meta = json.load(f)
            if 'roi' in meta:
                scene.roi = tuple(meta['roi'])

    print("[Шаг 4] Обработка сцены (восприятие и планирование)...")
    segmenter.process(scene, scene_id=SCENE_ID_TO_TEST)
    feature_extractor.enrich(scene)
    prioritizer.process(scene)

    best_object = scene.get_best_object()
    if best_object:
        print(f"  -> Лучший объект для захвата: ID={best_object.id}, Score={best_object.priority_score:.4f}")
        grasp_planner.process(best_object)
        if best_object.best_grasp_pose:
            # Planner теперь создает GraspPose с .rpy
            print(
                f"  -> Схват успешно спланирован. Позиция: {np.round(best_object.best_grasp_pose.position, 3)}, RPY: {np.round(best_object.best_grasp_pose.rpy, 3)}")
        else:
            print("  -> Схват для лучшего объекта не найден.")
    else:
        print("Подходящие объекты для захвата не найдены.")
        return

    print("[Шаг 5] Отображение результата в OpenCV...")
    mask = best_object.mask.astype(np.uint8)
    highlight_color = (0, 255, 0)  # Зеленый
    alpha = 0.6

    color_mask = np.zeros_like(scene.bgr_image, dtype=np.uint8)
    color_mask[mask > 0] = highlight_color
    highlighted = cv2.addWeighted(color_mask, alpha, scene.bgr_image, 1 - alpha, 0)

    cv2.imshow(f"Best Object on Scene '{SCENE_ID_TO_TEST}'", highlighted)
    cv2.waitKey(1)  # Небольшая задержка, чтобы окно успело отрисоваться

    # --- ИЗМЕНЕНИЕ: Вызываем одну централизованную функцию для 3D визуализации ---
    print("[Шаг 6] Отображение результата в Open3D...")
    show_grasp_3d_debug_window(scene, best_object, config)

    cv2.destroyAllWindows()
    print("\n--- Отладка завершена ---")


if __name__ == "__main__":
    debug_pipeline()