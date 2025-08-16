import yaml
import cv2
import numpy as np
import sys

from src.datatypes import Scene, GraspPose, DetectedObject
from src.interfaces import CameraInterface, RobotInterface
from src.data_acquisition.camera_realsense import RealSenseCamera
from src.perception.segmentation.hybrid_segmenter import HybridSegmenter
from src.perception.feature_extractor import FeatureExtractor
from src.planning.prioritizer import Prioritizer
from src.planning.grasp_planner import GraspPlanner
from src.action.robot_controller import PulseRobotController
from src.utils.roi_selector import select_roi_interactive
from src.utils.opencv_utils import show_prioritization_debug_window
from src.utils.pointcloud_utils import show_grasp_3d_debug_window


def print_debug_info(scene: Scene):
    """Выводит отладочную информацию о сцене в консоль."""
    print("\n" + "=" * 50)
    print("              ОТЛАДОЧНАЯ ИНФОРМАЦИЯ ЦИКЛА")
    print("=" * 50)

    if not scene.objects:
        print("Объекты на сцене не найдены.")
    else:
        print(f"Найдено объектов: {len(scene.objects)}")

    target_object = scene.get_best_object()
    if target_object:
        print(f"\n-> ВЫБРАН ЦЕЛЕВОЙ ОБЪЕКТ: ID {target_object.id}")
        if target_object.best_grasp_pose:
            pos = target_object.best_grasp_pose.position
            print(f"   - Найден захват. Позиция: ({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})")
        else:
            print("   - Для целевого объекта не удалось спланировать захват.")
    else:
        print("\n-> Целевой объект не выбран (либо нет объектов, либо все отфильтрованы).")

    print("=" * 50 + "\n")


def main():
    # 1. Инициализация из конфига
    try:
        with open("config.yaml", 'r', encoding="utf-8") as f:
            config = yaml.safe_load(f)
    except FileNotFoundError:
        print("Ошибка: файл 'config.yaml' не найден. Убедитесь, что он находится в той же директории.")
        sys.exit(1)

    # --- ИЗВЛЕЧЕНИЕ ОТЛАДОЧНЫХ ФЛАГОВ ---
    debug_config = config.get('debug', {})
    debug_console = debug_config.get('console_output', True)
    debug_3d_window = debug_config.get('show_3d_grasp_window', True)


    camera: CameraInterface = RealSenseCamera(config['camera'])

    initial_bgr, _ = camera.get_frames()
    if initial_bgr is None:
        print("Не удалось получить кадр с камеры для разметки ROI.")
        camera.stop()
        return

    global_roi = select_roi_interactive(initial_bgr)
    if global_roi is None:
        print("Рабочая область не была выбрана. Программа завершена.")
        camera.stop()
        return


    robot: RobotInterface = PulseRobotController(config['robot'])

    segmenter = HybridSegmenter(config['segmentation'])
    feature_extractor = FeatureExtractor(config['feature_extractor'])
    prioritizer = Prioritizer(config['planning']['prioritizer'])
    grasp_planner = GraspPlanner(config['planning']['grasp_planner'])

    release_pose_config = config['robot'].get('release_pose')
    if not release_pose_config:
        raise ValueError("Секция 'release_pose' не найдена внутри секции 'robot' в config.yaml.")

    release_pose = GraspPose(
        position=np.array(release_pose_config['position']),
        rpy=np.array(release_pose_config['rpy']),
        suction_map=np.ones((3, 3), dtype=bool)
    )

    # 2. Главный конвейер
    while True:
        bgr_frame, depth_frame = camera.get_frames()
        if bgr_frame is None:
            print("Потерян сигнал с камеры. Завершение работы.")
            break

        scene = Scene(
            bgr_image=bgr_frame,
            depth_image=depth_frame,
            camera_intrinsics=camera.get_intrinsics(),
            roi=global_roi
        )

        # Perception
        segmenter.process(scene)
        feature_extractor.enrich(scene)

        # Planning
        prioritizer.process(scene)

        # Шаг визуализации и ожидания
        key = show_prioritization_debug_window(scene)
        if key == ord('q'):
            print("Получена команда 'q' из окна отладки. Завершение работы...")
            break

        # Action
        target_object = scene.get_best_object()
        if target_object:
            grasp_planner.process(target_object)

            # Показываем окно, если флаг включен и если захват был успешно спланирован
            if debug_3d_window and target_object.best_grasp_pose:
                show_grasp_3d_debug_window(scene, target_object, config)
                input("\n-> 3D визуализация показана. Закройте окно и нажмите Enter в консоли для продолжения...")

            if target_object.best_grasp_pose:
                print(f"Выполняется захват объекта {target_object.id}...")
                robot.execute_grasp(target_object.best_grasp_pose)
                print(f"Выполняется перемещение объекта в заданную точку...")
                robot.execute_release(release_pose)


        if debug_console:
            print_debug_info(scene)

        user_input = input("Нажмите Enter для следующего шага или введите 'q' и нажмите Enter для выхода: ")
        if user_input.lower() == 'q':
            print("Получена команда на выход...")
            break

    # 3. Корректное завершение
    print("Завершение работы программы.")
    camera.stop()


if __name__ == "__main__":
    main()