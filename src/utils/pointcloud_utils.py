import numpy as np
import open3d as o3d
import cv2
from typing import Dict
from scipy.spatial.transform import Rotation # <-- ДОБАВЛЕН ИМПОРТ

# Относительные импорты для структуры вашего проекта
from ..datatypes import CameraIntrinsics, Scene, GraspPose, DetectedObject


def create_pointcloud_from_rgbd(
        bgr_image: np.ndarray,
        depth_image: np.ndarray,
        intrinsics: CameraIntrinsics,
        depth_scale: float = 1000.0,
        depth_trunc: float = 3.0,
        project_valid_depth_only: bool = True
) -> o3d.geometry.PointCloud:
    """
    Создает цветное облако точек (PointCloud) из BGR и Depth изображений.
    Это основная, унифицированная функция для всего проекта.
    """
    if bgr_image.shape[:2] != depth_image.shape[:2]:
        raise ValueError(
            f"Размеры BGR ({bgr_image.shape}) и Depth ({depth_image.shape}) изображений не совпадают."
        )

    # Open3D ожидает RGB, а не BGR
    rgb_image = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2RGB)

    o3d_rgb = o3d.geometry.Image(rgb_image.astype(np.uint8))
    o3d_depth = o3d.geometry.Image(depth_image.astype(np.uint16))

    rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
        o3d_rgb,
        o3d_depth,
        depth_scale=depth_scale,
        depth_trunc=depth_trunc,
        convert_rgb_to_intensity=False
    )

    o3d_intrinsics = o3d.camera.PinholeCameraIntrinsic(
        width=depth_image.shape[1],
        height=depth_image.shape[0],
        fx=intrinsics.fx,
        fy=intrinsics.fy,
        cx=intrinsics.cx,
        cy=intrinsics.cy
    )

    pcd = o3d.geometry.PointCloud.create_from_rgbd_image(
        rgbd_image,
        o3d_intrinsics,
        project_valid_depth_only=project_valid_depth_only
    )

    if not pcd.has_points():
        print(
            "  [PointCloud Util] ВНИМАНИЕ: Open3D не создал ни одной точки. Проверьте параметры depth_scale и depth_trunc.")

    return pcd


def _create_grasp_axis_visualizer(grasp_pose: GraspPose, size=0.05) -> o3d.geometry.TriangleMesh:
    """
    Создает и трансформирует систему координат (визуальный маркер) для отображения захвата,
    используя позицию и углы RPY из GraspPose.
    """
    frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=size)

    # 1. Создаем матрицу вращения напрямую из углов RPY
    # Предполагается, что порядок 'xyz' и углы в радианах
    rotation_matrix = Rotation.from_euler(
        'xyz', grasp_pose.rpy, degrees=False
    ).as_matrix()

    # 2. Создаем полную матрицу преобразования 4x4
    transform_matrix = np.eye(4)
    transform_matrix[:3, :3] = rotation_matrix
    transform_matrix[:3, 3] = grasp_pose.position

    # 3. Применяем трансформацию к системе координат
    frame.transform(transform_matrix)
    return frame


def show_grasp_3d_debug_window(scene: Scene, target_object: DetectedObject, config: Dict):
    """
    Отображает 3D-визуализацию всей сцены и рассчитанного захвата для целевого объекта.
    """
    print("\n[DEBUG] Визуализация сцены и захвата в 3D...")

    camera_cfg = config.get('camera', {})
    depth_scale = camera_cfg.get('depth_scale', 1000.0)
    depth_trunc = camera_cfg.get('depth_trunc', 3.0)

    # Создаем облако точек для всей сцены
    pcd_scene = create_pointcloud_from_rgbd(
        scene.bgr_image, scene.depth_image, scene.camera_intrinsics,
        depth_scale=depth_scale, depth_trunc=depth_trunc
    )

    if not pcd_scene.has_points():
        print("ОШИБКА ВИЗУАЛИЗАЦИИ: Не удалось создать облако точек. Пропускаем 3D-отладку.")
        return

    geometries = [pcd_scene]

    # Если для целевого объекта есть поза захвата, добавляем её визуализацию
    if target_object and target_object.best_grasp_pose:
        # Эта функция теперь корректно работает с GraspPose, содержащей RPY
        grasp_frame = _create_grasp_axis_visualizer(target_object.best_grasp_pose)
        geometries.append(grasp_frame)
        print("         -> Визуализация захвата добавлена в сцену.")
    else:
        print("         -> Захват для визуализации не найден.")

    o3d.visualization.draw_geometries(
        geometries,
        window_name="[Debug] 3D Grasp Visualization",
        width=1280,
        height=720
    )