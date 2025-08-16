import numpy as np
import open3d as o3d

from .. import datatypes as dt

from ..utils.pointcloud_utils import create_pointcloud_from_rgbd


class FeatureExtractor:
    """
    Класс для извлечения 3D признаков из 2D детекций.
    """

    def __init__(self, config: dict):
        self.config = config
        self.plane_dist_threshold = config.get("plane_distance_threshold", 0.01)
        # Получаем параметры камеры из глобального конфига
        camera_config = config.get('camera', {})
        self.depth_scale = camera_config.get('depth_scale', 1000.0)
        self.depth_trunc = camera_config.get('depth_trunc', 3.0)
        print("Feature Extractor initialized (using unified create_pointcloud_from_rgbd).")

    def enrich(self, scene: dt.Scene) -> None:
        """
        Вычисляет 3D признаки для каждого объекта в сцене и обновляет их.
        """
        for obj in scene.objects:

            # Создаем временную карту глубины, где есть пиксели только от нашего объекта.
            # Все остальные пиксели будут иметь глубину 0 и будут проигнорированы функцией создания облака.
            object_depth = scene.depth_image.copy()
            object_depth[np.logical_not(obj.mask)] = 0

            # Используем общую функцию для создания облака точек.
            pcd_for_object = create_pointcloud_from_rgbd(
                scene.bgr_image,
                object_depth,
                scene.camera_intrinsics,
                depth_scale=self.depth_scale,
                depth_trunc=self.depth_trunc
            )

            # Извлекаем точки в виде numpy-массива и сохраняем в объекте.
            obj.point_cloud = np.asarray(pcd_for_object.points)


            if obj.point_cloud is None or len(obj.point_cloud) < 50:
                obj.flatness_score = 0.0
                continue

            # 2. Вычисляем другие признаки
            flatness = self._calculate_flatness(obj.point_cloud)
            setattr(obj, 'flatness_score', flatness)

    def _calculate_flatness(self, point_cloud: np.ndarray) -> float:
        """
        Оценивает, насколько плоским является облако точек.
        """
        if len(point_cloud) < 3: # RANSAC требует минимум 3 точки
            return 0.0

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(point_cloud)

        try:
            # segment_plane может выбросить исключение, если все точки лежат на одной прямой
            _, inliers = pcd.segment_plane(
                distance_threshold=self.plane_dist_threshold,
                ransac_n=3,
                num_iterations=100
            )
            return len(inliers) / len(point_cloud)
        except RuntimeError:
            return 0.0