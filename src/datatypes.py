# src/datatypes.py
from dataclasses import dataclass, field
from typing import List, Optional, Tuple, Literal
import numpy as np


@dataclass
class CameraIntrinsics:
    """Внутренние параметры камеры, может быть что-то ещё добавим сюда"""
    fx: float
    fy: float
    cx: float
    cy: float


@dataclass
class GraspPose:
    """Описание точки и ориентации схвата в мировой системе координат робота."""
    position: np.ndarray  # (3,) numpy array [x, y, z] в метрах
    rpy: Tuple[float, float, float]  # (roll, pitch, yaw) в радианах
    suction_map: np.ndarray  # (3, 3) bool array, карта активации присосок


@dataclass
class DetectedObject:
    """Полное описание одного обнаруженного объекта."""

    # --- Основные поля, получаемые напрямую из модуля сегментации ---
    id: int
    mask: np.ndarray  # 2D бинарная маска (H, W), dtype=bool
    bbox: Tuple[int, int, int, int]  # (x_min, y_min, x_max, y_max)
    class_id: int  # ID класса объекта от модели (0="коробка", 1="пакет")
    confidence: float  # Уверенность модели в предсказании (от 0.0 до 1.0)


    # --- Поля, вычисляемые на последующих этапах конвейера ---
    point_cloud: Optional[np.ndarray] = None  # Облако точек объекта (N, 3)
    priority_score: float = 0.0  # Итоговая оценка приоритета для схвата
    best_grasp_pose: Optional[GraspPose] = None  # Лучшая найденная точка схвата


@dataclass
class Scene:
    """
    Контейнер для всех данных, относящихся к одному кадру/циклу обработки.
    """
    # Исходные данные
    bgr_image: np.ndarray  # Полное BGR изображение (H, W, 3)
    depth_image: np.ndarray  # Полная карта глубины (H, W)
    camera_intrinsics: CameraIntrinsics

    # Region of Interest (область интереса)
    # Хранится в формате (x_min, y_min, x_max, y_max) в пиксельных координатах
    # полного изображения. Может быть None, если не используется.
    roi: Optional[Tuple[int, int, int, int]] = None

    # Результаты обработки (координаты масок и bbox по-прежнему в системе полного изображения!)
    objects: List[DetectedObject] = field(default_factory=list)

    # Методы-помощники для работы с ROI
    def get_roi_bgr_image(self) -> np.ndarray:
        """Возвращает обрезанное BGR изображение, если ROI задан."""
        if self.roi is None:
            return self.bgr_image
        x1, y1, x2, y2 = self.roi
        return self.bgr_image[y1:y2, x1:x2]

    def get_roi_depth_image(self) -> np.ndarray:
        """Возвращает обрезанную карту глубины, если ROI задан."""
        if self.roi is None:
            return self.depth_image
        x1, y1, x2, y2 = self.roi
        return self.depth_image[y1:y2, x1:x2]

    def get_best_object(self) -> DetectedObject | None:
        """
        Возвращает объект с максимальным приоритетом (priority_score), либо None, если объектов нет.
        """
        if not self.objects:
            return None
        return max(self.objects, key=lambda obj: obj.priority_score)
