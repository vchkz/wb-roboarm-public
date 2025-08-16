# src/interfaces.py
from abc import ABC, abstractmethod
from typing import Tuple, List, Optional
import numpy as np
from .datatypes import Scene, GraspPose, CameraIntrinsics  # Добавляем импорт CameraIntrinsics


# ===================================================================
# Интерфейс для Камеры
# ===================================================================
class CameraInterface(ABC):
    """
    Абстрактный базовый класс для всех реализаций камер.
    Определяет обязательный набор методов для получения данных со сцены.
    """

    @abstractmethod
    def get_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Захватывает и возвращает один кадр с камеры.

        Returns:
            Кортеж (bgr_image, depth_image).
            bgr_image (np.ndarray): BGR изображение.
            depth_image (np.ndarray): Карта глубины.
            Возвращает (None, None), если не удалось получить кадры (например, конец видеофайла).
        """
        pass

    @abstractmethod
    def get_intrinsics(self) -> CameraIntrinsics:
        """
        Возвращает внутренние параметры (матрицу K) камеры.
        Эти параметры необходимы для преобразования 2D координат в 3D.

        Returns:
            CameraIntrinsics: Объект с параметрами fx, fy, cx, cy.
        """
        pass


    @abstractmethod
    def stop(self) -> None:
        """
        Останавливает камеру и освобождает ресурсы.
        """
        pass


# ===================================================================
# Интерфейс для Сегментатора
# ===================================================================
class SegmenterInterface(ABC):
    """
    Абстрактный базовый класс для всех реализаций сегментаторов.
    """

    @abstractmethod
    def process(self, scene: Scene) -> None:
        """
        Находит объекты на изображении и добавляет их в scene.objects.
        Метод модифицирует переданный объект Scene напрямую.

        Args:
            scene (Scene): Объект сцены, который будет обработан и модифицирован.
        """
        pass

# ===================================================================
# Интерфейс для Робота
# ===================================================================
class RobotInterface(ABC):
    """
    Абстрактный базовый класс, определяющий интерфейс для управления роботом.
    Любой класс контроллера робота в проекте должен реализовывать эти методы.
    """

    @abstractmethod
    def execute_grasp(self, grasp_pose: 'GraspPose') -> None:
        """Выполняет последовательность действий для захвата объекта."""
        pass

    @abstractmethod
    def execute_release(self, release_pose: 'GraspPose') -> None:
        """Выполняет последовательность действий для отпускания объекта."""
        pass

    @abstractmethod
    def shutdown(self) -> None:
        """Безопасно завершает работу с роботом."""
        pass


# ===================================================================
# Интерфейс для Предобработки
# ===================================================================
class ProcessorInterface(ABC):
    @abstractmethod
    def process(self, scene: Scene) -> Scene:
        ...

