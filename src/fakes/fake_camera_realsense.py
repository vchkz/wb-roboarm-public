# src/fakes/fake_camera_realsense.py
import os
import json
import cv2
import numpy as np
from src.interfaces import CameraInterface
from src.datatypes import CameraIntrinsics


class FakeRealSenseCamera(CameraInterface):
    """
    Фейковая реализация камеры, которая загружает данные из директории для тестирования.
    Она имитирует поведение RealSenseCamera, но использует предварительно записанные данные.
    """

    def __init__(self, config: dict, data_root: str = "./data"):
        """
        Инициализирует фейковую камеру.

        Args:
            config (dict): Словарь, содержащий конфигурацию камеры,
                           в частности, внутренние параметры (intrinsics).
            data_root (str): Корневая директория, где хранятся данные сцен.
        """
        print("Инициализация FakeRealSenseCamera.")
        self.data_root = data_root
        # Загружаем внутренние параметры камеры из конфигурации.
        # Это важно, так как для преобразования облака точек в карту глубины требуются размеры изображения.

        self._scenes = sorted(
            [d for d in os.listdir(data_root) if d.startswith('scene_') and os.path.isdir(os.path.join(data_root, d))])
        self._scene_iterator = iter(self._scenes)

    def get_frames(self, scene_id: str = None):
        """
        Загружает и возвращает BGR и кадры глубины для указанного scene_id.
        Если scene_id не указан, он перебирает найденные сцены в цикле.

        Args:
            scene_id (str, optional): Идентификатор сцены для загрузки (например, 'scene_22').
                                      Если None, загружается следующая сцена из директории.

        Returns:
            tuple[np.ndarray | None, np.ndarray | None]: Кортеж, содержащий кадр BGR
                                                         и кадр глубины. Возвращает
                                                         (None, None), если сцена не найдена
                                                         или данные повреждены.
        """
        if scene_id is None:
            try:
                scene_id = next(self._scene_iterator)
            except StopIteration:
                print("Больше нет сцен для итерации.")
                return None, None

        scene_path = os.path.join(self.data_root, scene_id)
        if not os.path.isdir(scene_path):
            print(f"Ошибка: Директория сцены не найдена по пути {scene_path}")
            return None, None

        # Загрузка BGR изображения
        bgr_image_path = os.path.join(scene_path, 'bgr_image.png')
        bgr_frame = cv2.imread(bgr_image_path)
        if bgr_frame is None:
            print(f"Ошибка: Не удалось загрузить BGR изображение из {bgr_image_path}")
            return None, None

        # Загрузка облака точек
        point_cloud_path = os.path.join(scene_path, 'point_cloud.npy')
        if not os.path.exists(point_cloud_path):
            print(f"Ошибка: Файл облака точек не найден по пути {point_cloud_path}")
            return None, None
        point_cloud = np.load(point_cloud_path)

        # Преобразование облака точек в карту глубины
        # Третья координата (Z) в облаке точек является значением глубины.
        # Мы должны изменить форму массива, чтобы она соответствовала размерам изображения.
        h, w, _ = bgr_frame.shape

        # Проверяем, имеет ли облако точек форму (H, W, 3) или оно плоское
        if point_cloud.shape == (h, w, 3):
            depth_frame = point_cloud[:, :, 2]
        elif point_cloud.size == h * w * 3:
            depth_frame = point_cloud.reshape((h, w, 3))[:, :, 2]
        else:
            print(f"Ошибка: Не удалось определить исходную форму облака точек из {point_cloud_path}")
            print(point_cloud.shape)
            return None, None

        # Камеры глубины часто возвращают значения в миллиметрах в виде uint16.
        # Облака точек обычно хранят значения в метрах.
        depth_frame_mm = (depth_frame * 1000).astype(np.uint16)

        print(f"Загружены данные из {scene_path}")
        return bgr_frame, depth_frame_mm

    def get_intrinsics(self) -> CameraIntrinsics:
        pass

    def stop(self):
        """
        Фиктивный метод для соответствия интерфейсу реальной камеры.
        """
        print("FakeRealSenseCamera отключена.")
        pass