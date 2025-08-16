# src/data_acquisition/camera_realsense.py

import pyrealsense2 as rs
import numpy as np
from typing import Tuple, Optional

from .. import interfaces as iface
from .. import datatypes as dt


class RealSenseCamera(iface.CameraInterface):
    """
    Класс для работы с камерой Intel RealSense.
    Реализует CameraInterface для получения и обработки кадров.
    """

    def __init__(self, config: Optional[dict] = None):
        """
        Инициализирует и настраивает камеру RealSense.

        Args:
            config (dict, optional): Словарь с параметрами конфигурации, например:
                {
                    "width": 1280,
                    "height": 720,
                    "fps": 30
                }
        """
        if config is None:
            config = {}

        self.width = config.get("width", 1280)
        self.height = config.get("height", 720)
        self.fps = config.get("fps", 30)

        print("Initializing RealSense Camera...")

        self.pipeline = rs.pipeline()
        rs_config = rs.config()

        # Включаем потоки для глубины и цвета с заданными параметрами
        rs_config.enable_stream(rs.stream.depth, self.width, self.height, rs.format.z16, self.fps)
        rs_config.enable_stream(rs.stream.color, self.width, self.height, rs.format.bgr8, self.fps)

        try:
            # Запускаем конвейер
            profile = self.pipeline.start(rs_config)
            print("RealSense Camera started successfully.")

            # --- Получение и сохранение внутренних параметров камеры (intrinsics) ---
            color_profile = profile.get_stream(rs.stream.color)
            rs_intrinsics = color_profile.as_video_stream_profile().get_intrinsics()
            self.intrinsics = dt.CameraIntrinsics(
                fx=rs_intrinsics.fx,
                fy=rs_intrinsics.fy,
                cx=rs_intrinsics.ppx,
                cy=rs_intrinsics.ppy
            )
            print(f"  - Intrinsics: fx={self.intrinsics.fx:.2f}, fy={self.intrinsics.fy:.2f}, "
                  f"cx={self.intrinsics.cx:.2f}, cy={self.intrinsics.cy:.2f}")

            # --- Создание объекта для выравнивания кадров ---
            # Это очень важный шаг! Он преобразует кадр глубины так, чтобы
            # каждый пиксель на нем соответствовал пикселю на цветном изображении.
            align_to = rs.stream.color
            self.align = rs.align(align_to)

        except RuntimeError as e:
            print(f"Error starting RealSense Camera: {e}")
            print("Is a RealSense camera connected?")
            self.pipeline = None
            self.align = None
            self.intrinsics = None

    def get_frames(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Получает и выравнивает пару кадров (цвет + глубина) с камеры.

        Returns:
            Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
            Кортеж (bgr_image, depth_image).
            bgr_image: Изображение в формате BGR (H, W, 3), dtype=uint8.
            depth_image: Карта глубины в миллиметрах (H, W), dtype=uint16.
            Возвращает (None, None), если не удалось получить кадры.
        """
        if not self.pipeline:
            return None, None

        try:
            # Ждем получения согласованной пары кадров: depth и color
            frames = self.pipeline.wait_for_frames()
        except RuntimeError as e:
            print(f"Could not get frames from camera: {e}")
            return None, None

        # Выравниваем кадр глубины относительно цветного кадра
        aligned_frames = self.align.process(frames)

        depth_frame = aligned_frames.get_depth_frame()
        color_frame = aligned_frames.get_color_frame()

        if not depth_frame or not color_frame:
            print("Warning: Could not get aligned depth or color frame.")
            return None, None

        # Преобразуем кадры в numpy массивы
        depth_image = np.asanyarray(depth_frame.get_data())
        bgr_image = np.asanyarray(color_frame.get_data())

        return bgr_image, depth_image

    def get_intrinsics(self) -> Optional[dt.CameraIntrinsics]:
        """
        Возвращает сохраненные внутренние параметры камеры.
        """
        return self.intrinsics

    def stop(self):
        """
        Останавливает конвейер камеры и освобождает ресурсы.
        """
        if self.pipeline:
            print("Stopping RealSense Camera.")
            self.pipeline.stop()

