import numpy as np
import cv2
from typing import Dict


class ClassicalSegmenter:
    """
    Класс для сегментации объектов с помощью градиентной карты на основе классических алгоритмов Computer Vision.
    Выполняет преобразование в LAB, улучшение контраста, сглаживание и детекцию границ.
    """

    def __init__(self, config: Dict):
        """
        Инициализирует сегментатор с параметрами из конфигурационного файла.

        Args:
            config (dict): Словарь с параметрами, например:
                {
                    "gaussian_kernel": (5, 5),
                    "clahe_clip_limit": 4.0,
                    "clahe_tile_grid_size": (8, 8),
                    "bilateral_d": 15,
                    "bilateral_sigma_color": 75,
                    "bilateral_sigma_space": 75,
                    "threshold_scale": 0.3,
                    "morph_kernel_size": (7, 7),
                    "morph_iterations": 2
                }
        """
        # Параметры CLAHE
        self.clahe_clip_limit = config.get("clahe_clip_limit", 4.0)
        self.clahe_tile_grid_size = tuple(config.get("clahe_tile_grid_size", (8, 8)))

        # Параметры фильтрации
        self.bilateral_d = config.get("bilateral_d", 15)
        self.bilateral_sigma_color = config.get("bilateral_sigma_color", 75)
        self.bilateral_sigma_space = config.get("bilateral_sigma_space", 75)
        self.gaussian_kernel = tuple(config.get("gaussian_kernel", (5, 5)))

        # Параметры пороговой обработки
        self.threshold_scale = config.get("threshold_scale", 0.3)

        # Параметры морфологии
        self.morph_kernel_size = tuple(config.get("morph_kernel_size", (7, 7)))
        self.morph_iterations = config.get("morph_iterations", 2)

        print("Classical Segmenter initialized with gradient configuration:")
        print(f"  - CLAHE clip limit: {self.clahe_clip_limit}")
        print(f"  - CLAHE tile grid size: {self.clahe_tile_grid_size}")
        print(f"  - Bilateral filter params: d={self.bilateral_d}, sigmaColor={self.bilateral_sigma_color}, sigmaSpace={self.bilateral_sigma_space}")
        print(f"  - Gaussian kernel: {self.gaussian_kernel}")
        print(f"  - Threshold scale: {self.threshold_scale}")
        print(f"  - Morph kernel size: {self.morph_kernel_size}, iterations: {self.morph_iterations}")

    def get_gradient_mask(self, bgr_image: np.ndarray) -> np.ndarray:
        """
        Возвращает бинарную маску градиентов объектов.

        Args:
            bgr_image (np.ndarray): Входное BGR изображение.

        Returns:
            np.ndarray: Бинарная маска (uint8), где 255 указывает на границы объектов.
        """
        # 1. Преобразование в LAB
        lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        # 2. Улучшение контраста CLAHE
        clahe = cv2.createCLAHE(clipLimit=self.clahe_clip_limit,
                                tileGridSize=self.clahe_tile_grid_size)
        enhanced_l = clahe.apply(l_channel)

        # 3. Сглаживание: bilateral + Gaussian
        blurred = cv2.bilateralFilter(enhanced_l,
                                      self.bilateral_d,
                                      self.bilateral_sigma_color,
                                      self.bilateral_sigma_space)
        blurred = cv2.GaussianBlur(blurred, self.gaussian_kernel, 0)

        # 4. Детекция границ через Sobel
        grad_x = cv2.Sobel(blurred, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(blurred, cv2.CV_32F, 0, 1, ksize=3)
        gradient = cv2.magnitude(grad_x, grad_y)

        # 5. Нормализация
        gradient = cv2.normalize(gradient, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)

        # 6. Пороговая обработка
        _, thresh = cv2.threshold(
            gradient,
            self.threshold_scale * gradient.max(),
            255,
            cv2.THRESH_BINARY
        )

        # 7. Морфологическая обработка закрытия
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, self.morph_kernel_size)
        closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel, iterations=self.morph_iterations)

        return closed.astype(np.uint8)
