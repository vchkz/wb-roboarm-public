import yaml
import cv2
from typing import Dict

class ImagePreprocessor:
    def __init__(self, config: Dict):
        """
        Инициализация из словаря конфигурации.
        Ожидаются ключи:
          - clahe_clip_limit: float
          - clahe_tile_grid: [int, int]
          - bilateral_d: int
          - bilateral_sigma_color: float
          - bilateral_sigma_space: float
          - gaussian_ksize: [int, int]
        """
        # просто сохраняем конфиг для дальнейшего использования
        self.config = config

    def process(self, bgr_image: cv2.UMat) -> cv2.UMat:
        """
        Основной метод конвейера: принимает BGR-изображение и возвращает обработанное.
        """
        # читаем параметры
        clip = self.config.get('clahe_clip_limit', 4.0)
        grid = tuple(self.config.get('clahe_tile_grid', [8, 8]))
        d = self.config.get('bilateral_d', 15)
        sc = self.config.get('bilateral_sigma_color', 75)
        ss = self.config.get('bilateral_sigma_space', 75)
        gksize = tuple(self.config.get('gaussian_ksize', [5, 5]))

        # 1) BGR -> LAB
        lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        # 2) CLAHE на L-канале
        clahe = cv2.createCLAHE(clipLimit=clip, tileGridSize=grid)
        enhanced_l = clahe.apply(l)

        # 3) Bilateral
        bilateral = cv2.bilateralFilter(enhanced_l, d, sc, ss)

        # 4) GaussianBlur
        gaussian = cv2.GaussianBlur(bilateral, gksize, 0)

        # 5) назад в BGR
        merged = cv2.merge((gaussian, a, b))
        result = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        return result

    #старые функции для тестов
    def clahe_equalize(self, bgr_image: cv2.UMat, clip_limit: float, tile_grid: tuple) -> cv2.UMat:
        """
        Только CLAHE, принимает и возвращает ndarray.
        """
        lab = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
        cl = clahe.apply(l)
        merged = cv2.merge((cl, a, b))
        return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)

    def denoise_preserve_edges(self, bgr_image: cv2.UMat, h: float, h_color: float,
                               templateWindowSize: int, searchWindowSize: int) -> cv2.UMat:
        """
        Non-Local Means шумоподавление, принимает и возвращает ndarray.
        """
        return cv2.fastNlMeansDenoisingColored(
            bgr_image, None, h, h_color, templateWindowSize, searchWindowSize
        )

# import yaml
# import cv2
# import copy
# from src.interfaces import ProcessorInterface
# from src.datatypes import Scene
#
# class ImagePreprocessor(ProcessorInterface):
#     def __init__(self, config_path: str = "config.yaml"):
#         # Загружаем конфиг (можно игнорировать, если используете методы прямого вызова)
#         try:
#             with open(config_path, 'r') as f:
#                 cfg = yaml.safe_load(f)
#             self.steps = cfg.get('preprocessing_pipeline', [])
#         except Exception:
#             self.steps = []
#
#     def process(self, scene: Scene) -> Scene:
#         """
#         Конвейер предобработки по списку шагов из конфига.
#         Возвращает новый Scene, исходный не меняется.
#         """
#         # Копируем Scene без глубокого копирования данных, копируем только метаданные
#         new_scene = Scene(color=scene.color.copy(), depth=scene.depth, intrinsics=scene.intrinsics)
#
#         img = new_scene.color.copy()
#         for step in self.steps:
#             t = step.get('type')
#             if t == 'median':
#                 k = step.get('kernel', 5)
#                 img = cv2.medianBlur(img, k)
#             elif t == 'gaussian':
#                 kx, ky = step.get('ksize', [5, 5])
#                 img = cv2.GaussianBlur(img, (kx, ky), 0)
#             elif t == 'clahe':
#                 clip = step.get('clip_limit', 2.0)
#                 grid = tuple(step.get('tile_grid', [8, 8]))
#                 img = self._apply_clahe(img, clip, grid)
#             elif t == 'nl_means':
#                 h = step.get('h', 10)
#                 h_color = step.get('h_color', 10)
#                 t_size = step.get('templateWindowSize', 7)
#                 s_size = step.get('searchWindowSize', 21)
#                 img = cv2.fastNlMeansDenoisingColored(img, None, h, h_color, t_size, s_size)
#             else:
#                 continue
#
#         new_scene.preprocessed_color = img
#         return new_scene
#
#     def clahe_equalize(self, scene: Scene, clip_limit: float = 2.0, tile_grid: tuple = (8, 8)) -> Scene:
#         """
#         Прямой метод CLAHE. Исходный Scene не меняется.
#         Возвращает новый Scene с полем preprocessed_color.
#         """
#         img = scene.color.copy()
#         img = self._apply_clahe(img, clip_limit, tile_grid)
#         new_scene = copy.copy(scene)
#         new_scene.preprocessed_color = img
#         return new_scene
#
#     def denoise_preserve_edges(self, scene: Scene, h: float = 10.0, h_color: float = 10.0,
#                                templateWindowSize: int = 7, searchWindowSize: int = 21) -> Scene:
#         """
#         Non-Local Means шумоподавление с сохранением резкости. Исходный Scene не меняется.
#         """
#         img = scene.color.copy()
#         denoised = cv2.fastNlMeansDenoisingColored(
#             img, None, h, h_color, templateWindowSize, searchWindowSize
#         )
#         new_scene = copy.copy(scene)
#         new_scene.preprocessed_color = denoised
#         return new_scene
#
#     @staticmethod
#     def _apply_clahe(img, clip_limit: float, tile_grid: tuple):
#         lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
#         l, a, b = cv2.split(lab)
#         clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid)
#         cl = clahe.apply(l)
#         merged = cv2.merge((cl, a, b))
#         return cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
