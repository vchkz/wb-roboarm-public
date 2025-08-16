# src/perception/segmentation/hybrid_segmenter.py
from pathlib import Path
from typing import Optional
import numpy as np
import cv2  # Добавлен импорт для визуализации

from ... import datatypes as dt
from ... import interfaces as iface
from ...utils.opencv_utils import get_bbox_from_mask
from .classical_segmenter import ClassicalSegmenter
from .fusion_engine import FusionEngine
from .nn_segmenter import NNSegmenter

# Определяем путь к корневой папке проекта и к директории 'data'
# __file__ -> .../src/perception/segmentation/hybrid_segmenter.py
# parents[0] -> .../src/perception/segmentation
# parents[1] -> .../src/perception
# parents[2] -> .../src
# parents[3] -> корень проекта
PROJECT_ROOT = Path(__file__).resolve().parents[3]
DATA_PATH = PROJECT_ROOT / 'data'


class HybridSegmenter(iface.SegmenterInterface):
    def __init__(self, config: dict):
        self.nn_segmenter = NNSegmenter(config['nn'])
        self.classical_segmenter = ClassicalSegmenter(config['classical'])
        self.fusion_engine = FusionEngine(config['fusion'])
        # Получаем debug флаг из конфига.
        self.debug = config.get('debug', True)

    def _visualize_predictions(self, title: str, image: np.ndarray, predictions: list) -> None:
        """Вспомогательная функция для визуализации списка предсказаний."""
        vis_image = image.copy()
        overlay = image.copy()

        for pred in predictions:
            # Убедимся, что маска бинарная (True/False) для корректного индексирования.
            mask = pred['mask'].astype(bool)
            # Генерируем случайный цвет для каждого объекта
            color = np.random.randint(0, 255, 3).tolist()
            overlay[mask] = color

        # Накладываем цветные маски с полупрозрачностью
        alpha = 0.5
        cv2.addWeighted(overlay, alpha, vis_image, 1 - alpha, 0, vis_image)

        print(f"Отображение: '{title}'. Нажмите любую клавишу или закройте окно для продолжения...")
        cv2.imshow(title, vis_image)
        cv2.waitKey(0)

        # --- ИСПРАВЛЕНИЕ ---
        # Ошибка cv2.error: (-27:Null pointer) возникала, если пользователь закрывал
        # окно визуализации с помощью кнопки "X", а не нажатием клавиши.
        # В этом случае окно уже уничтожалось, и вызов cv2.destroyWindow(title)
        # приводил к ошибке.
        # Замена на cv2.destroyAllWindows() является более надежным решением.
        # Она закрывает все открытые окна OpenCV и не вызывает ошибки, если
        # какие-то из них уже были закрыты вручную.
        cv2.destroyAllWindows()

    def process(self, scene: dt.Scene, scene_id: Optional[str] = None) -> None:
        """
        Выполняет гибридную сегментацию и заполняет scene.objects.
        """
        roi_bgr = scene.get_roi_bgr_image()

        # --- Этап 1: Предсказания нейронной сети ---
        if scene_id:
            # ОТЛАДОЧНЫЙ ПУТЬ
            print(f"Запуск в режиме отладки для HybridSegmenter с scene_id: {scene_id}")
            try:
                from src.fakes.fake_nn_segmenter import FakeNNSegmenter
            except ImportError:
                print(
                    "Ошибка: не удалось импортировать 'FakeNNSegmenter'. Убедитесь, что файл src/fakes/fake_nn_segmenter.py существует.")
                scene.objects = []
                return

            if not DATA_PATH.exists():
                raise FileNotFoundError(f"Директория с данными для FakeNNSegmenter не найдена: {DATA_PATH}")

            fake_nn_segmenter = FakeNNSegmenter(data_root_path=str(DATA_PATH))
            nn_predictions_local = fake_nn_segmenter.predict(scene_id)
        else:
            # СТАНДАРТНЫЙ ПУТЬ
            nn_predictions_local = self.nn_segmenter.predict(roi_bgr)

        if self.debug:
            print("\n--- [DEBUG] Результат после нейросетевого сегментора ---")
            self._visualize_predictions("NN Predictions", roi_bgr, nn_predictions_local)

        # --- Этап 2: Классический метод ---
        classical_gradient_mask_local = self.classical_segmenter.get_gradient_mask(roi_bgr)

        if self.debug:
            print("\n--- [DEBUG] Результат после классического сегментора ---")
            cv2.imshow("Classical Gradient Mask", classical_gradient_mask_local)
            cv2.waitKey(0)
            # --- ИЗМЕНЕНО ДЛЯ КОНСИСТЕНТНОСТИ ---
            cv2.destroyAllWindows()

        # --- Этап 3: Слияние результатов (Fusion) ---
        fused_results_local = self.fusion_engine.fuse(nn_predictions_local, classical_gradient_mask_local)

        if self.debug:
            print("\n--- [DEBUG] Результат после слияния (Fusion) ---")
            self._visualize_predictions("Fused Predictions", roi_bgr, fused_results_local)

        # --- Финальный этап: Формирование объектов сцены ---
        scene.objects = []
        offset_x, offset_y = (scene.roi[0], scene.roi[1]) if scene.roi else (0, 0)

        for i, res in enumerate(fused_results_local):
            local_mask = res['mask'].astype(bool)  # Используем bool для маски
            # Переводим локальную маску в глобальные координаты
            global_mask = np.zeros(scene.bgr_image.shape[:2], dtype=bool)
            h, w = local_mask.shape
            global_mask[offset_y:offset_y + h, offset_x:offset_x + w] = local_mask

            # Переводим bbox в глобальные координаты
            lx1, ly1, lx2, ly2 = get_bbox_from_mask(local_mask)  # Пересчитываем bbox по уточненной маске
            global_bbox = (lx1 + offset_x, ly1 + offset_y, lx2 + offset_x, ly2 + offset_y)

            obj = dt.DetectedObject(
                id=i,
                mask=global_mask,
                bbox=global_bbox,
                class_id=res['class_id'],
                confidence=res['confidence']
            )
            scene.objects.append(obj)

        if self.debug:
            print("\n--- [DEBUG] Обработка завершена. ---")