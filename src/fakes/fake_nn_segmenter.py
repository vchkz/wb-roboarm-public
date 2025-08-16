# src/fakes/fake_nn_segmenter.py

from typing import List, Dict, Any
import numpy as np
import cv2
import json
from pathlib import Path


class FakeNNSegmenter:
    """
    Фейковая реализация NN-сегментатора, которая читает предсохраненные
    результаты из файловой системы по идентификатору сцены.
    """

    def __init__(self, data_root_path: str = "data/", **kwargs):
        """
        Инициализирует фейковый сегментатор.

        Args:
            data_root_path (str): Корневой путь к папке, где лежат все
                                  тестовые сцены (например, "data/").
            **kwargs: Принимает любые другие аргументы для совместимости
                      с реальным классом, но не использует их.
        """
        self.data_root = Path(data_root_path)
        if not self.data_root.exists():
            raise FileNotFoundError(f"Корневая папка для тестовых данных не найдена: {self.data_root}")

        print(f"FakeNNSegmenter initialized. Data root: {self.data_root}")

    def predict(self, scene_id: str) -> List[Dict[str, Any]]:
        """
        Имитирует предсказание для указанной сцены.

        Args:
            scene_id (str): Идентификатор сцены (имя папки), например, "scene_01".

        Returns:
            Список словарей, каждый из которых описывает один обнаруженный объект.
        """
        scene_path = self.data_root / scene_id
        if not scene_path.exists():
            print(f"[ERROR] FakeNNSegmenter: папка для сцены '{scene_id}' не найдена по пути {scene_path}")
            return []

        predictions_dir = scene_path / "nn_predictions"
        json_path = predictions_dir / "predictions.json"

        if not json_path.exists():
            # Это не ошибка, а нормальная ситуация: нейросеть может ничего не найти.
            print(
                f"[INFO] FakeNNSegmenter: файл предсказаний для сцены '{scene_id}' не найден. Возвращен пустой список.")
            return []

        with open(json_path, 'r') as f:
            try:
                metadata = json.load(f)
            except json.JSONDecodeError as e:
                print(f"[ERROR] FakeNNSegmenter: не удалось прочитать JSON-файл {json_path}. Ошибка: {e}")
                return []

        results = []
        for pred_meta in metadata:
            mask_filename = pred_meta.get('mask_file')
            if not mask_filename:
                print(f"[WARN] FakeNNSegmenter: в записи JSON отсутствует ключ 'mask_file'. Запись пропущена.")
                continue

            mask_path = predictions_dir / mask_filename
            if not mask_path.exists():
                print(f"[WARN] FakeNNSegmenter: файл маски не найден: {mask_path}. Запись пропущена.")
                continue

            # Загружаем маску и преобразуем в булев тип
            mask_array = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask_array is None:
                print(f"[WARN] FakeNNSegmenter: не удалось прочитать файл маски {mask_path}. Запись пропущена.")
                continue

            mask_bool = mask_array > 128  # Порог на случай, если есть полутона

            # Собираем полный объект предсказания
            prediction = pred_meta.copy()
            prediction['mask'] = mask_bool
            prediction.pop('mask_file')  # Удаляем служебное поле

            results.append(prediction)

        return results