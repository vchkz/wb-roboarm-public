import numpy as np
# Предполагается, что dt.Scene и dt.Object определены где-то еще.
# Для тестирования можно создать простые заглушки:
# from types import SimpleNamespace
# dt = SimpleNamespace(Scene=SimpleNamespace, Object=SimpleNamespace)

from .. import datatypes as dt


class Prioritizer:
    """
    Определяет приоритет захвата объектов в сцене.
    Вычисляет приоритет для каждого объекта на основе метрик:
    - confidence: уверенность модели в распознавании объекта.
    - average_height: средняя высота объекта относительно "пола" сцены.
    - max_height: максимальная высота объекта (самая близкая к камере точка).

    Метрики взвешиваются согласно конфигурации.
    """

    def __init__(self, config: dict):
        """
        Инициализирует prioritizer с параметрами из конфига.

        Args:
            config (dict): Словарь с параметрами.
                weights: dict, веса метрик (confidence, average_height, max_height)
        """
        self.weights = config.get("weights", {
            "confidence": 1.0,
            "average_height": 1.0,
            "max_height": 1.0,
        })
        print("Prioritizer initialized with weights:", self.weights)

    def process(self, scene: dt.Scene) -> None:
        """
        Вычисляет и присваивает priority_score для каждого объекта.

        Args:
            scene (dt.Scene): сцена с атрибутом objects (list объектов).
        """
        objs = scene.objects
        if not objs:
            return

        # --- Шаг 1: Найти "пол" сцены (максимальное значение Z) ---
        all_z_coords = []
        for obj in objs:
            if obj.point_cloud is not None and obj.point_cloud.size > 0:
                all_z_coords.extend(obj.point_cloud[:, 2])

        # Если в сцене вообще нет точек, приоритезация невозможна
        if not all_z_coords:
            for obj in objs:
                obj.priority_score = obj.confidence * self.weights.get("confidence", 1.0)
            scene.objects.sort(key=lambda o: o.priority_score, reverse=True)
            print("Warning: No point clouds found in scene. Prioritizing by confidence only.")
            return

        z_floor = np.max(all_z_coords)

        # --- Шаг 2: Рассчитать баллы для каждого объекта ---
        w_conf = self.weights.get("confidence", 1.0)
        w_avg_h = self.weights.get("average_height", 1.0)
        w_max_h = self.weights.get("max_height", 1.0)

        for obj in objs:
            # 1) Уверенность модели (положительный балл)
            conf_score = obj.confidence * w_conf

            avg_height_score = 0.0
            max_height_score = 0.0

            if obj.point_cloud is not None and obj.point_cloud.size > 0:
                z_coords = obj.point_cloud[:, 2]

                # 2) Средняя высота относительно "пола"
                # Чем меньше средний Z, тем больше разница с z_floor, тем выше балл
                average_z = np.mean(z_coords)
                avg_height_score = (z_floor - average_z) * w_avg_h

                # 3) Максимальная высота относительно "пола"
                # Самая высокая точка - это точка с МИНИМАЛЬНЫМ Z.
                min_z = np.min(z_coords)
                max_height_score = (z_floor - min_z) * w_max_h

            # Итоговый подсчет приоритета (теперь все компоненты положительные)
            total_score = conf_score + avg_height_score + max_height_score
            obj.priority_score = total_score

        # Сортируем список объектов по убыванию приоритета
        scene.objects.sort(key=lambda o: o.priority_score, reverse=True)

        # Выводим информацию для отладки
        if scene.objects:
            print(f"Objects prioritized. Top 5 scores: {[round(o.priority_score, 3) for o in scene.objects[:5]]}")
        else:
            print("No objects to prioritize.")