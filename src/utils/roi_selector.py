import cv2
import numpy as np
from typing import Optional, Tuple


class _ROISelector:
    def __init__(self, image: np.ndarray):
        self.original_image = image
        self.clone = self.original_image.copy()  # Рабочая копия для отображения
        self.start_point: Optional[Tuple[int, int]] = None
        self.roi_result: Optional[Tuple[int, int, int, int]] = None
        self.window_name = "Выберите область и отпустите кнопку мыши"

    def _mouse_callback(self, event: int, x: int, y: int, flags: int, param: dict):
        # При нажатии левой кнопки мыши - запоминаем начальную точку
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start_point = (x, y)
            self.roi_result = None  # Сбрасываем результат при новой попытке

        # При движении мыши с зажатой кнопкой - рисуем прямоугольник
        elif event == cv2.EVENT_MOUSEMOVE and self.start_point is not None:
            # Рисуем на свежей копии, чтобы избежать "грязных" следов от старых рамок
            temp_image = self.clone.copy()
            # Используем синий цвет (BGR), он хорошо виден
            cv2.rectangle(temp_image, self.start_point, (x, y), (255, 0, 0), 2)
            cv2.imshow(self.window_name, temp_image)

        # Когда отпускаем кнопку - фиксируем результат и выходим
        elif event == cv2.EVENT_LBUTTONUP and self.start_point is not None:
            end_point = (x, y)

            x1, y1 = self.start_point
            x2, y2 = end_point

            # Обеспечиваем правильный порядок координат (x_min, y_min) - (x_max, y_max)
            x_min, x_max = min(x1, x2), max(x1, x2)
            y_min, y_max = min(y1, y2), max(y1, y2)

            # Проверяем, что область не нулевая
            if x_min < x_max and y_min < y_max:
                self.roi_result = (x_min, y_min, x_max, y_max)

            # Сбрасываем начальную точку, чтобы прекратить рисование
            self.start_point = None

    def run(self) -> Optional[Tuple[int, int, int, int]]:
        cv2.namedWindow(self.window_name)
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

        print("\n--- Выбор рабочей области (ROI) ---")
        print("Инструкция: Зажмите левую кнопку мыши, выделите область и отпустите кнопку.")
        print("Окно закроется автоматически.")

        # Отображаем начальное изображение
        cv2.imshow(self.window_name, self.clone)

        # Цикл ждет, пока в _mouse_callback не будет определен результат (roi_result)
        # или пока пользователь не закроет окно крестиком
        while self.roi_result is None:
            # Ожидание 10 мс, чтобы не нагружать процессор
            key = cv2.waitKey(10) & 0xFF

            # Проверка, не закрыл ли пользователь окно вручную
            # 0.0 - свойство окна, когда оно видимо. < 1 - окно закрыто.
            if cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                break

        cv2.destroyAllWindows()

        if self.roi_result:
            print(f" -> ROI успешно выбран: {self.roi_result}")
        else:
            print(" -> Выбор ROI отменен (окно было закрыто).")

        return self.roi_result


def select_roi_interactive(image: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """
    Открывает интерактивное окно и позволяет пользователю выбрать прямоугольную
    рабочую область (Region of Interest) с помощью мыши.

    Инструкция:
    1. Зажмите левую кнопку мыши и выделите нужную область.
    2. Отпустите кнопку мыши, чтобы подтвердить выбор.
    3. Окно закроется автоматически.

    Args:
        image (np.ndarray): BGR изображение, на котором будет производиться разметка.

    Returns:
        Кортеж (x_min, y_min, x_max, y_max) с координатами ROI,
        или None, если пользователь закрыл окно, не выбрав область.
    """
    selector = _ROISelector(image)
    return selector.run()