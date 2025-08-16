# src/utils/opencv_utils.py
import cv2
import numpy as np
from ..datatypes import Scene

from typing import List, Dict, Any, Optional, Tuple
import numpy as np
import cv2




def show_prioritization_debug_window(scene: Scene) -> int:
    """
    Создает и отображает отладочное окно с результатами приоритезации.

    Окно показывает топ-3 объекта с их контурами, рангом и оценкой.
    Программа останавливается до тех пор, пока пользователь не нажмет любую клавишу в этом окне.

    Args:
        scene: Объект Scene, содержащий bgr_image и список объектов с priority_score.

    Returns:
        int: Код нажатой клавиши (по стандарту OpenCV).
    """
    vis_image = scene.bgr_image.copy()

    if scene.objects:
        # Сортируем объекты по убыванию их оценки приоритета
        sorted_objects = sorted(scene.objects, key=lambda obj: obj.priority_score, reverse=True)
        # Берем до 3х лучших объектов для визуализации
        top_objects = sorted_objects[:3]
        print(f"\n[ВИЗУАЛИЗАЦИЯ] Топ-{len(top_objects)} объектов для отображения:")

        # Цвета для рангов 1, 2, 3 (контур, текст)
        colors = [
            ((0, 255, 0), (200, 255, 200)),  # Ярко-зеленый
            ((0, 255, 255), (200, 255, 255)),  # Желтый/Голубой
            ((255, 0, 255), (255, 200, 255))   # Пурпурный
        ]

        for i, obj in enumerate(top_objects):
            rank = i + 1
            contour_color, text_color = colors[i]

            print(f"  - Ранг {rank}: Объект ID {obj.id}, Оценка: {obj.priority_score:.4f}")

            # Рисуем контур объекта
            contour_mask = obj.mask.astype(np.uint8) * 255
            contours, _ = cv2.findContours(contour_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(vis_image, contours, -1, contour_color, 3)

            # Добавляем текст с рангом и оценкой над bounding box'ом
            x1, y1, _, _ = obj.bbox
            info_text = f"RANK {rank} (Score: {obj.priority_score:.2f})"
            text_pos = (x1, y1 - 10 if y1 > 20 else y1 + 20)
            cv2.putText(vis_image, info_text, text_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, text_color, 2)

    else:
        print("[ВИЗУАЛИЗАЦИЯ] Объекты не найдены.")
        cv2.putText(vis_image, "No objects found", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    print("\nОкно отладки открыто. Нажмите любую клавишу в окне для продолжения или 'q' для выхода.")

    cv2.imshow("Prioritization Debug", vis_image)
    key_pressed = cv2.waitKey(0)  # Ждем нажатия любой клавиши и сохраняем ее код
    cv2.destroyAllWindows()  # Закрываем окно после нажатия

    return key_pressed

def draw_scene_diagnostics(scene: Scene) -> np.ndarray:
    """
    Создает диагностическое изображение со всеми объектами, их bbox, приоритетами и точками схвата.
    Возвращает BGR изображение.
    """
    vis_image = scene.bgr_image.copy()

    for obj in scene.objects:
        # Рисуем bbox
        x1, y1, x2, y2 = obj.bbox
        color = (0, 255, 0)
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)

        # Пишем текст с приоритетом
        text = f"ID: {obj.id}, P: {obj.priority_score:.2f}"
        cv2.putText(vis_image, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # Рисуем точку схвата, если она есть
        if obj.best_grasp_pose:
            # ... (нужно будет преобразовать 3D точку схвата обратно в 2D пиксели)
            pass

    # Выделяем лучший объект
    best_obj = scene.get_best_object()
    if best_obj:
        x1, y1, x2, y2 = best_obj.bbox
        cv2.rectangle(vis_image, (x1, y1), (x2, y2), (0, 255, 255), 4)  # Желтая рамка

    return vis_image





def get_bbox_from_mask(mask: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """
    Вычисляет ограничивающий прямоугольник (bounding box) из бинарной маски.

    Args:
        mask (np.ndarray): 2D бинарная маска.

    Returns:
        Кортеж (x_min, y_min, x_max, y_max) или None, если маска пуста.
    """
    rows = np.any(mask, axis=1)
    cols = np.any(mask, axis=0)
    if not np.any(rows) or not np.any(cols):
        return None
    ymin, ymax = np.where(rows)[0][[0, -1]]
    xmin, xmax = np.where(cols)[0][[0, -1]]
    return int(xmin), int(ymin), int(xmax), int(ymax)


import numpy as np
import cv2
from typing import List, Dict, Any, Optional, Tuple

def draw_detections(
        image: np.ndarray,
        detections: List[Dict[str, Any]],
        class_map: Optional[Dict[int, str]] = None,
        color_map: Optional[Dict[int, Tuple[int, int, int]]] = None,
        alpha: float = 0.4
) -> np.ndarray:
    """
    Draws detection results (masks, bboxes, labels) on the image.
    Improvements:
    - Accepts mask arrays of bool or numeric type (thresholded at 0.5).
    - Ensures overlay blending correctly uses the image as background.
    - Safely copies initial color_map.
    - Proper label background with baseline.
    """
    # Copy image to draw on
    vis_image = image.copy()

    # Initialize maps
    class_map = class_map or {}
    local_color_map = dict(color_map) if color_map else {}

    for det in detections:
        class_id = det.get('class_id')
        if class_id is None:
            continue

        # 1. Color for class
        if class_id not in local_color_map:
            # generate bright color
            local_color_map[class_id] = tuple(int(c) for c in np.random.randint(50, 256, size=3))
        color = local_color_map[class_id]

        # 2. Semi-transparent mask
        mask = det.get('mask')
        if isinstance(mask, np.ndarray) and mask.ndim >= 2:
            # match dimensions
            mask_arr = np.squeeze(mask)
            if mask_arr.shape[:2] == vis_image.shape[:2]:
                # threshold numeric masks
                if mask_arr.dtype != bool:
                    mask_bin = mask_arr > 0.5
                else:
                    mask_bin = mask_arr
                # prepare overlay
                overlay = vis_image.copy()
                overlay[mask_bin] = color
                cv2.addWeighted(overlay, alpha, vis_image, 1 - alpha, 0, vis_image)

        # 3. Bounding box
        bbox = det.get('bbox')
        if bbox and len(bbox) == 4:
            x1, y1, x2, y2 = map(int, bbox)
            cv2.rectangle(vis_image, (x1, y1), (x2, y2), color, 2)

            # 4. Label with background
            class_name = class_map.get(class_id, f"ID:{class_id}")
            confidence = det.get('confidence')
            label = f"{class_name}" + (f" {confidence:.2f}" if confidence is not None else "")
            # get size and baseline
            (w, h), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            # determine label origin
            label_y = y1 - 10 if y1 - 10 > h + baseline else y1 + h + baseline + 10
            # background rectangle
            cv2.rectangle(
                vis_image,
                (x1, label_y - h - baseline),
                (x1 + w, label_y + baseline),
                color,
                cv2.FILLED
            )
            # text
            cv2.putText(
                vis_image,
                label,
                (x1, label_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

    return vis_image
