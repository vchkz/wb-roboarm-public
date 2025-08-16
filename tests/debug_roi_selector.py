import cv2
from src.utils.roi_selector import select_roi_interactive


def debug_roi_selector():
    """
    Функция для отладки интерактивного выбора ROI на изображении.
    Загружает изображение и запускает процесс выбора ROI.
    """
    print("=" * 50)
    print("НАЧАЛО ОТЛАДКИ МОДУЛЯ ВЫБОРА ROI")
    print("=" * 50)

    # Загружаем изображение
    image_path = "../data/scene_01/bgr_image.png"
    image = cv2.imread(image_path)

    if image is None:
        print(f"ОШИБКА: Не удалось загрузить изображение по пути {image_path}")
        return

    # Запускаем интерактивный выбор ROI
    roi = select_roi_interactive(image)

    # Проверяем результат
    if roi is not None:
        x1, y1, x2, y2 = roi
        roi_image = image[y1:y2, x1:x2]
        cv2.imshow("Selected ROI", roi_image)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        print(f"ROI успешно выбран: ({x1}, {y1}) - ({x2}, {y2})")
    else:
        print("ROI не был выбран.")

if __name__ == "__main__":
    debug_roi_selector()
