from typing import Dict, Any, List, Tuple
import cv2
import numpy as np
import requests

class NNSegmenter:
    def __init__(self, config: Dict[str, Any]):
        # ожидаем, что в config передан ключ "server_url"
        self.server_url: str = config.get("server_url", "http://localhost:8000/segment")

    def predict(self, bgr_image: np.ndarray) -> List[Dict[str, Any]]:
        """
        Отправляет картинку на сервер, парсит ответ и возвращает список детекций:
        [
            {
                "mask": np.ndarray,            # bool маска
                "bbox": Tuple[float, float, float, float],
                "class_id": int,
                "confidence": float
            },
            ...
        ]
        """
        # кодируем изображение в PNG
        success, img_encoded = cv2.imencode(".png", bgr_image)
        if not success:
            raise RuntimeError("Failed to encode image")

        files = {
            "file": ("image.png", img_encoded.tobytes(), "image/png")
        }
        resp = requests.post(self.server_url, files=files)
        resp.raise_for_status()
        data = resp.json()

        # преобразуем поля в списки нужных типов
        masks = [np.array(m, dtype=bool) for m in data.get("masks", [])]
        bboxes = [tuple(box) for box in data.get("boxes", [])]
        class_ids = data.get("classes", [])
        confidences = data.get("scores", [])

        # собираем единый список словарей-детекций
        detections: List[Dict[str, Any]] = []
        for mask, bbox, cls, score in zip(masks, bboxes, class_ids, confidences):
            detections.append({
                "mask": mask,
                "bbox": bbox,
                "class_id": cls,
                "confidence": score
            })

        return detections
