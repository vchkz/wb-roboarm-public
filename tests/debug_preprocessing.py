# tests/debug_preprocessing.py

#import context
import yaml
import cv2
from pkg_resources import non_empty_lines

from src.data_acquisition.image_preprocessing import ImagePreprocessor

def main():

    img = cv2.imread('data/scene_01/bgr_image.png')
    if img is None:
        raise FileNotFoundError("Ошибка чтения RGB‑кадра в data/scene_01/bgr_image.png")
    depth = None

    with open("config.yaml") as f:
        cfg = yaml.safe_load(f)

    prep = ImagePreprocessor(cfg['preprocessing'])
    processed = prep.process(img)
    cv2.imshow("Origin", img)
    cv2.imshow("Processed", processed)

    print("Нажмите любую клавишу в окне, чтобы завершить...")
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
