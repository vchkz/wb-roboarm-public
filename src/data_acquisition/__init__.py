# robotic_sorter/src/data_acquisition/__init__.py

#from .camera_realsense import RealSenseCamera

# src/data_acquisition/__init__.py

# старое:
# from .camera_realsense import RealSenseCamera

# новое:
try:
    from .camera_realsense import RealSenseCamera
except ImportError:
    # pyrealsense2 или что‑то ещё недоступно — не ломать пакет
    RealSenseCamera = None
from .image_preprocessing import ImagePreprocessor

# Это позволяет импортировать класс как:
# from src.data_acquisition import RealSenseCamera
# вместо:
# from src.data_acquisition.camera_realsense import RealSenseCamera