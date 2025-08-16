# robotic_sorter/src/perception/segmentation/__init__.py

# "Поднимаем" главный фасадный класс на уровень пакета.
# Это скрывает от остальной части программы детали реализации.
from .hybrid_segmenter import HybridSegmenter

# Мы НЕ экспортируем NNSegmenter, ClassicalSegmenter или FusionEngine,
# так как они являются внутренней деталью реализации HybridSegmenter.