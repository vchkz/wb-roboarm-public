# tests/context.py
import os
import sys

# Добавляем корневую директорию проекта (robotic_sorter/) в путь Python,
# чтобы можно было делать импорты вида `from src.datatypes import Scene`.
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))