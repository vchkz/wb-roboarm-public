import numpy as np
import math
from sklearn.decomposition import PCA
from scipy.spatial import cKDTree
from .. import datatypes as dt

class GraspPlanner:
    """
    Планировщик точки схвата на основе метода диагоналей с анализом ориентации поверхности.
    Сначала находится оптимальная точка для схвата на верхней поверхности объекта.
    Затем в этой точке анализируется нормаль к поверхности для определения
    оптимальной ориентации схвата (roll, pitch, yaw).
    """

    def __init__(self, config: dict):
        self.config = config
        print("Grasp Planner initialized (Diagonal Strategy with Surface Angle Detection).")

    def calculate_point_normal(self, point_cloud, point_idx, k_neighbors=10):
        """
        Вычисляет нормаль к поверхности в заданной точке используя k ближайших соседей.
        
        Args:
            point_cloud: массив точек облака
            point_idx: индекс точки для которой вычисляется нормаль
            k_neighbors: количество соседних точек для анализа
        
        Returns:
            normal: нормализованный вектор нормали (3D)
        """
        if len(point_cloud) < k_neighbors:
            k_neighbors = len(point_cloud)
        
        # Построение дерева для быстрого поиска соседей
        tree = cKDTree(point_cloud)
        
        # Найти k ближайших соседей
        distances, indices = tree.query(point_cloud[point_idx], k=k_neighbors+1)
        neighbor_points = point_cloud[indices[1:]]  # исключаем саму точку
        
        # Использование PCA для определения нормали
        # Нормаль - это собственный вектор с наименьшим собственным значением
        pca = PCA(n_components=3)
        pca.fit(neighbor_points)
        
        # Нормаль соответствует последнему главному компоненту (наименьшая дисперсия)
        normal = pca.components_[-1]
        
        # Нормализация
        normal = normal / np.linalg.norm(normal)
        
        return normal
    
    def calculate_surface_angles_at_point(self, normal):
        """
        Вычисляет углы поверхности относительно всех трех плоскостей координат.
        
        Args:
            normal: нормализованный вектор нормали
        
        Returns:
            angles: словарь с углами относительно XY, XZ, YZ плоскостей (в радианах)
        """
        nx, ny, nz = normal
        
        # Угол с плоскостью XY (угол между нормалью и осью Z)
        angle_xy = math.acos(abs(nz))
        
        # Угол с плоскостью XZ (угол между нормалью и осью Y)  
        angle_xz = math.acos(abs(ny))
        
        # Угол с плоскостью YZ (угол между нормалью и осью X)
        angle_yz = math.acos(abs(nx))
        
        return {
            'xy_plane': angle_xy,  # угол с плоскостью XY
            'xz_plane': angle_xz,  # угол с плоскостью XZ  
            'yz_plane': angle_yz   # угол с плоскостью YZ
        }
    
    def analyze_surface_orientation(self, point_cloud, grasp_position):
        """
        Анализирует ориентацию поверхности в точке схвата.
        
        Args:
            point_cloud: облако точек объекта
            grasp_position: позиция для схвата
        
        Returns:
            surface_info: информация о поверхности включая углы и нормаль
        """
        # Найти ближайшую точку к позиции схвата
        distances = np.linalg.norm(point_cloud - grasp_position, axis=1)
        closest_idx = np.argmin(distances)
        
        # Вычислить нормаль в точке схвата
        normal = self.calculate_point_normal(point_cloud, closest_idx)
        
        # Убедимся, что нормаль направлена вверх (положительная компонента Z)
        if normal[2] < 0:
            normal = -normal

        # Вычислить углы поверхности
        surface_angles = self.calculate_surface_angles_at_point(normal)
        
        # Определить оптимальную ориентацию схвата на основе нормали
        # Если поверхность близка к горизонтальной, используем стандартный подход сверху
        if surface_angles['xy_plane'] < math.pi/4:  # менее 45 градусов
            grasp_rpy = (math.pi, 0.0, 0.0)  # стандартный захват сверху
        else:
            # Для наклонных поверхностей адаптируем ориентацию
            # Вычисляем углы поворота на основе нормали
            roll = math.atan2(normal[1], normal[2])
            pitch = math.atan2(-normal[0], math.sqrt(normal[1]**2 + normal[2]**2))
            yaw = 0.0  # базовое значение
            grasp_rpy = (roll, pitch, yaw)
        
        return {
            'normal': normal,
            'angles': surface_angles,
            'grasp_orientation': grasp_rpy,
            'surface_type': 'horizontal' if surface_angles['xy_plane'] < math.pi/4 else 'inclined'
        }

    @staticmethod
    def line_intersection(p1, p2, p3, p4):
        """
        Находит точку пересечения двух линий, заданных точками (p1, p2) и (p3, p4).
        Возвращает None, если линии параллельны или не пересекаются.
        """
        x1, y1 = p1
        x2, y2 = p2
        x3, y3 = p3
        x4, y4 = p4

        denominator = (y4 - y3) * (x2 - x1) - (x4 - x3) * (y2 - y1)

        if abs(denominator) < 1e-6:
            return None

        ua = ((x4 - x3) * (y1 - y3) - (y4 - y3) * (x1 - x3)) / denominator

        x = x1 + ua * (x2 - x1)
        y = y1 + ua * (y2 - y1)
        return np.array([x, y])

    def process(self, target_object: dt.DetectedObject) -> None:
        if target_object.point_cloud is None or len(target_object.point_cloud) < 10:
            print(
                f"  [GraspPlanner] WARN: У объекта {target_object.id} недостаточно точек "
                f"({len(target_object.point_cloud) if target_object.point_cloud is not None else 0}). Схват невозможен."
            )
            target_object.best_grasp_pose = None
            return
        
        point_cloud = target_object.point_cloud

        # 1. Поиск оптимальной ПОЗИЦИИ для схвата
        z_threshold = np.percentile(point_cloud[:, 2], 75)
        upper_points = point_cloud[point_cloud[:, 2] >= z_threshold]
        
        grasp_position = np.mean(point_cloud, axis=0)

        if len(upper_points) >= 4:
            try:
                from scipy.spatial import ConvexHull

                xy_points = upper_points[:, :2]
                hull = ConvexHull(xy_points)
                hull_points = xy_points[hull.vertices]

                diagonals = []
                n = len(hull_points)
                for i in range(n):
                    opposite_idx = (i + n // 2) % n
                    diagonals.append((hull_points[i], hull_points[opposite_idx]))

                intersections = []
                for i in range(len(diagonals)):
                    for j in range(i + 1, len(diagonals)):
                        inter_point = self.line_intersection(diagonals[i][0], diagonals[i][1],
                                                             diagonals[j][0], diagonals[j][1])
                        if inter_point is not None:
                            intersections.append(inter_point)

                if intersections:
                    mean_intersection = np.mean(intersections, axis=0)
                    xy_distances = np.linalg.norm(upper_points[:, :2] - mean_intersection, axis=1)
                    closest_indices = np.argsort(xy_distances)[:5]
                    grasp_position = upper_points[closest_indices[np.argmax(upper_points[closest_indices, 2])]]
                else:
                    grasp_position = np.mean(upper_points, axis=0)
                    print("  [GraspPlanner] WARN: Пересечения диагоналей не найдены. Используется центр верхних точек.")
            
            except ImportError:
                print("  [GraspPlanner] WARN: scipy не установлен. Используется упрощенный метод.")
                grasp_position = upper_points[np.argmax(upper_points[:, 2])]
        else:
            print(
                f"  [GraspPlanner] WARN: Недостаточно точек в верхнем слое ({len(upper_points)}). Используется центр масс.")
            grasp_position = np.mean(point_cloud, axis=0)

        # 2. Анализ поверхности и определение ОРИЕНТАЦИИ схвата
        try:
            surface_info = self.analyze_surface_orientation(point_cloud, grasp_position)
            grasp_rpy = surface_info['grasp_orientation']
            
            print(f"  [GraspPlanner] Анализ поверхности для объекта {target_object.id}:")
            print(f"    -> Нормаль поверхности: {np.round(surface_info['normal'], 4)}")
            print(f"    -> Угол с плоскостью XY: {math.degrees(surface_info['angles']['xy_plane']):.2f}°")
            print(f"    -> Тип поверхности: {surface_info['surface_type']}")
            
        except Exception as e:
            print(f"  [GraspPlanner] WARN: Ошибка анализа поверхности: {e}")
            # Возврат к стандартной ориентации в случае ошибки
            grasp_rpy = (math.pi, 0.0, 0.0)
        
        # Создание карты присосок
        suction_map = np.ones((3, 3), dtype=bool)
        
        # Создаем экземпляр GraspPose с обновленной ориентацией
        best_grasp = dt.GraspPose(
            position=grasp_position,
            rpy=grasp_rpy,
            suction_map=suction_map,
        )
        
        target_object.best_grasp_pose = best_grasp
        
        print(f"  [GraspPlanner] Схват для объекта {target_object.id} спланирован.")
        print(f"    -> Позиция: {np.round(grasp_position, 4)}")
        print(f"    -> Ориентация RPY (rad): {tuple(round(a, 4) for a in grasp_rpy)}")
        print(f"    -> Ориентация RPY (deg): {tuple(round(math.degrees(a), 2) for a in grasp_rpy)}")