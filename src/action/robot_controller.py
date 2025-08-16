import time
import math
import numpy as np
import yaml
from scipy.spatial.transform import Rotation
from typing import Dict, Any, Tuple

# Предполагается, что эти импорты работают в вашем окружении
from pulseapi import RobotPulse, position, tool_info, MT_LINEAR, PulseApiException
from src.interfaces import RobotInterface
from src.datatypes import GraspPose  # ВАЖНО: GraspPose теперь должен содержать .position и .rpy


class PulseRobotController(RobotInterface):
    """
    Реализация контроллера для робота Rozum Pulse.
    - Принимает позу для захвата (position, rpy) в СК камеры.
    - Принимает позицию для сброса [x, y, z] в СК робота.
    - Выполняет преобразование позы из СК камеры в СК робота для захвата.
    - Управляет движением для захвата и отпускания.
    - Конфигурация полностью определяется через YAML-файл.
    """

    def __init__(self, robot_config: Dict[str, Any]):
        """
        Инициализирует робота и загружает матрицы трансформации из конфигурации.
        """
        self.config = robot_config
        self.T_cam_to_robot = None
        self.R_fix_orientation = None

        host = self.config.get('host', '10.10.10.20')
        port = self.config.get('port', 8081)
        host_url = f"http://{host}:{port}"

        print(f"Подключение к роботу PULSE по адресу: {host_url}...")
        try:
            self.robot = RobotPulse(host_url)
            self._load_transformations()
            self._setup_robot()
            print("Робот успешно подключен и настроен.")
        except (PulseApiException, KeyError, FileNotFoundError) as e:
            print(f"КРИТИЧЕСКАЯ ОШИБКА: Не удалось инициализировать контроллер. {e}")
            raise

    def _load_transformations(self):
        """Загружает матрицы трансформации из конфигурационного словаря."""
        print("\n--- Загрузка матриц калибровки ---")
        transforms_cfg = self.config.get('transformations')
        if not transforms_cfg:
            raise KeyError("Секция 'transformations' не найдена в конфигурации робота.")

        cam_to_robot_key = 'transformation_matrix_cam_to_robot'
        if cam_to_robot_key not in transforms_cfg:
            raise KeyError(f"Ключ '{cam_to_robot_key}' не найден в секции 'transformations'.")

        self.T_cam_to_robot = np.array(transforms_cfg[cam_to_robot_key])
        self.R_fix_orientation = np.array(transforms_cfg['orientation_correction_r_fix'])

        print("Матрица T_cam_to_robot загружена:")
        print(self.T_cam_to_robot)
        print("\nМатрица коррекции ориентации R_fix загружена:")
        print(self.R_fix_orientation)

    def _setup_robot(self):
        """Применяет начальные настройки к роботу из конфига."""
        tool_cfg = self.config.get('tool', {})
        tcp_offset = tool_cfg.get('tcp_offset_m', [0.0, 0.0, 0.1])
        tcp_orient_deg = tool_cfg.get('tcp_orientation_deg', [0.0, 0.0, 0.0])
        tcp_orient_rad = [math.radians(angle) for angle in tcp_orient_deg]

        gripper = tool_info(
            position(tcp_offset, tcp_orient_rad),
            name=tool_cfg.get('name', 'default_gripper')
        )
        self.robot.change_tool_info(gripper)
        print(f"\nTCP '{gripper.name}' установлен со смещением {tcp_offset} м.")
        # self.robot.set_digital_output_low(self.config.get('ports', {}).get('suction_valve', 1))

    @staticmethod
    def _rpy_to_rotation_matrix(rpy: Tuple[float, float, float], euler_order='xyz') -> np.ndarray:
        """Создает матрицу вращения 3x3 из углов Эйлера (в радианах)."""
        return Rotation.from_euler(euler_order, rpy, degrees=False).as_matrix()

    @staticmethod
    def _matrix_to_rpy(matrix: np.ndarray, euler_order='xyz') -> Tuple[float, ...]:
        """Извлекает (x, y, z, roll, pitch, yaw) из гомогенной матрицы 4x4."""
        x, y, z = matrix[:3, 3]
        r = Rotation.from_matrix(matrix[:3, :3])
        roll, pitch, yaw = r.as_euler(euler_order, degrees=False)
        return x, y, z, roll, pitch, yaw

    def _transform_pose(self, position_cam: np.ndarray, rpy_cam: Tuple[float, float, float]) -> np.ndarray:
        """
        Полный цикл трансформации: из (position, rpy) в СК камеры в
        финальную матрицу позы 4x4 в СК робота.
        """
        print("\n--- Шаг 1: Реконструкция позы в СК камеры ---")
        print(f"Входная позиция (камера): {position_cam}")
        print(f"Входная ориентация RPY (камера): {rpy_cam}")

        # 1. Реконструируем матрицу позы 4x4 в СК камеры из RPY
        rotation_matrix_cam = self._rpy_to_rotation_matrix(rpy_cam)
        pose_matrix_camera = np.identity(4)
        pose_matrix_camera[:3, :3] = rotation_matrix_cam
        pose_matrix_camera[:3, 3] = position_cam
        print("Реконструированная матрица позы в СК камеры:")
        print(pose_matrix_camera)

        print("\n--- Шаг 2: Трансформация в СК робота ---")
        # 2. Трансформируем позу в СК робота (базовое преобразование)
        pose_robot_matrix_calculated = self.T_cam_to_robot @ pose_matrix_camera

        # 3. Применяем матрицу коррекции ориентации R_fix
        R_calculated = pose_robot_matrix_calculated[:3, :3]
        R_final = R_calculated @ self.R_fix_orientation

        # 4. Собираем финальную матрицу позы с исправленной ориентацией
        pose_robot_matrix_final = np.identity(4)
        pose_robot_matrix_final[:3, :3] = R_final
        pose_robot_matrix_final[:3, 3] = pose_robot_matrix_calculated[:3, 3]
        print("\nФинальная скорректированная матрица позы в СК робота:")
        print(pose_robot_matrix_final)

        return pose_robot_matrix_final

    def execute_grasp(self, grasp_pose: GraspPose) -> None:
        """
        Выполняет захват объекта. Поза (position, rpy) задана в СК КАМЕРЫ.
        """
        print("\n--- НАЧАЛО ВЫПОЛНЕНИЯ ЗАХВАТА ---")

        # 1. Трансформация позы из СК камеры в СК робота
        target_pose_robot_matrix = self._transform_pose(
            position_cam=grasp_pose.position,
            rpy_cam=grasp_pose.rpy  # Используем RPY из grasp_pose
        )

        # 2. Загрузка параметров движения из конфига
        kinematics_cfg = self.config.get('kinematics', {})
        speeds_cfg = self.config.get('speeds', {})
        approach_dist = kinematics_cfg.get('approach_distance_m', 0.1)
        approach_speed = speeds_cfg.get('approach_m_s', 0.2)
        grasp_speed = speeds_cfg.get('grasp_m_s', 0.05)

        # 3. Расчет целевых точек и ориентации из финальной матрицы
        x, y, z, roll, pitch, yaw = self._matrix_to_rpy(target_pose_robot_matrix)
        target_p_robot = np.array([x, y, z])

        # Используем РАССЧИТАННУЮ ориентацию, а не фиксированную
        target_pos_robot = position([x, y, z], [roll, pitch, yaw])

        tool_z_vector_robot = target_pose_robot_matrix[:3, 2]
        approach_p_robot = target_p_robot + tool_z_vector_robot * approach_dist
        approach_pos_robot = position(list(approach_p_robot), [roll, pitch, yaw])

        print("\n--- Параметры движения для захвата ---")
        print(
            f"Целевая точка (робот): {np.round(target_p_robot, 4)}, RPY(rad): {[round(i, 4) for i in [roll, pitch, yaw]]}")
        print(f"Точка подхода (робот): {np.round(approach_p_robot, 4)}")

        # 4. Выполнение последовательности движений
        print(f"\n1. Движение к точке подхода...")
        self.robot.set_position(approach_pos_robot, tcp_max_velocity=approach_speed, motion_type=MT_LINEAR)
        self.robot.await_stop()

        print(f"2. Движение к цели для захвата...")
        self.robot.set_position(target_pos_robot, tcp_max_velocity=grasp_speed, motion_type=MT_LINEAR)
        self.robot.await_stop()

        print(f"3. (Имитация) Активация вакуумного захвата.")
        # suction_port = self.config.get('ports', {}).get('suction_valve', 1)
        # suction_delay = self.config.get('timing', {}).get('suction_delay_s', 0.7)
        # self.robot.set_digital_output_high(suction_port)
        # time.sleep(suction_delay)

        print(f"4. Подъем на высоту подхода.")
        self.robot.set_position(approach_pos_robot, tcp_max_velocity=approach_speed, motion_type=MT_LINEAR)
        self.robot.await_stop()

        print("--- ЗАХВАТ УСПЕШНО ВЫПОЛНЕН ---")

    def execute_release(self, release_position_robot: np.ndarray) -> None:
        """
        Выполняет отпускание объекта. Позиция [x, y, z] задана в СК РОБОТА.
        """
        print("\n--- НАЧАЛО ОТПУСКАНИЯ ОБЪЕКТА ---")

        speeds_cfg = self.config.get('speeds', {})
        release_speed = speeds_cfg.get('release_m_s', 0.2)

        x, y, z = release_position_robot
        roll, pitch, yaw = math.pi, 0.0, 0.0  # Фиксированная ориентация "вертикально вниз"
        target_pos_robot = position([x, y, z], [roll, pitch, yaw])

        print("\n--- Параметры движения для сброса ---")
        print(
            f"Целевая точка (робот): {np.round(release_position_robot, 4)}, RPY(rad): {[round(i, 4) for i in [roll, pitch, yaw]]}")

        print(f"1. Движение к точке сброса...")
        self.robot.set_position(target_pos_robot, tcp_max_velocity=release_speed, motion_type=MT_LINEAR)
        self.robot.await_stop()

        print(f"2. (Имитация) Отключение вакуумного захвата.")
        # suction_port = self.config.get('ports', {}).get('suction_valve', 1)
        # release_delay = self.config.get('timing', {}).get('release_delay_s', 0.5)
        # self.robot.set_digital_output_low(suction_port)
        # time.sleep(release_delay)

        print("--- ОТПУСКАНИЕ УСПЕШНО ВЫПОЛНЕНО ---")

    def shutdown(self) -> None:
        """Переводит робота в безопасный режим."""
        print("Завершение работы с роботом, перевод в режим FREEZE.")
        # suction_port = self.config.get('ports', {}).get('suction_valve', 1)
        # self.robot.set_digital_output_low(suction_port)
        self.robot.freeze()