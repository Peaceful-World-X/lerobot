
import contextlib
import json
import logging
import signal
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from timeit import default_timer as timer
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.spatial.transform import Rotation as R

_SRC_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _SRC_FILE.parents[2]
str(_PROJECT_ROOT) in sys.path or sys.path.insert(0, str(_PROJECT_ROOT))

# ———————————————————————————————————————————————————————————————————————————————————————————————————————————————————
def action_from_parquet(file_path: str ) -> List[Dict[str, Any]]:
    """从parquet文件中读取action数据并返回列表"""
    try:
        df = pd.read_parquet(file_path)
        action_data_list = df["action"].dropna().tolist()

        actions = []
        for i, action_data in enumerate(action_data_list):
            action_array = np.asarray(action_data, dtype=np.float32)
            action_dict = {
                "step": i,
                "cartesian_position": action_array[:6] if len(action_array) >= 6 else np.zeros(6),
                "cartesian_velocity": action_array[6:12] if len(action_array) >= 12 else np.zeros(6),
                "gripper_position": action_array[12:13] if len(action_array) >= 13 else np.zeros(1),
            }
            actions.append(action_dict)

        print(f"成功处理 {len(actions)} 个action数据")
        return actions

    except Exception as e:
        print(f"读取parquet文件时出错: {e}")
        return []

def action_from_npz(file_path: str) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """从npz文件中读取action数据，分别返回 gt_actions、 pred_actions、 init_joint 的结构化列表"""
    try:
        data = np.load(file_path)
        gt_actions = data['gt_actions']      # 真实数据
        pred_actions = data['pred_actions']  # 预测数据
        init_joint = data['init_joint']

        def process_actions(action_array_list):
            actions = []
            for i, action_data in enumerate(action_array_list):
                action_array = np.asarray(action_data, dtype=np.float32)
                action_dict = {
                    "step": i,
                    "cartesian_position": action_array[:6] if len(action_array) >= 6 else np.zeros(6),
                    "cartesian_velocity": action_array[7:13] if len(action_array) >= 13 else np.zeros(6),
                    "gripper_position": action_array[6:7] if len(action_array) >= 7 else np.zeros(1),
                }
                actions.append(action_dict)
            return actions

        gt_actions_list = process_actions(gt_actions)
        pred_actions_list = process_actions(pred_actions)

        # print(f"成功处理 {len(gt_actions_list)} 个 gt_actions 数据")
        # print(f"成功处理 {len(pred_actions_list)} 个 pred_actions 数据")

        return gt_actions_list, pred_actions_list, init_joint

    except Exception as e:
        print(f"处理文件 {file_path} 时出错: {e}")
        return [], [], []  # 返回空列表以保证函数健壮性

def action_from_json(file_path: str) -> List[Dict[str, Any]]:
    """从json文件中读取25维action数据并返回列表

    25维数据格式：
    [0:6]   - action（末端执行器）绝对值
    [6:12]  - action delta值
    [12:18] - arm joint 绝对值
    [18:24] - arm_joint delta值
    [24]    - gripper
    """
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        # 尝试不同的可能字段名
        action_data_list = None
        for label in ["actions", "action", "arm_joint"]:
            if label in data:
                action_data_list = data[label]
                break

        if action_data_list is None:
            print("未找到有效的action数据字段")
            return []

        if not isinstance(action_data_list, list):
            print(f"action数据不是列表格式")
            return []

        actions = []
        for i, action_data in enumerate(action_data_list):
            action_array = np.asarray(action_data, dtype=np.float32)

            # 检查数据维度
            if len(action_array) != 25:
                print(f"警告：第{i}个action数据维度为{len(action_array)}，期望25维")
                # 如果维度不足，用零填充
                if len(action_array) < 25:
                    padded_array = np.zeros(25, dtype=np.float32)
                    padded_array[:len(action_array)] = action_array
                    action_array = padded_array
                else:
                    action_array = action_array[:25]  # 截断多余维度

            action_dict = {
                "ef_absolute": action_array[0:6],      # 末端执行器绝对值
                "ef_delta": action_array[6:12],        # 末端执行器delta值
                "joint_absolute": action_array[12:18], # 机械臂关节绝对值
                "joint_delta": action_array[18:24],    # 机械臂关节delta值
                "gripper": action_array[24],           # 夹爪
            }
            actions.append(action_dict)

        print(f"成功处理 {len(actions)} 个25维action数据")
        return actions

    except Exception as e:
        print(f"读取json文件时出错: {e}")
        return []

def convert_25d_to_cartesian_format(data_25d: List[Dict[str, Any]], use_absolute: bool = True) -> List[Dict[str, Any]]:
    """将25维数据格式转换为笛卡尔控制格式

    Args:
        data_25d: 25维格式的数据列表
        use_absolute: True使用绝对值，False使用delta值

    Returns:
        转换为笛卡尔控制格式的数据列表
    """
    cartesian_data = []
    for i, action in enumerate(data_25d):
        if use_absolute:
            # 使用末端执行器绝对值
            cartesian_position = action["ef_absolute"]
        else:
            # 使用末端执行器delta值
            cartesian_position = action["ef_delta"]

        cartesian_data.append({
            "step": i,
            "cartesian_position": cartesian_position,
            "gripper_position": action["gripper"]
        })

    return cartesian_data

def convert_25d_to_joint_format(data_25d: List[Dict[str, Any]], use_absolute: bool = True) -> List[Dict[str, Any]]:
    """将25维数据格式转换为关节控制格式

    Args:
        data_25d: 25维格式的数据列表
        use_absolute: True使用绝对值，False使用delta值

    Returns:
        转换为关节控制格式的数据列表
    """
    joint_data = []
    for i, action in enumerate(data_25d):
        if use_absolute:
            # 使用关节绝对值
            joint_angles = action["joint_absolute"]
        else:
            # 使用关节delta值
            joint_angles = action["joint_delta"]

        joint_data.append({
            "step": i,
            "joint_angles": joint_angles,
            "gripper_position": action["gripper"]
        })

    return joint_data

def convert_old_to_new_frame_matrix(pose_6d, velocity_6d):
    """将旧坐标系的数据  转为 新坐标系数据

    说明：历史原因导致命名与注释易混淆。该函数对输入位姿/速度应用以下规则：
    - 位置：z += 0.006857（正向偏移）
    - 姿态：rx = -rx, ry = -ry, rz = rz + π（随后归一化）
    - 角速度：wx = -wx, wy = -wy, wz 不变

    Args:
        pose_6d: [x, y, z, rx, ry, rz]
        velocity_6d: [vx, vy, vz, wx, wy, wz]
    Returns:
        (pose_transformed, velocity_transformed)
    """
    pos_new = [float(pose_6d[0]), float(pose_6d[1]), float(pose_6d[2]) + 0.006857]
    euler_new = [-float(pose_6d[3]), -float(pose_6d[4]), float(pose_6d[5]) + np.pi]
    rot = R.from_euler('xyz', euler_new)
    euler_new = rot.as_euler('xyz').tolist()
    velocity_new = [
        float(velocity_6d[0]), float(velocity_6d[1]), float(velocity_6d[2]),
        -float(velocity_6d[3]), -float(velocity_6d[4]), float(velocity_6d[5])
    ]
    pose_new = pos_new + euler_new
    return pose_new, velocity_new

def convert_new_to_old_frame_matrix(pose_6d, velocity_6d=[0,0,0,0,0,0]):
    """将新→旧坐标系的逆变换应用到输入

    与 convert_new_to_old_frame_matrix 互为逆变换：
    - 位置：z -= 0.006857
    - 姿态：rx = -rx, ry = -ry, rz = rz - π（随后归一化）
    - 角速度：wx = -wx, wy = -wy, wz 不变

    Args:
        pose_6d: [x, y, z, rx, ry, rz]
        velocity_6d: [vx, vy, vz, wx, wy, wz]
    Returns:
        (pose_transformed, velocity_transformed)
    """
    pos_old = [float(pose_6d[0]), float(pose_6d[1]), float(pose_6d[2]) - 0.006857]
    euler_old = [-float(pose_6d[3]), -float(pose_6d[4]), float(pose_6d[5]) - np.pi]
    rot = R.from_euler('xyz', euler_old)
    euler_old = rot.as_euler('xyz').tolist()
    velocity_old = [
        float(velocity_6d[0]), float(velocity_6d[1]), float(velocity_6d[2]),
        -float(velocity_6d[3]), -float(velocity_6d[4]), float(velocity_6d[5])
    ]
    pose_old = pos_old + euler_old
    return pose_old, velocity_old

def normalize_euler_angles(euler_angles: np.ndarray, seq: str = 'xyz') -> np.ndarray:
    """归一化欧拉角，防止越界导致无效

    该函数使用 scipy 的 Rotation 类来归一化欧拉角，可以正确处理：
    - 越界的欧拉角值（超出 [-π, π] 范围）
    - 万向锁问题
    - 确保欧拉角在有效范围内

    Args:
        euler_angles: 欧拉角数组，形状为 (3,) 或 (N, 3)
                     可以是 [rx, ry, rz] 或 [roll, pitch, yaw] 格式（弧度制）
        seq: 欧拉角序列，默认为 'xyz'（表示旋转顺序为 X-Y-Z）
             可选值：'xyz', 'xzy', 'yxz', 'yzx', 'zxy', 'zyx' 等

    Returns:
        np.ndarray: 归一化后的欧拉角，形状与输入相同
                   范围：rx, ry 通常在 [-π, π]，rz 在 [-π, π]

    Example:
        >>> euler = np.array([3.5, -2.1, 4.8])  # 可能越界的值
        >>> normalized = normalize_euler_angles(euler)
        >>> print(normalized)  # 输出归一化后的值
    """
    euler_angles = np.asarray(euler_angles, dtype=np.float64)
    original_shape = euler_angles.shape

    # 处理输入形状
    if euler_angles.ndim == 1:
        # 单个欧拉角向量 [rx, ry, rz]
        euler_angles = euler_angles.reshape(1, -1)
        is_single = True
    elif euler_angles.ndim == 2:
        # 多个欧拉角向量 [[rx1, ry1, rz1], [rx2, ry2, rz2], ...]
        is_single = False
    else:
        raise ValueError(f"欧拉角数组维度不正确，期望 1 或 2 维，得到 {euler_angles.ndim} 维")

    # 检查维度
    if euler_angles.shape[1] != 3:
        raise ValueError(f"欧拉角数组最后一维必须是 3，得到 {euler_angles.shape[1]}")

    try:
        # 使用 scipy 的 Rotation 类进行归一化
        # from_euler 会自动处理越界值，as_euler 会返回归一化后的值
        rot = R.from_euler(seq, euler_angles)
        normalized = rot.as_euler(seq)

        # 恢复原始形状
        if is_single:
            normalized = normalized.flatten()

        return normalized.astype(np.float32)

    except Exception as e:
        raise ValueError(f"欧拉角归一化失败: {e}") from e

def compute_target_pose_from_relative_action(current_pose: np.ndarray, relative_action: np.ndarray) -> np.ndarray:
    """根据当前位置和相对动作计算目标位姿
    Args:
        current_pose: 当前位姿 [x, y, z, rx, ry, rz]
        relative_action: 相对动作 [dx, dy, dz, drx, dry, drz]
    Returns:
        target_pose: 目标位姿 [x, y, z, rx, ry, rz]
    """
    target_pose = np.zeros(6)

    # 位置增量：直接相加
    target_pose[:3] = relative_action[:3] + current_pose[:3]

    target_pose[3:6] = current_pose[3:6] + relative_action[3:6]

    # NOTE: 归一化欧拉角，防止越界
    # target_pose[3:6] = normalize_euler_angles(target_pose[3:6], seq='xyz')

    # # 旋转增量：使用四元数进行正确的旋转组合
    # try:
    #     # 当前位姿的欧拉角转四元数
    #     current_rotation = R.from_euler('xyz', current_pose[3:6], degrees=False)
    #     current_quat = current_rotation.as_quat()

    #     # 相对旋转的欧拉角转四元数
    #     relative_rotation = R.from_euler('xyz', relative_action[3:6], degrees=False)
    #     relative_quat = relative_rotation.as_quat()

    #     # 四元数组合运算：当前旋转 * 相对旋转
    #     combined_quat = R.from_quat(current_quat) * R.from_quat(relative_quat)
    #     target_pose[3:6] = combined_quat.as_euler('xyz', degrees=False)

    # except Exception as e:
    #     print(f"旋转计算失败，使用简单加法: {e}")
    #     # 备用方案：简单加法（不推荐，但作为后备）
    #     target_pose[3:6] = current_pose[3:6] + relative_action[3:6]

    return target_pose

def compute_target_joint_angles_from_relative_action(current_joints: np.ndarray, relative_action: np.ndarray) -> np.ndarray:
    """根据当前关节角度和相对动作计算目标关节角度
    Args:
        current_joints: 当前关节角度 [j1, j2, j3, j4, j5, j6] (弧度)
        relative_action: 相对动作 [dj1, dj2, dj3, dj4, dj5, dj6] (弧度)
    Returns:
        target_joints: 目标关节角度 [j1, j2, j3, j4, j5, j6] (弧度)
    """
    # 关节角度增量：直接相加
    target_joints = current_joints + relative_action

    # 可选：角度归一化到 [-π, π] 范围
    target_joints = np.arctan2(np.sin(target_joints), np.cos(target_joints))

    return target_joints

# ———————————————————————————————————————————————————————————————————————————————————————————————————————————————————
@contextlib.contextmanager
def prevent_keyboard_interrupt():
    """临时阻止键盘中断，直到保护的代码执行完毕，Ctrl+C中断保护上下文管理器"""
    interrupted = False
    original_handler = signal.getsignal(signal.SIGINT)

    def handler(signum, frame):
        nonlocal interrupted
        interrupted = True

    signal.signal(signal.SIGINT, handler)
    try:
        yield
    finally:
        signal.signal(signal.SIGINT, original_handler)
        if interrupted:
            raise KeyboardInterrupt


# ———————————————————————————————————————————————————————————————————————————————————————————————————————————————————
def setup_logger(name: str,
                level: int = logging.INFO,
                output: str = "both",
                log_dir: Path = Path(__file__).parents[2] / "logs",
                mode: str = "append") -> logging.Logger:
    """设置双输出日志系统（文件 + 控制台），支持选择输出目标和日志模式

    Args:
        name: 日志记录器名称
        level: 日志级别
        output: 输出目标 ("file", "console", "both")
        log_dir: 日志文件目录（默认为项目根目录下的logs文件夹）
        mode: 日志文件模式 ("append" 追加, "overwrite" 覆盖)
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    if logger.handlers:
        return logger

    # 文件处理器：输出到 当前目录的
    if output in ("file", "both"):
        log_dir.mkdir(parents=True, exist_ok=True)
        # 根据模式选择文件打开方式
        if mode == "overwrite":
            file_mode = "w"  # 覆盖模式
        else:  # 默认追加模式
            file_mode = "a"  # 追加模式
        file_handler = logging.FileHandler(log_dir / f"{name}.log", mode=file_mode, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    # 控制台处理器：输出到终端
    if output in ("console", "both"):
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger


# ———————————————————————————————————————————————————————————————————————————————————————————————————————————————————
# 计时工具类
class Timer:
    """自定义计时器类，封装enable_timing检查"""

    def __init__(self, enable_timing: bool = False):
        """初始化计时器

        Args:
            enable_timing: 是否启用计时功能
        """
        self.enable_timing = enable_timing

    def time(self):
        """获取当前时间，如果未启用计时则返回None

        Returns:
            float: 当前时间戳（如果启用计时），否则返回None
        """
        if self.enable_timing:
            return time.time()
        return None

    def elapsed(self, start_time):
        """计算从开始时间到现在的耗时

        Args:
            start_time: 开始时间（由self.time()获得）

        Returns:
            float: 耗时（如果启用计时且start_time不为None），否则返回0
        """
        if self.enable_timing and start_time is not None:
            return time.time() - start_time
        return 0

    def __call__(self):
        """允许Timer实例像函数一样调用，等同于time()方法"""
        return self.time()



def wait_until(condition: Callable[[], bool], timeout: float = 5, poll_delay: float = 0.01):
    """Wait until a condition is met or timeout occurs"""
    start_time = timer()
    while timer() - start_time < timeout:
        if condition():
            return True
        time.sleep(poll_delay)
    return False



# ———————————————————————————————————————————————————————————————————————————————————————————————————————————————————


