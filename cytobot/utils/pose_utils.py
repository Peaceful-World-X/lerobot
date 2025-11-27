from dataclasses import dataclass
from typing import List

import numpy as np


def quaternion_to_euler(quat):
    """将四元数[x,y,z,w]转换为欧拉角(roll,pitch,yaw)"""
    x, y, z, w = quat

    # Roll (x-axis rotation)
    sinr_cosp = 2 * (w * x + y * z)
    cosr_cosp = 1 - 2 * (x * x + y * y)
    roll = np.arctan2(sinr_cosp, cosr_cosp)

    # Pitch (y-axis rotation)
    sinp = 2 * (w * y - z * x)
    if abs(sinp) >= 1:
        pitch = np.copysign(np.pi / 2, sinp)
    else:
        pitch = np.arcsin(sinp)

    # Yaw (z-axis rotation)
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)

    return roll, pitch, yaw


def quaternion_multiply(q1, q2):
    """四元数乘法 q1 * q2"""
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2

    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2

    return np.array([w, x, y, z])


def quaternion_conjugate(q):
    """四元数共轭（求逆）"""
    w, x, y, z = q
    return np.array([w, -x, -y, -z])


def quaternion_to_rotation_matrix(q):
    """将四元数转换为旋转矩阵"""
    w, x, y, z = q

    # 归一化四元数
    norm = np.sqrt(w*w + x*x + y*y + z*z)
    if norm < 1e-6:
        return np.eye(3)

    w, x, y, z = w/norm, x/norm, y/norm, z/norm

    # 构建旋转矩阵
    R = np.array([
        [1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y)],
        [2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x)],
        [2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y)]
    ])

    return R


def euler_to_quaternion_cytobot(roll, pitch, yaw):
    """
    将欧拉角转换为四元数 - 匹配C++的FromEulerAngles
    输入: roll, pitch, yaw (弧度)
    返回: [w, x, y, z]
    """
    # 匹配OVR::Quat<float>::FromEulerAngles的实现
    cy = np.cos(yaw * 0.5)
    sy = np.sin(yaw * 0.5)
    cp = np.cos(pitch * 0.5)
    sp = np.sin(pitch * 0.5)
    cr = np.cos(roll * 0.5)
    sr = np.sin(roll * 0.5)

    w = cr * cp * cy + sr * sp * sy
    x = sr * cp * cy - cr * sp * sy
    y = cr * sp * cy + sr * cp * sy
    z = cr * cp * sy - sr * sp * cy

    return np.array([w, x, y, z])


def euler_to_rotation_matrix(roll, pitch, yaw):
    """将欧拉角转换为旋转矩阵（ZYX顺序）"""
    # 计算各轴的旋转矩阵
    # Roll (X轴)
    Rx = np.array([
        [1, 0, 0],
        [0, np.cos(roll), -np.sin(roll)],
        [0, np.sin(roll), np.cos(roll)]
    ])

    # Pitch (Y轴)
    Ry = np.array([
        [np.cos(pitch), 0, np.sin(pitch)],
        [0, 1, 0],
        [-np.sin(pitch), 0, np.cos(pitch)]
    ])

    # Yaw (Z轴)
    Rz = np.array([
        [np.cos(yaw), -np.sin(yaw), 0],
        [np.sin(yaw), np.cos(yaw), 0],
        [0, 0, 1]
    ])

    # 组合旋转矩阵 (ZYX顺序)
    R = Rz @ Ry @ Rx
    return R


def rotation_matrix_to_euler(R):
    """从旋转矩阵提取欧拉角(ZYX顺序)"""
    sy = np.sqrt(R[0,0]**2 + R[1,0]**2)
    singular = sy < 1e-6

    if not singular:
        roll = np.arctan2(R[2,1], R[2,2])
        pitch = np.arctan2(-R[2,0], sy)
        yaw = np.arctan2(R[1,0], R[0,0])
    else:
        roll = np.arctan2(-R[1,2], R[1,1])
        pitch = np.arctan2(-R[2,0], sy)
        yaw = 0

    return roll, pitch, yaw


def quaternion_slerp(q1, q2, t):
    """四元数球面线性插值"""
    # 归一化
    q1 = q1 / np.linalg.norm(q1)
    q2 = q2 / np.linalg.norm(q2)

    # 计算夹角
    dot = np.dot(q1, q2)

    # 如果夹角接近180度，选择短路径
    if dot < 0.0:
        q2 = -q2
        dot = -dot

    # 如果夹角很小，使用线性插值
    if dot > 0.9995:
        result = q1 + t * (q2 - q1)
        return result / np.linalg.norm(result)

    # 球面插值
    theta = np.arccos(dot)
    theta_t = theta * t

    q3 = q2 - q1 * dot
    q3 = q3 / np.linalg.norm(q3)

    return q1 * np.cos(theta_t) + q3 * np.sin(theta_t)


def transform_matrix_to_pose_6d(transform: np.ndarray) -> list:
    """将4x4变换矩阵转换为6D位姿 [x, y, z, roll, pitch, yaw]"""
    position = transform[:3, 3]
    rotation_matrix = transform[:3, :3]
    roll, pitch, yaw = rotation_matrix_to_euler(rotation_matrix)

    return [float(position[0]), float(position[1]), float(position[2]),
            float(roll), float(pitch), float(yaw)]


def pose_6d_to_transform(pose: list[float]) -> np.ndarray:
    """将6D位姿 [x, y, z, roll, pitch, yaw] 转换为4x4齐次变换矩阵"""
    if pose is None or len(pose) < 6:
        raise ValueError("pose 必须包含 [x, y, z, roll, pitch, yaw]")

    x, y, z, roll, pitch, yaw = pose[:6]
    rotation_matrix = euler_to_rotation_matrix(roll, pitch, yaw)

    transform = np.eye(4)
    transform[:3, :3] = rotation_matrix
    transform[:3, 3] = [x, y, z]
    return transform

