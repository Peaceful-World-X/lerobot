from dataclasses import dataclass
from typing import List

import numpy as np


# ==================== 末端执行器位姿 ====================
@dataclass
class PoseList:
    """末端执行器6D位姿（列表形式）：[x, y, z, roll, pitch, yaw]"""
    pose: List[float]

    def __post_init__(self):
        if len(self.pose) != 6:
            raise ValueError(f"PoseList需要6个元素，当前为{len(self.pose)}个")


@dataclass
class PoseNp:
    """末端执行器6D位姿（numpy数组）：position(np.array[3]) + orientation(np.array[3])"""
    position: np.ndarray
    orientation: np.ndarray

    def __post_init__(self):
        self.position = np.asarray(self.position, dtype=float).reshape(-1)
        self.orientation = np.asarray(self.orientation, dtype=float).reshape(-1)
        if self.position.shape != (3,):
            raise ValueError(f"PoseNp.position 需要形状为(3,)的一维数组，当前为{self.position.shape}")
        if self.orientation.shape != (3,):
            raise ValueError(f"PoseNp.orientation 需要形状为(3,)的一维数组，当前为{self.orientation.shape}")


@dataclass
class PoseWithVel:
    """末端执行器位姿+速度：位置(x,y,z) + 欧拉角(r,p,w) + 线速度(vx,vy,vz) + 角速度(wr,wp,ww)"""
    x: float = 0.0   # X轴位置 (米)
    y: float = 0.0   # Y轴位置 (米)
    z: float = 0.0   # Z轴位置 (米)
    r: float = 0.0   # Roll-绕X轴旋转 (弧度)
    p: float = 0.0   # Pitch-绕Y轴旋转 (弧度)
    w: float = 0.0   # Yaw-绕Z轴旋转 (弧度)
    vx: float = 0.0  # X轴线速度 (米/秒)
    vy: float = 0.0  # Y轴线速度 (米/秒)
    vz: float = 0.0  # Z轴线速度 (米/秒)
    wr: float = 0.0  # Roll角速度 (弧度/秒)
    wp: float = 0.0  # Pitch角速度 (弧度/秒)
    ww: float = 0.0  # Yaw角速度 (弧度/秒)


# ==================== 关节角度 ====================
@dataclass
class JointList:
    """机械臂6关节角度（列表形式）：joint[0]=j1, joint[1]=j2, joint[2]=j3,joint[3]=j4, joint[4]=j5, joint[5]=j6
    1. JointList([0.1, 0.2, 0.3, 0.4, 0.5, 0.6])  # 直接传列表
    2. JointList(robot_state)                      # 从RobotState自动提取
    3. JointList.from_robot_state(robot_state)     # 类方法（显式）
    """
    joint: List[float]

    def __init__(self, joint):
        """初始化关节角度列表"""
        if hasattr(joint, 'j1') and hasattr(joint, 'j6'):
            self.joint = [joint.j1, joint.j2, joint.j3, joint.j4, joint.j5, joint.j6]
        else:
            self.joint = list(joint)

        if len(self.joint) != 6:
            raise ValueError(f"JointList需要6个关节角度，当前为{len(self.joint)}个")

# ==================== 夹爪状态 ====================
@dataclass
class GripperStruct:
    """夹爪4维状态（结构体形式）
    支持两种初始化方式:
    1. GripperStruct(pct=0.5, vel=0.1, tor=0.2)  # 直接传参数
    2. GripperStruct(robot_state)                 # 从RobotState自动提取
    """
    pct: float = 0.0    # 开度 (0~1)
    vel: float = 0.0    # 速度 (毫米/秒)
    tor: float = 0.0    # 力矩 (牛顿·米)

    def __init__(self, pct=None, vel=None, tor=None):
        if hasattr(pct, 'grip_pct'):
            self.pct = pct.grip_pct
            self.vel = pct.grip_vel
            self.tor = pct.grip_tor
        else:
            self.pct = pct if pct is not None else 0.0
            self.vel = vel if vel is not None else 0.0
            self.tor = tor if tor is not None else 0.0


# ==================== 机器人完整状态 ====================
@dataclass
class RobotState:
    """机器人完整状态（结构体形式）：末端位姿 + 关节角度 + 夹爪开合度"""
    # 末端执行器位姿
    x: float = 0.0  # X轴位置 (米)
    y: float = 0.0  # Y轴位置 (米)
    z: float = 0.0  # Z轴位置 (米)
    r: float = 0.0  # Roll-绕X轴旋转 (弧度)
    p: float = 0.0  # Pitch-绕Y轴旋转 (弧度)
    w: float = 0.0  # Yaw-绕Z轴旋转 (弧度)

    # 末端执行器速度
    vx: float = 0.0  # X轴线速度 (米/秒)
    vy: float = 0.0  # Y轴线速度 (米/秒)
    vz: float = 0.0  # Z轴线速度 (米/秒)
    wr: float = 0.0  # Roll角速度 (弧度/秒)
    wp: float = 0.0  # Pitch角速度 (弧度/秒)
    ww: float = 0.0  # Yaw角速度 (弧度/秒)

    # 关节角度
    j1: float = 0.0  # 关节1角度 (弧度)
    j2: float = 0.0  # 关节2角度 (弧度)
    j3: float = 0.0  # 关节3角度 (弧度)
    j4: float = 0.0  # 关节4角度 (弧度)
    j5: float = 0.0  # 关节5角度 (弧度)
    j6: float = 0.0  # 关节6角度 (弧度)

    # 关节速度
    j1_vel: float = 0.0  # 关节1角速度 (弧度/秒)
    j2_vel: float = 0.0  # 关节2角速度 (弧度/秒)
    j3_vel: float = 0.0  # 关节3角速度 (弧度/秒)
    j4_vel: float = 0.0  # 关节4角速度 (弧度/秒)
    j5_vel: float = 0.0  # 关节5角速度 (弧度/秒)
    j6_vel: float = 0.0  # 关节6角速度 (弧度/秒)

    # 关节扭矩
    j1_tor: float = 0.0  # 关节1角关节扭矩（牛顿·米）
    j2_tor: float = 0.0  # 关节2角关节扭矩（牛顿·米）
    j3_tor: float = 0.0  # 关节3角关节扭矩（牛顿·米）
    j4_tor: float = 0.0  # 关节4角关节扭矩（牛顿·米）
    j5_tor: float = 0.0  # 关节5角关节扭矩（牛顿·米）
    j6_tor: float = 0.0  # 关节6角关节扭矩（牛顿·米）

    # 夹爪状态
    grip_pct: float = 0.0  # 夹爪开度 (0~1)
    grip_vel: float = 0.0  # 速度 (米/秒)
    grip_tor: float = 0.0  # 力矩 (牛顿·米)
