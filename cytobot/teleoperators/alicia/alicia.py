#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
    Cytobot Alicia 6轴同构机械臂操控接口
    Date: 2025-12-02
    Author: Xue Wenyao

    git clone https://github.com/Peaceful-World-X/Alicia-D-SDK.git
    cd Alicia-D-SDK & pip install -e .
"""
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

_SRC_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _SRC_FILE.parents[3]
LOGGER_NAME = "alicia"
CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"
str(_PROJECT_ROOT) in sys.path or sys.path.insert(0, str(_PROJECT_ROOT))
os.environ['ALICIA_D_SDK_NO_LOG'] = '1'

import alicia_d_sdk
import numpy as np
from cytobot.utils.common import setup_logger
from cytobot.utils.pose_utils import *
from cytobot.utils.robot_state import JointList, RobotState

# ========================================================================================================
@dataclass(slots=True)
class RawAliciaData:
    gripper: Optional[float]                # 夹爪开合度 (0~1)
    joint: Optional[list[float]]            # 6轴关节角度 (弧度)
    position: Optional[np.ndarray]          # 末端位置 [x,y,z] (米)
    euler: Optional[np.ndarray]             # 末端欧拉角 [roll, pitch, yaw] (弧度)
    quaternion: Optional[np.ndarray]        # 末端四元数 [qx, qy, qz, qw]
    transform: Optional[np.ndarray]         # 4x4齐次变换矩阵
    button_TB: bool                         # 同步控制按键
    button_SD: bool                         # 机械臂锁定按键


# ========================================================================================================
@dataclass(kw_only=True, slots=True)
class AliciaConfig():
    """Alicia遥操作器配置"""
    debug: bool = False
    log_out: str = "both"
    joint_direction_map: list[int] = field(default_factory=lambda: [1, -1, -1, -1, -1, -1])
    joint_error_threshold: float = 10.0     # 最大同步控制角度误差
    check_interval: float = 0.01            # 控制频率


class Alicia():
    """Alicia遥操作器实现"""

    def __init__(self, config: AliciaConfig):
        """初始化 Alicia 控制器"""
        self.config = config
        self.logger = setup_logger(LOGGER_NAME, output=self.config.log_out)
        if config.debug:
            self.logger.setLevel(logging.DEBUG)
            self.logger.debug("调试模式已启用")

        self._is_connected = False
        self._robot = None
        self.button_TB = False
        self.button_SD = False

    @property
    def connected(self) -> bool:
        return self._is_connected and self._robot is not None

    # -------------------------------------------------
    def connect(self) -> bool:
        """连接Alicia机械臂"""
        if self._is_connected:
            self.logger.warning("Alicia已连接，无需重复连接")
            return True

        try:
            self.logger.debug("正在连接Alicia机械臂...")
            self._robot = alicia_d_sdk.create_robot()

            if self._robot.connect():
                self._is_connected = True
                self.logger.info("✅ Alicia已连接")
                return True
            else:
                self.logger.error("❌ Alicia连接失败")
                self.disconnect()
                return False

        except Exception as exc:
            self.logger.error(f"❌ Alicia连接失败: {exc}")
            self.disconnect()
            return False

    def disconnect(self) -> None:
        """断开Alicia机械臂连接并清理资源"""
        if not self._is_connected:
            return

        try:
            if self._robot is not None:
                self._robot.disconnect()

            self._robot = None
            self._is_connected = False
            self.logger.info("🔌 Alicia已断开")

        except Exception as exc:
            self.logger.error(f"❌ 断开Alicia时出错: {exc}")
            self._is_connected = False

    # -------------------- 状态获取 --------------------
    def get_raw_state(self) -> Optional[RawAliciaData]:
        """获取Alicia原始状态数据，返回固定数据类 RawAliciaData"""
        if not self.connected:
            self.logger.error("Alicia未连接")
            return None

        try:
            # 获取位姿
            pose = self._robot.get_pose()
            transform = np.array(pose['transform'], dtype=float) if pose.get('transform') is not None else None
            position = np.array(pose.get('position'), dtype=float) if pose.get('position') is not None else None
            euler = np.array(pose.get('euler_xyz'), dtype=float) if pose.get('euler_xyz') is not None else None
            quaternion = np.array(pose.get('quaternion_xyzw'), dtype=float) if pose.get('quaternion_xyzw') is not None else None

            # 获取夹爪
            gripper_raw = self._robot.get_gripper()
            gripper = float(gripper_raw) / 100.0 if gripper_raw is not None else None

            # 获取关节和按键
            joint, button_TB, button_SD = self._robot.get_joints(type="all")
            joint_list = [float(q) for q in joint] if joint is not None else None
            self.button_TB = bool(button_TB)
            self.button_SD = bool(button_SD)

            return RawAliciaData(
                gripper=gripper,
                joint=joint_list,
                position=position,
                euler=euler,
                quaternion=quaternion,
                transform=transform,
                button_TB=bool(button_TB),
                button_SD=bool(button_SD),
            )

        except Exception as e:
            self.logger.error(f"获取Alicia状态失败: {e}")
            return None

    def get_joint_from_alicia(self) -> Optional[JointList]:
        """从Alicia获取关节角度，应用方向映射后返回JointList """
        raw_state = self.get_raw_state()
        if raw_state is None or raw_state.joint is None:
            self.logger.error("无法获取关节状态")
            return None

        return JointList(raw_state.joint)

    def get_robot_action_from_alicia(self, leader_state: RawAliciaData) -> Optional[RobotState]:
        """从Alicia主臂状态获取机器人动作指令"""
        leader_joints_np = np.array(leader_state.joint)
        target_joints = leader_joints_np * np.array(self.config.joint_direction_map)

        robot_state = RobotState(
            j1=float(target_joints[0]),
            j2=float(target_joints[1]),
            j3=float(target_joints[2]),
            j4=float(target_joints[3]),
            j5=float(target_joints[4]),
            j6=float(target_joints[5]),
            grip_pct=float(leader_state.gripper) if leader_state.gripper is not None else 1.0,
        )

        return robot_state

    # -------------------- 动作控制 --------------------
    def set_torque_mode(self, is_lock: bool = False) -> bool:
        """设置机械臂扭矩模式（锁定/解锁）"""
        if not self.connected:
            self.logger.error("Alicia未连接")
            return False
        try:
            if is_lock:
                result = self._robot.torque_control("on")
                if result:
                    self.logger.info("🔒 机械臂已锁定（扭矩已启用）")
                    return True
                else:
                    self.logger.error("❌ 机械臂锁定失败")
                    return False
            else:
                result = self._robot.torque_control("off")
                if result:
                    self.logger.info("🔓 机械臂已解锁（可手动拖动）")
                    return True
                else:
                    self.logger.error("❌ 机械臂解锁失败")
                    return False

        except Exception as e:
            self.logger.error(f"设置扭矩模式失败: {e}")
            return False

    # -------------------- 业务逻辑 --------------------
    def move_to_start_joints(self, follow_state: JointList) -> bool:
        """同步起始位姿 - 等待主从臂关节误差小于阈值"""
        if not self.connected:
            self.logger.error("Alicia未连接")
            return False

        joint_error_threshold = self.config.joint_error_threshold
        check_interval = self.config.check_interval
        threshold_rad = np.deg2rad(joint_error_threshold)

        try:
            while True:
                # 读取当前状态
                leader_joint_obj: JointList = self.get_joint_from_alicia()
                leader_joints = np.array(leader_joint_obj.joint) * np.array(self.config.joint_direction_map)
                follower_joints = np.array(follow_state.joint)

                # 计算各关节误差
                joint_errors = np.abs(leader_joints - follower_joints)
                max_error_idx = np.argmax(joint_errors)
                max_error_deg = np.degrees(joint_errors[max_error_idx])

                # 检查是否所有关节误差都小于阈值
                self._print_joint_sync_status(leader_joints, follower_joints, joint_errors)
                if np.all(joint_errors < threshold_rad):
                    self.logger.info(f"✓ 所有关节误差 < {joint_error_threshold}°，可以开始控制！")
                    self.set_torque_mode(True)  # 先锁定
                    return True
                else:
                    print(f"⚠️ J{max_error_idx+1} 误差最大: {max_error_deg:.2f}° > {joint_error_threshold}°")

                time.sleep(check_interval)

        except KeyboardInterrupt:
            return False
        except Exception as e:
            self.logger.error(f"姿态调整失败: {e}")
            return False

    def refresh_alicia_state(self, state: RawAliciaData):
        """刷新显示 Alicia-D 机器人完整状态"""
        if state is None:
            os.system('clear' if os.name != 'nt' else 'cls')
            print("✗ 机器人未连接或状态不可用")
            return

        self._print_alicia_state(state)

    def _print_joint_sync_status(self, leader_joints: np.ndarray, follower_joints: np.ndarray, joint_errors: np.ndarray) -> None:
        """打印主从臂关节同步状态"""
        os.system('clear' if os.name != 'nt' else 'cls')
        print("=" * 80)
        print("主从臂关节同步 (按 Ctrl+C 停止)")
        print("-" * 80)

        # 第2行: 主臂关节角度（应用方向映射）
        leader_joint_deg = [np.degrees(j) for j in leader_joints]
        joint_str = ', '.join([f"{j:>+9.2f}°" for j in leader_joint_deg])
        print(f"主臂关节: [{joint_str}]")

        # 第3行: 从臂关节角度
        follower_joint_deg = [np.degrees(j) for j in follower_joints]
        joint_str = ', '.join([f"{j:>+9.2f}°" for j in follower_joint_deg])
        print(f"从臂关节: [{joint_str}]")

        # 第4行: 关节误差
        error_deg = [np.degrees(e) for e in joint_errors]
        error_str = ', '.join([f"{e:>+9.2f}°" for e in error_deg])
        print(f"关节误差: [{error_str}]")
        print("=" * 80)
        print(f"此刻时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    def _print_alicia_state(self, state: RawAliciaData) -> None:
        """打印 Alicia 机器人完整状态信息（假设数据始终有效）"""
        os.system('clear' if os.name != 'nt' else 'cls')
        print("=" * 70)
        print("Alicia-D 机器人状态 (按 Ctrl+C 停止)")

        # 夹爪 & 按键
        grip_str = f"{state.gripper * 100:>8.2f}%"
        print(f"夹爪按键: {grip_str}         button_TB: {state.button_TB}         button_SD: {state.button_SD}")

        # 末端位姿 (x, y, z, ex, ey, ez)
        x, y, z = state.position[:3]
        ex, ey, ez = state.euler[:3]
        pose_str = ', '.join([f"{v:+8.4f}" for v in [x, y, z, ex, ey, ez]])
        print(f"末端位姿: {pose_str}")

        # 关节角度
        joint_deg = [np.degrees(j) for j in state.joint[:6]]
        joint_str = ', '.join([f"{j:+7.2f}°" for j in joint_deg])
        print(f"关节角度: {joint_str}")

        print("=" * 70)
        print(f"此刻时间: {time.strftime('%Y-%m-%d %H:%M:%S')}")

    # -------------------------------------------------
    def __del__(self):
        self.disconnect()


# ========================================================================================================
if __name__ == "__main__":
    config = AliciaConfig(debug=True)
    alicia = Alicia(config)
    if not alicia.connect():
        print("连接失败")
        exit(1)
    try:
        while True:
            state = alicia.get_raw_state()
            if state is not None:
                alicia.refresh_alicia_state(state)
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n用户中断")
    finally:
        alicia.disconnect()