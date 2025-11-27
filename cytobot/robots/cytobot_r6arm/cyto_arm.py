#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
    Cytobot Armigo3 R6Arm 机械臂控制接口
    Date: 2025-11-28
    Author: Xue Wenyao

    pip install cytobot_sdk-0.1.4-cp310-cp310-linux_x86_64.whl
"""
import logging
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

_SRC_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _SRC_FILE.parents[3]
LOG_DIR = _SRC_FILE.parents[3] / "logs"
CONFIG_PATH = _SRC_FILE.parent / "arm" / "config.yaml"
LOGGER_NAME = "cyto_arm"
str(_PROJECT_ROOT) in sys.path or sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import yaml
from cytobot_sdk import ArmState, CartesianPose, CartesianVelocity, ExecuteResult, JointPosition, R6Arm, set_file_logger
from cytobot.utils.common import setup_logger
from cytobot.utils.robot_state import GripperStruct, JointList, PoseList, PoseNp, RobotState
from cytobot.robots.cytobot_r6arm.cyto_grip import CytoGripper

# ========================================================================================================
@dataclass(slots=True)
class CytoArmConfig:
    debug: bool = False
    arm_ip: str = "127.0.0.1"
    arm_port: int = 5555
    log_out: str = "both"

    joint_tol: float = 2.0      # 关节角度变化过滤
    ee_tol:  float = 0.1        # 末端位姿变化过滤
    vel_fac: float = 0.1        # 速度缩放因子
    joint_init: JointList = field(default_factory=lambda: JointList([0, 30, 90, -90, 0, 0]))
    ee_offset: PoseList = field(default_factory=lambda: PoseList([0.0, 0.0, 0.1, 0.0, 0.0, 0.0]))
    ee_limit: List[Tuple[float, float]] = field(default_factory=lambda: [       # 末端执行器限制 [x, y, z]
        (0.1, 2.0),    # x
        (-0.5, 2.0),   # y
        (-1.0, 1.0),   # z
    ])
    joint_limit: List[Tuple[float, float]] = field(default_factory=lambda: [    # 关节角度限制
        (-175.0, 175.0),  # joint1
        (-90.0 , 90.0 ),  # joint2
        (-175.0, 175.0),  # joint3
        (-175.0, 175.0),  # joint4
        (-110.0, 110.0),  # joint5
        (-100.0, 100.0),  # joint6
    ])

    @classmethod
    def load(cls, config_path: Optional[str] = None) -> "CytoArmConfig":
        """从YAML配置文件加载配置"""
        cfg_path = Path(config_path) if config_path else CONFIG_PATH
        cfg_path = cfg_path.resolve()
        if not cfg_path.exists():
            print(f"配置文件 {cfg_path} 不存在，使用默认配置")
            return cls()

        try:
            raw_text = cfg_path.read_text(encoding="utf-8")
            data = yaml.safe_load(raw_text) or {}
            r6arm_cfg = data.get("r6arm", {})

            if "joint_init" in r6arm_cfg and isinstance(r6arm_cfg["joint_init"], list):
                r6arm_cfg["joint_init"] = JointList(r6arm_cfg["joint_init"])
            if "ee_offset" in r6arm_cfg and isinstance(r6arm_cfg["ee_offset"], list):
                r6arm_cfg["ee_offset"] = PoseList(r6arm_cfg["ee_offset"])

            return cls(**r6arm_cfg)
        except Exception as exc:
            print(f"读取配置文件失败: {exc}，使用默认配置")
            return cls()


class CytoArm:
    """Cytobot R6 机械臂控制接口"""

    def __init__(self, config: Optional[str | CytoArmConfig] = None):
        """初始化机械臂控制器"""
        if isinstance(config, CytoArmConfig):
            self.config = config
            config_path = None
        else:
            self.config = CytoArmConfig.load(config)
            config_path = config

        self.logger = setup_logger(LOGGER_NAME, output=self.config.log_out)
        if self.config.debug:
            self.logger.setLevel(logging.DEBUG)
            self.logger.debug("调试模式已启用")

        self._is_connected = False
        set_file_logger(f"{LOG_DIR}/arm_{self.config.arm_ip}.log", f"arm_{self.config.arm_ip}", append=True)
        self.r6arm = R6Arm(self.config.arm_ip, self.config.arm_port)
        self.gripper = CytoGripper(config_path)

    @property
    def connected(self) -> bool:
        return bool(self._is_connected and self.r6arm)

    # -------------------------------------------------
    def connect(self) -> bool:
        """连接机械臂和夹爪"""
        try:
            success = self.r6arm.init()
            if not success:
                self.logger.error(f"机械臂连接失败 - 服务器: {self.config.arm_ip}:{self.config.arm_port}")
                return False

            self._is_connected = True
            self.logger.debug(f"✅ 机械臂连接成功 - {self.config.arm_ip}:{self.config.arm_port}")

            # 检查并恢复错误状态
            if self.r6arm.has_errors():
                self.logger.warning("⚠️ 检测到错误状态，尝试恢复...")
                result = self.r6arm.recover_error_state()
                time.sleep(2.0)
                if result == ExecuteResult.SUCCESS:
                    self.logger.debug("✅ 错误状态恢复成功")
                else:
                    self.logger.error(f"❌ 错误状态恢复失败: {result}")

            # 设置末端执行器偏移
            if not self.r6arm.has_errors():
                offset = self.config.ee_offset.pose
                gripper_offset = CartesianPose(
                    x=offset[0], y=offset[1], z=offset[2],
                    roll=offset[3], pitch=offset[4], yaw=offset[5])
                result = self.r6arm.set_end_effector_to_flange(gripper_offset)
                if result != ExecuteResult.SUCCESS:
                    self.logger.error(f"❌ 设置末端执行器偏移失败: {result}")

            # 移动到初始位置
            if not self.move_to_home():
                self.logger.warning("⚠️ 移动到初始位置失败")
                self._is_connected = False
                return False

            # 初始化并连接夹爪
            if not self.gripper.connect():
                self.logger.warning("⚠️ 夹爪连接失败")

            self.logger.info("✅ 机械臂和夹爪已连接")
            return True

        except Exception as e:
            self.logger.error(f"❌ 连接异常: {e}")
            import traceback
            self.logger.error(f"{traceback.format_exc()}")
            self._is_connected = False
            return False

    def disconnect(self) -> None:
        """断开机械臂和夹爪连接"""
        if not self.connected:
            return

        try:
            self.gripper.disconnect()
            if self.r6arm is not None:
                self.r6arm.close()

            self._is_connected = False
            self.logger.info("🔌 机械臂和夹爪已断开")

        except Exception as e:
            self.logger.error(f"断开连接时出错: {e}")
            self._is_connected = False

    def stop(self) -> bool:
        """紧急停止"""
        if not self.connected:
            return False

        result = self.r6arm.stop_execution()
        if result == ExecuteResult.SUCCESS:
            self.logger.debug("成功停止机械臂")
            return True
        self.logger.error(f"停止失败: {result}")

        try:
            arm_state = self.r6arm.get_arm_state()
            stop_pose = CartesianPose()
            stop_pose.position = list(arm_state.m_pose.position)
            stop_pose.orientation = list(arm_state.m_pose.orientation)
            stop_vel = CartesianVelocity()
            stop_vel.linear_velocity = [0, 0, 0]
            stop_vel.angular_velocity = [0, 0, 0]
            self.r6arm.sync_set_end_effector_pose(pose=stop_pose, velocity=stop_vel, velocity_scaling_factor=0.1)
            self.logger.warning("使用备用方案停止机械臂")
            return True
        except Exception as e:
            self.logger.error(f"备用停止方案失败: {e}")
            return False

    # -------------------- 状态获取 --------------------
    def get_state(self) -> RobotState:
        """获取机械臂完整状态，返回RobotState结构化对象"""
        if not self.connected:
            raise RuntimeError("机械臂未连接")

        arm_state: ArmState = self.r6arm.get_arm_state()
        grip_state: GripperStruct = self.gripper.get_state()

        return RobotState(
            # 末端执行器位姿
            x=arm_state.m_pose.position[0],
            y=arm_state.m_pose.position[1],
            z=arm_state.m_pose.position[2],
            r=arm_state.m_pose.orientation[0],
            p=arm_state.m_pose.orientation[1],
            w=arm_state.m_pose.orientation[2],

            # 末端执行器速度
            vx=arm_state.m_velocity.linear_velocity[0],
            vy=arm_state.m_velocity.linear_velocity[1],
            vz=arm_state.m_velocity.linear_velocity[2],
            wr=arm_state.m_velocity.angular_velocity[0],
            wp=arm_state.m_velocity.angular_velocity[1],
            ww=arm_state.m_velocity.angular_velocity[2],

            # 关节角度
            j1=arm_state.m_q.position[0],
            j2=arm_state.m_q.position[1],
            j3=arm_state.m_q.position[2],
            j4=arm_state.m_q.position[3],
            j5=arm_state.m_q.position[4],
            j6=arm_state.m_q.position[5],

            # 关节速度
            j1_vel=arm_state.m_qd.velocity[0],
            j2_vel=arm_state.m_qd.velocity[1],
            j3_vel=arm_state.m_qd.velocity[2],
            j4_vel=arm_state.m_qd.velocity[3],
            j5_vel=arm_state.m_qd.velocity[4],
            j6_vel=arm_state.m_qd.velocity[5],

            # 关节扭矩
            j1_tor=arm_state.m_tau.torques[0],
            j2_tor=arm_state.m_tau.torques[1],
            j3_tor=arm_state.m_tau.torques[2],
            j4_tor=arm_state.m_tau.torques[3],
            j5_tor=arm_state.m_tau.torques[4],
            j6_tor=arm_state.m_tau.torques[5],

            # 夹爪状态
            grip_pct=grip_state.pct,
            grip_vel=grip_state.vel,
            grip_tor=grip_state.tor
        )

    def get_arm_pose(self) -> PoseNp:
        """获取当前机械臂末端执行器位姿"""
        if not self.connected:
            self.logger.error("❌ 未连接到服务器")
            return PoseNp(position=np.zeros(3), orientation=np.zeros(3))

        robot_state = self.r6arm.get_arm_state()
        return PoseNp(
            position=np.array(list(robot_state.m_pose.position)),
            orientation=np.array(list(robot_state.m_pose.orientation))
        )

    def get_arm_joint(self) -> JointList:
        """获取当前机械臂关节角"""
        if not self.connected:
            self.logger.error("❌ 未连接到服务器")
            return JointList()

        r6arm_state = self.r6arm.get_arm_state()
        return JointList(list(r6arm_state.m_q.position))

    def get_simple_state(self) -> Tuple[PoseList, JointList, GripperStruct]:
        """获取机械臂基础状态，返回列表形式的末端位姿、关节角度、结构体形式的夹爪状态"""
        if not self.connected:
            self.logger.error("❌ 未连接到服务器")
            return PoseList([0.0]*6), JointList([0.0]*6), GripperStruct()

        r6arm_state = self.r6arm.get_arm_state()
        pose_list = list(r6arm_state.m_pose.position) + list(r6arm_state.m_pose.orientation)
        joint_list = list(r6arm_state.m_q.position)
        grip_state = self.gripper.get_state()

        self.logger.debug("📊 === 机械臂此刻状态 ===")
        self.logger.debug(f"末端位姿: [{', '.join(f'{x:>+9.3f}' for x in pose_list[:6])}]")
        self.logger.debug(f"关节角度: [{', '.join(f'{math.degrees(x):>+8.3f}°' for x in joint_list[:6])}]")
        self.logger.debug(f"夹爪状态: [   pct={grip_state.pct*100:>5.3f}%,           vel={grip_state.vel:>5.3f}m/s,          tor={grip_state.tor:>5.3f}Nm   ]")

        return PoseList(pose_list), JointList(joint_list), grip_state

    # -------------------- 动作控制 --------------------
    def move_to_pose(self, target: List[float] | PoseList, vel_factor: Optional[float] = None, wait: bool = False) -> bool:
        """移动到指定位姿"""
        if not self.connected:
            raise RuntimeError("机械臂未连接")
        if isinstance(target, list):
            target = PoseList(target)
        vel_factor = vel_factor or self.config.vel_fac

        pose = CartesianPose()
        pose.position = self._enforce_ee_limits(target.pose[:3])
        pose.orientation = target.pose[3:6]
        velocity = CartesianVelocity()
        velocity.linear_velocity = [0, 0, 0]
        velocity.angular_velocity = [0, 0, 0]

        try:
            if wait:
                # self.r6arm.sync_set_end_effector_pose(pose, velocity, velocity_scaling_factor=vel_factor)
                # result = self.r6arm.sync_wait_for_finished()
                # if result != ExecuteResult.SUCCESS:
                #     self.logger.error(f"❌ 笛卡尔位姿命令发送失败: {result}")
                #     return False
                self.r6arm.async_set_end_effector_pose(pose, velocity_scaling_factor=vel_factor)
                if not self._hasReachedTarget(list(pose.position) + list(pose.orientation), mode='cartesian', max_wait=10.0):
                    self.logger.warning("⚠️ 机械臂超时未到位，命令已发送")
            else:
                self.r6arm.async_set_end_effector_pose(pose, velocity_scaling_factor=vel_factor)

            self.logger.debug(f"✅ 位姿发送成功: [{', '.join(f'{x:.3f}' for x in list(pose.position) + list(pose.orientation))}]")
            return True

        except Exception as e:
            self.logger.error(f"❌ move_to_pose 异常: {e}")
            import traceback
            self.logger.error(traceback.format_exc())
            return False

    def move_to_joint(self, target: List[float] | JointList, vel_factor: Optional[float] = None, wait: bool = False, is_rad: bool = False) -> bool:
        """移动到指定关节"""
        if not self.connected:
            raise RuntimeError("机械臂未连接")
        if isinstance(target, JointList):
            vals = target.joint
        elif isinstance(target, list):
            vals = list(target)

        if is_rad:
            vals = self._rad_to_deg(vals)
        target_obj = JointList(vals)

        vel_factor = vel_factor or self.config.vel_fac
        safe_deg = self._enforce_joint_limits(target_obj.joint)
        joint_pos = JointPosition(safe_deg)

        try:
            if wait:
                # self.r6arm.sync_set_joint_degree(joint_pos, velocity_scaling_factor=vel_factor)
                # result = self.r6arm.sync_wait_for_finished()
                # if result != ExecuteResult.SUCCESS:
                #     self.logger.error(f"❌ 关节角度命令发送失败: {result}")
                #     return False
                # self.r6arm.sync_wait_for_finished()
                self.r6arm.async_set_joint_degree(joint_angles=joint_pos, velocity_scaling_factor=vel_factor)
                if not self._hasReachedTarget(list(safe_deg), mode='joint', max_wait=10.0):
                    self.logger.warning("⚠️ 机械臂超时未到位，命令已发送")
            else:
                self.r6arm.async_set_joint_degree(joint_angles=joint_pos, velocity_scaling_factor=vel_factor)

            self.logger.debug(f"✅ 关节发送成功: [{', '.join(f'{x:.2f}°' for x in target_obj.joint)}]")
            return True

        except Exception as e:
            self.logger.error(f"移动到关节失败: {e}")
            import traceback
            self.logger.error(f"{traceback.format_exc()}")
            return False

    def move_to_home(self) -> bool:
        """回到初始位置"""
        target = self.config.joint_init
        if self.move_to_joint(target=target, vel_factor=self.config.vel_fac, wait=True):
            self.logger.debug(f"✅ 复位成功: [{', '.join(f'{x:.3f}°' for x in target.joint)}]")
            return True
        else:
            self.logger.warning("⚠️ 复位失败")
            return False

    # -------------------- 功能函数 --------------------
    def _enforce_ee_limits(self, position: List[float]) -> List[float]:
        """应用末端执行器位置边界保护，截断并警告"""
        safe_position = position.copy()
        axis_names = ['X', 'Y', 'Z']
        for i, (val, (lo, hi)) in enumerate(zip(position, self.config.ee_limit)):
            if val < lo:
                safe_position[i] = lo
                self.logger.warning(f"⚠️ 末端位置 {axis_names[i]} 超出下限: {val:.4f}m < {lo:.4f}m，已截断为 {lo:.4f}m")
            elif val > hi:
                safe_position[i] = hi
                self.logger.warning(f"⚠️ 末端位置 {axis_names[i]} 超出上限: {val:.4f}m > {hi:.4f}m，已截断为 {hi:.4f}m")
        return safe_position

    def _enforce_joint_limits(self, joint_angles: List[float]) -> List[float]:
        """应用关节角度边界保护，截断并警告"""
        safe_angles = joint_angles.copy()
        joint_names = ['J1', 'J2', 'J3', 'J4', 'J5', 'J6']
        for i, (angle, (lo, hi)) in enumerate(zip(joint_angles, self.config.joint_limit)):
            if angle < lo:
                safe_angles[i] = lo
                self.logger.warning(f"⚠️ 关节 {joint_names[i]} 超出下限: {angle:.2f}° < {lo:.2f}°，已截断为 {lo:.2f}°")
            elif angle > hi:
                safe_angles[i] = hi
                self.logger.warning(f"⚠️ 关节 {joint_names[i]} 超出上限: {angle:.2f}° > {hi:.2f}°，已截断为 {hi:.2f}°")
        return safe_angles

    def _hasReachedTarget(self, target_list: List[float], mode: str = 'joint', max_wait: float = 5.0, interval: float = 0.020) -> bool:
        """
        判断机械臂是否到达目标位置
        Args:
            target: 目标位置
            mode: 'joint' 或 'cartesian'
            max_wait: 最大等待时间（秒）
            interval: 轮询间隔（秒）
        Returns:
            是否到达目标位置
        """
        def _check_joint_reached() -> bool:
            """检查关节模式是否到达"""
            state = self.r6arm.get_arm_state()
            if state is None:
                return False
            current_rad = list(state.m_q.position)
            target_rad = [math.radians(a) for a in target_list]
            max_diff = max(abs(c - t) for c, t in zip(current_rad, target_rad))
            return max_diff <= math.radians(self.config.joint_tol)

        def _check_cartesian_reached() -> bool:
            """检查笛卡尔模式是否到达"""
            state = self.r6arm.get_arm_state()
            if state is None:
                return False
            current_pos = np.array(list(state.m_pose.position))
            current_ori = np.array(list(state.m_pose.orientation))
            target_pos = np.array(target_list[:3])
            target_ori = np.array(target_list[3:6])
            pos_error = np.linalg.norm(current_pos - target_pos)
            diff = np.abs(current_ori - target_ori)
            diff = np.minimum(diff, 2*np.pi - diff)
            ori_error = np.linalg.norm(diff)
            return pos_error <= self.config.ee_tol and ori_error <= self.config.ee_tol

        try:
            if mode == 'joint':
                check_func = _check_joint_reached
            elif mode == 'cartesian':
                check_func = _check_cartesian_reached
            else:
                return False
            elapsed = 0.0
            while elapsed < max_wait:
                if check_func():
                    return True
                time.sleep(interval)
                elapsed += interval

            return False

        except Exception as e:
            self.logger.error(f"检查目标位置时出错: {e}")
            return False

    def _rad_to_deg(self, joint_angles_rad: List[float]) -> List[float]:
        """将弧度列表转为角度列表"""
        return [math.degrees(r) for r in joint_angles_rad]

    def _deg_to_rad(self, joint_angles_deg: List[float]) -> List[float]:
        """将角度列表转为弧度列表"""
        return [math.radians(d) for d in joint_angles_deg]

    # -------------------------------------------------
    def __del__(self):
        """析构函数"""
        self.disconnect()


# ========================================================================================================
if __name__ == "__main__":
    cfg = CytoArmConfig(debug=True, vel_fac=0.5)
    arm = CytoArm(cfg)
    if arm.connect():
        state = arm.get_simple_state()

        target_pose = [0.5, 0.0, 0.3, 1.6, 0.0, 1.3]
        arm.move_to_pose(target_pose, wait=True)

        target_joint = [0.0, 50, 100, -80, 0.0, 70]
        arm.move_to_joint(target_joint, wait=True)

        arm.gripper.send_action_move(percentage=1)
        time.sleep(1)
        state = arm.get_simple_state()
        arm.gripper.send_action_move(percentage=0)

        arm.disconnect()