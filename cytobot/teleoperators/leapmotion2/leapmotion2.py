#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
    Cytobot LeapMotion2 远程操控接口
    Date: 2025-11-28
    Author: Xue Wenyao

    LeapMotion服务：ultraleap.com/downloads/leap-motion-controller-2
    LeapMotion API：github.com/ultraleap/leapc-python-bindings
"""
import logging
import sys
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

LOGGER_NAME = "leapmotion2"
CONFIG_PATH = Path(__file__).resolve().parent / "config.yaml"

import leap
import yaml
import numpy as np
from leap.datatypes import FrameData
from leap.event_listener import LatestEventListener
from leap.events import TrackingEvent
from cytobot.utils.common import setup_logger, wait_until
from cytobot.utils.pose_utils import *
from cytobot.utils.robot_state import PoseNp, PoseWithVel

# ========================================================================================================
@dataclass(slots=True)
class HandPose:
    """手部位姿数据结构：位置、四元数、速度及原始数据"""
    position: np.ndarray        # 3D位置 [x, y, z] (米)
    quaternion: np.ndarray      # 四元数姿态 [w, x, y, z]
    velocity: np.ndarray        # 3D速度 [vx, vy, vz] (米/秒)

@dataclass(slots=True)
class RawHandData:
    # 度量
    position: np.ndarray              # (m)
    velocity: np.ndarray              # (m/s)
    # 姿态
    quaternion: np.ndarray            # [w, x, y, z]
    roll: float                       # (rad)
    pitch: float                      # (rad)
    yaw: float                        # (rad)
    # 手势/质量
    grab_strength: float              # 0(握拳)~1(张开) 已反转
    confidence: float                 # 0~1
    pinch_distance: float             # (mm)
    pinch_strength: float             # 0(捏合)~1(张开) 已反转
    # 细节（毫米坐标/状态，可为空）
    thumb_tip: Optional[np.ndarray] = None   # (mm)
    index_tip: Optional[np.ndarray] = None   # (mm)
    index_extended: Optional[bool] = None
    middle_extended: Optional[bool] = None
    ring_extended: Optional[bool] = None
    pinky_extended: Optional[bool] = None


# ========================================================================================================
@dataclass(kw_only=True, slots=True)
class LeapMotion2Config():
    """LeapMotion2 遥操作器配置"""
    debug: bool = False                     # 调试模式
    log_out: str = "both"
    hand_type: str = "right"                # 追踪手型："right"右手 | "left"左手
    conf_thresh: float = 0.5                # 追踪置信度阈值

    # 手势识别
    pinch_threshold: float = 20.0           # 捏合手势阈值：拇指与食指距离<20mm时判定为捏合

    # 大小缩放 - 模式1（普通模式）
    pos_scale: float = 1.25                 # 位置缩放
    lin_scale: float = 1.00                 # 线速度缩放
    rot_scale: float = 1.00                 # 旋转缩放
    ang_scale: float = 0.5                  # 角速度缩放

    # 大小缩放 - 模式2（精细控制模式）
    pos_scale_mode2: float = 0.3            # 位置缩放（精细）
    lin_scale_mode2: float = 0.3            # 线速度缩放（精细）
    rot_scale_mode2: float = 0.3            # 旋转缩放（精细）
    ang_scale_mode2: float = 0.2            # 角速度缩放（精细）

    # 空间变换、空间限制
    hand_to_robot_matrix: list[list[float]] = field(default_factory=lambda: [
        [0, 0, -1, 0],                      # 手部坐标系到机器人基座标系的4x4齐次变换矩阵
        [0, 1, 0, 0],                       # 用于统一手部空间方向与机器人工作空间方向
        [1, 0, 0, 0],                       # 默认：手Z→机器人-X, 手Y→机器人Y, 手X→机器人Z
        [0, 0, 0, 1],
    ])
    robot_workspace_min: list[float] = field(default_factory=lambda: [0.2, -0.3, 0.1])
    robot_workspace_max: list[float] = field(default_factory=lambda: [0.6, 0.3, 0.5])

    # 滤波与异常检测
    filter_window_size: int = 5             # 滑动窗口大小：用于位置/速度/旋转的均值滤波
    pos_jump_thresh: float = 0.1            # 位置跳变阈值：相邻帧位移>0.1米时判定为异常并丢弃
    rot_jump_thresh: float = 0.5            # 旋转跳变阈值：相邻帧旋转>0.5弧度时判定为异常并丢弃
    lin_vel_deadzone: float = 0.02          # 线速度死区：速度<0.02m/s时归零，消除手部微小抖动
    ang_vel_deadzone: float = 0.05          # 角速度死区：角速度<0.05rad/s时归零，消除旋转抖动

    @classmethod
    def load(cls, config_path: Optional[str] = None) -> "LeapMotion2Config":
        cfg_path = Path(config_path) if config_path else CONFIG_PATH
        cfg_path = cfg_path.resolve()
        if not cfg_path.exists():
            print(f"配置文件 {cfg_path} 不存在，使用默认配置")
            return cls()

        try:
            raw_text = cfg_path.read_text(encoding="utf-8")
            data = yaml.safe_load(raw_text) or {}
            r6arm_cfg = data.get("leapmotion2", {})
            return cls(**r6arm_cfg)
        except Exception as exc:
            print(f"读取配置文件失败: {exc}，使用默认配置")
            return cls()

class LeapMotion2():
    """LeapMotion2 遥操作器实现."""

    def __init__(self, config: Optional[str | LeapMotion2Config] = None):
        """初始化 LeapMotion2 控制器"""
        if isinstance(config, LeapMotion2Config):
            self.config = config
        else:
            self.config = LeapMotion2Config.load(config)

        self.logger = setup_logger(LOGGER_NAME, output=self.config.log_out)
        if config.debug:
            self.logger.setLevel(logging.DEBUG)
            self.logger.debug("调试模式已启用")

        self._is_connected = False
        self._leapmotion: Optional[leap.Connection] = None      # LeapMotion 连接对象
        self._listener: Optional[LatestEventListener] = None    # 手部追踪事件监听器
        self.control_mode = 1
        self.is_first_frame = True

        # 位姿信息
        self.start_hand_pose: Optional[HandPose] = None
        self.cur_hand_pose: Optional[HandPose] = None
        self.last_hand_pose: Optional[HandPose] = None
        self.start_robot_pose: Optional[PoseNp] = None
        self.last_robot_action: Optional[PoseWithVel] = None

        # 滤波与异常检测
        self.position_history = deque(maxlen=config.filter_window_size)
        self.rotation_history = deque(maxlen=config.filter_window_size)
        self.linvel_history = deque(maxlen=config.filter_window_size)
        self.angvel_history = deque(maxlen=config.filter_window_size)

        #大小变换
        self.pos_scale = self.config.pos_scale
        self.lin_scale = self.config.lin_scale
        self.rot_scale = self.config.rot_scale
        self.ang_scale = self.config.ang_scale

    @property
    def connected(self) -> bool:
        return self._is_connected and self._listener

    # -------------------------------------------------
    def connect(self) -> bool:
        """连接 LeapMotion 设备"""
        if self._is_connected:
            self.logger.warning("LeapMotion 已连接，无需重复连接")
            return True

        try:
            self.logger.debug("正在连接 LeapMotion 设备...")
            self._leapmotion = leap.Connection()
            self._listener = LatestEventListener(leap.EventType.Tracking)
            self._leapmotion.add_listener(self._listener)
            self._leapmotion.open().__enter__()

            if wait_until(lambda: self._listener.event is not None, timeout=10):
                self._is_connected = True
                self.logger.info("✅ LeapMotion 连接成功")
                return True
            else:
                self.logger.error("❌ LeapMotion 连接超时 (10秒)")
                self.disconnect()
                return False

        except Exception as exc:
            self.logger.error(f"❌ LeapMotion 连接失败: {exc}")
            self.disconnect()
            return False

    def disconnect(self) -> None:
        """断开 LeapMotion 设备连接并清理资源"""
        try:
            if self._leapmotion is not None:
                self._leapmotion.close()

            self._leapmotion = None
            self._listener = None
            self._is_connected = False
            self.logger.info("🔌 LeapMotion 已断开")

        except Exception as exc:
            self.logger.error(f"❌ 断开 LeapMotion 时出错: {exc}")
            self._is_connected = False

    # -------------------- 状态获取 --------------------
    def get_raw_state(self) -> Optional[RawHandData]:
        """获取LeapMotion原始手部数据，返回固定数据类 RawHandData"""
        if not self.connected:
            self.logger.error("LeapMotion未连接")
            return None

        try:
            # 1. 获取最新追踪事件
            event = self._listener.event
            if event is None:
                return None

            # 2. 准备帧插值所需参数
            target_frame_size = leap.ffi.new("uint64_t*")
            frame_time = leap.ffi.new("int64_t*")
            frame_time[0] = event.timestamp

            # 3. 获取帧数据大小
            leap.get_frame_size(self._leapmotion, frame_time, target_frame_size)

            # 4. 执行帧插值(10ms延迟用于实时追踪平滑)
            frame_data = FrameData(target_frame_size[0])
            leap.interpolate_frame(
                self._leapmotion,
                event.timestamp + 10000,
                frame_data.frame_ptr(),
                target_frame_size[0],
            )

            # 5. 创建追踪事件并查找指定手型
            tracking_event = TrackingEvent(frame_data)
            if not tracking_event.hands:
                return None

            for hand in tracking_event.hands:
                is_right = (str(hand.type) == "HandType.Right")
                if (self.config.hand_type == "right" and is_right) or \
                   (self.config.hand_type == "left" and not is_right):

                    palm = hand.palm
                    # 6. 提取手掌位置、速度（米/米每秒）
                    pos = np.array([palm.position.x, palm.position.y, palm.position.z], dtype=float) / 1000.0
                    vel = np.array([palm.velocity.x, palm.velocity.y, palm.velocity.z], dtype=float) / 1000.0

                    # 7. 提取四元数与欧拉角
                    if hasattr(palm, 'orientation'):
                        q = palm.orientation
                        quat_wxyz = np.array([q.w, q.x, q.y, q.z], dtype=float)
                        roll, pitch, yaw = quaternion_to_euler([q.x, q.y, q.z, q.w])
                    else:
                        quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)
                        roll, pitch, yaw = 0.0, 0.0, 0.0

                    # 8. 指尖与手指伸展（保持毫米单位以便与阈值一致）
                    thumb_tip_np: Optional[np.ndarray] = None
                    index_tip_np: Optional[np.ndarray] = None
                    idx_ext = mid_ext = ring_ext = pinky_ext = None
                    if hasattr(hand, 'digits') and len(hand.digits) >= 5:
                        thumb_tip = hand.digits[0].distal.next_joint
                        index_tip = hand.digits[1].distal.next_joint
                        thumb_tip_np = np.array([thumb_tip.x, thumb_tip.y, thumb_tip.z], dtype=float)
                        index_tip_np = np.array([index_tip.x, index_tip.y, index_tip.z], dtype=float)
                        idx_ext = bool(hand.digits[1].is_extended)
                        mid_ext = bool(hand.digits[2].is_extended)
                        ring_ext = bool(hand.digits[3].is_extended)
                        pinky_ext = bool(hand.digits[4].is_extended)

                    # 9. 组装固定类型
                    return RawHandData(
                        position=pos,
                        velocity=vel,
                        quaternion=quat_wxyz,
                        roll=float(roll),
                        pitch=float(pitch),
                        yaw=float(yaw),
                        grab_strength=float(1.0 - hand.grab_strength),
                        confidence=float(hand.confidence),
                        pinch_distance=float(hand.pinch_distance),
                        pinch_strength=float(1.0 - hand.pinch_strength),
                        thumb_tip=thumb_tip_np,
                        index_tip=index_tip_np,
                        index_extended=idx_ext,
                        middle_extended=mid_ext,
                        ring_extended=ring_ext,
                        pinky_extended=pinky_ext,
                    )

            return None

        except Exception as e:
            self.logger.error(f"获取手部数据失败: {e}")
            return None

    def get_hand_pose_from_leap(self) -> Optional[HandPose]:
        """从LeapMotion获取手部位姿数据(位置、四元数、速度)"""
        hand_raw = self.get_raw_state()
        if not self.is_hand_pose_valid(hand_raw):
            return None

        return HandPose(
            position=hand_raw.position,
            quaternion=hand_raw.quaternion,
            velocity=hand_raw.velocity,
        )

    def get_arm_action_from_hand(self, delta_time: float, current_hand_pose: HandPose) -> Optional[PoseWithVel]:
        """根据手部位姿计算机械臂目标位置、姿态及速度"""
        # 更新当前手部位置
        self.cur_hand_pose = current_hand_pose
        current_pos = current_hand_pose.position
        current_quat = current_hand_pose.quaternion

        # 1. 异常检测：防止跳变超阈值
        if self._detect_anomalies(current_pos, current_quat):
            return None

        # 2. 滤波：平滑位置和旋转数据
        filtered_pos = self._apply_position_filter(current_pos)
        filtered_quat = self._apply_rotation_filter(current_quat)

        # 3. 获取当前控制模式的缩放系数
        pos_scale = self.pos_scale
        lin_scale = self.lin_scale
        rot_scale = self.rot_scale
        ang_scale = self.ang_scale
        r_transform = self.config.hand_to_robot_matrix[:3, :3]  # 手部到机器人坐标系变换矩阵

        # 4. 位置计算：手部增量 → 缩放 → 坐标变换 → 工作空间裁剪
        hand_delta = filtered_pos - self.start_hand_pose.position
        robot_translation_delta = r_transform @ (hand_delta * pos_scale)
        target_position = self.start_robot_pose.position + robot_translation_delta
        target_position = np.clip(target_position, self.config.robot_workspace_min, self.config.robot_workspace_max)

        # 5. 旋转计算：计算相对起始姿态的旋转增量 → 缩放旋转角度 → 坐标变换
        q_start = self.start_hand_pose.quaternion
        q_delta = quaternion_multiply(filtered_quat, quaternion_conjugate(q_start))

        # 旋转缩放：将四元数转为轴角 → 缩放角度 → 转回四元数
        if rot_scale != 1.0:
            angle = 2 * np.arccos(np.clip(abs(q_delta[0]), 0, 1))
            if angle > 1e-6:
                axis = q_delta[1:4] / np.sin(angle / 2)
                scaled_angle = angle * rot_scale
                q_delta = np.array([
                    np.cos(scaled_angle / 2),
                    *(axis * np.sin(scaled_angle / 2))
                ])

        # 应用坐标变换并计算目标欧拉角
        r_delta = quaternion_to_rotation_matrix(q_delta)
        r_robot_delta = r_transform @ r_delta @ r_transform.T
        start_euler = self.start_robot_pose.orientation
        r_start = euler_to_rotation_matrix(start_euler[0], start_euler[1], start_euler[2])
        r_target = r_robot_delta @ r_start
        target_orientation = np.array(rotation_matrix_to_euler(r_target))

        # 6. 线速度计算：滤波 → 坐标变换 → 死区处理
        velocity = self._apply_velocity_filter(current_hand_pose.velocity)
        robot_velocity = r_transform @ velocity
        if np.linalg.norm(robot_velocity) < self.config.lin_vel_deadzone:
            robot_velocity = np.zeros(3)

        # 7. 角速度计算：通过四元数微分估算 → 坐标变换 → 滤波 → 缩放 → 死区处理
        angular_velocity = np.zeros(3)
        if len(self.rotation_history) >= 2 and delta_time > 1e-6:
            last_filtered_quat = self.rotation_history[-2]  # 上一帧滤波后的四元数
            q_delta_rate = quaternion_multiply(filtered_quat, quaternion_conjugate(last_filtered_quat))
            if abs(q_delta_rate[0] - 1.0) < 0.1:  # 小角度近似条件
                angular_velocity = 2.0 * np.array(q_delta_rate[1:4]) / delta_time
                angular_velocity = r_transform @ angular_velocity
                angular_velocity = self._apply_rotation_velocity_filter(angular_velocity)
                angular_velocity *= ang_scale
                if np.linalg.norm(angular_velocity) < self.config.ang_vel_deadzone:
                    angular_velocity = np.zeros(3)

        # 8. 构建PoseWithVel对象并缓存
        result = PoseWithVel(
            x=float(target_position[0]),
            y=float(target_position[1]),
            z=float(target_position[2]),
            r=float(target_orientation[0]),
            p=float(target_orientation[1]),
            w=float(target_orientation[2]),
            vx=float(robot_velocity[0] * lin_scale),
            vy=float(robot_velocity[1] * lin_scale),
            vz=float(robot_velocity[2] * lin_scale),
            wr=float(angular_velocity[0] * lin_scale),
            wp=float(angular_velocity[1] * lin_scale),
            ww=float(angular_velocity[2] * lin_scale),
        )
        self.last_robot_action = result

        return result

    # -------------------- 动作控制 --------------------
    def set_control_mode(self, mode: int) -> bool:
        """设置控制模式"""
        if mode == self.control_mode:
            return True
        self.control_mode = mode

        # 根据模式更新缩放系数
        if mode == 2:
            self.pos_scale = self.config.pos_scale_mode2
            self.lin_scale = self.config.lin_scale_mode2
            self.rot_scale = self.config.rot_scale_mode2
            self.ang_scale = self.config.ang_scale_mode2
        else:  # 默认模式1
            self.pos_scale = self.config.pos_scale
            self.lin_scale = self.config.lin_scale
            self.rot_scale = self.config.rot_scale
            self.ang_scale = self.config.ang_scale

        # 如果已有跟踪数据，更新参考位姿以确保模式切换的连续性
        if self.last_robot_action is not None and self.cur_hand_pose is not None:
            self.start_robot_pose = PoseNp(
                position=np.array([self.last_robot_action.x, self.last_robot_action.y, self.last_robot_action.z]),
                orientation=np.array([self.last_robot_action.r, self.last_robot_action.p, self.last_robot_action.w]))
            self.start_hand_pose = self.cur_hand_pose.copy()

        mode_names = {1: "普通模式", 2: "精细控制模式"}
        self.logger.info(f"控制模式切换为: {mode_names.get(mode, f'模式{mode}')}")
        return True

    def set_start_pose(self, start_robot_pose: PoseNp, start_hand_pose: HandPose) -> None:
        """设置起始位姿"""
        self.start_robot_pose = start_robot_pose
        self.start_hand_pose = start_hand_pose.copy()
        self.last_hand_pose = start_hand_pose.copy()
        self.cur_hand_pose = start_hand_pose.copy()

        self._reset_filters()

    # -------------------- 业务逻辑 --------------------
    def is_ok_gesture(self, hand_data: RawHandData) -> bool:
        """检测拇指食指捏合且其他手指伸展的OK手势"""
        if hand_data is None:
            return False

        # 1) 优先使用捏合距离（毫米）
        if hand_data.pinch_distance is not None:
            thumb_and_index_pinching = hand_data.pinch_distance < self.config.pinch_threshold
        # 2) 退化为指尖距离判断（毫米）
        elif hand_data.thumb_tip is not None and hand_data.index_tip is not None:
            diff = np.abs(hand_data.thumb_tip - hand_data.index_tip)
            thumb_and_index_pinching = bool(np.all(diff < self.config.pinch_threshold))
        # 3) 再退化为抓握强度
        else:
            thumb_and_index_pinching = (hand_data.grab_strength or 0.0) > 0.8

        # 其他三指默认放行为“伸展”以提高鲁棒性
        middle_ext = True if hand_data.middle_extended is None else hand_data.middle_extended
        ring_ext = True if hand_data.ring_extended is None else hand_data.ring_extended
        pinky_ext = True if hand_data.pinky_extended is None else hand_data.pinky_extended
        other_fingers_extended = (middle_ext and ring_ext and pinky_ext)
        return bool(thumb_and_index_pinching and other_fingers_extended)

    def is_hand_pose_valid(self, hand_data: Optional[RawHandData]) -> bool:
        """验证手部数据置信度是否达到阈值"""
        return bool(hand_data and (hand_data.confidence >= self.config.conf_thresh))

    # -------------------- 功能函数 --------------------
    def _detect_anomalies(self, current_pos: np.ndarray, current_quat: np.ndarray) -> bool:
        """检测位置和旋转是否超过最大跳变阈值"""
        if self.is_first_frame:
            self.is_first_frame = False
            self.last_hand_pose = HandPose(
                position=current_pos.copy(),
                quaternion=current_quat.copy(),
                velocity=np.zeros(3)
            )
            return False

        position_delta = np.linalg.norm(current_pos - self.last_hand_pose.position)
        if position_delta > self.config.pos_jump_thresh:
            self.logger.warning("位置跳变过大: %.3fm", position_delta)
            return True

        dot = float(np.dot(current_quat, self.last_hand_pose.quaternion))
        rotation_delta = 2 * np.arccos(np.clip(abs(dot), -1, 1))
        if rotation_delta > self.config.rot_jump_thresh:
            self.logger.warning("旋转跳变过大: %.3frad", rotation_delta)
            return True

        self.last_hand_pose = HandPose(
            position=current_pos.copy(),
            quaternion=current_quat.copy(),
            velocity=np.zeros(3)
        )
        return False

    def _apply_position_filter(self, new_position: np.ndarray) -> np.ndarray:
        """对位置数据应用滑动窗口均值滤波"""
        self.position_history.append(new_position)
        return np.mean(self.position_history, axis=0)

    def _apply_rotation_filter(self, new_rotation: np.ndarray) -> np.ndarray:
        """对四元数旋转应用SLERP球面线性插值滤波"""
        self.rotation_history.append(new_rotation)
        avg_rotation = self.rotation_history[0]
        for idx in range(1, len(self.rotation_history)):
            avg_rotation = quaternion_slerp(avg_rotation, self.rotation_history[idx], 1.0 / (idx + 1))
        return avg_rotation

    def _apply_velocity_filter(self, new_velocity: np.ndarray) -> np.ndarray:
        """对线速度数据应用滑动窗口均值滤波"""
        self.linvel_history.append(new_velocity)
        return np.mean(self.linvel_history, axis=0)

    def _apply_rotation_velocity_filter(self, new_angular_velocity: np.ndarray) -> np.ndarray:
        """对角速度数据应用滑动窗口均值滤波"""
        self.angvel_history.append(new_angular_velocity)
        return np.mean(self.angvel_history, axis=0)

    def _reset_filters(self) -> None:
        """清空所有滤波历史缓冲区并重置初始帧标志"""
        self.position_history.clear()
        self.rotation_history.clear()
        self.linvel_history.clear()
        self.angvel_history.clear()
        self.is_first_frame = True

    # -------------------------------------------------
    def __del__(self):
        """析构函数：自动清理资源"""
        self.disconnect()


# ========================================================================================================
if __name__ == "__main__":
    pass