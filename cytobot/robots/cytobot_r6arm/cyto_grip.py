#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
    Cytobot Twin Gripper 夹爪控制接口
    Date: 2025-11-28
    Author: Xue Wenyao

    use grip/gripper.cpython-310-x86_64-linux-gnu.so
"""

import logging
import os
import sys
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_SRC_FILE = Path(__file__).resolve()
_PROJECT_ROOT = _SRC_FILE.parents[3]
CONFIG_PATH = _SRC_FILE.parent / "grip" / "config.yaml"
ENABLE_REAL = os.path.exists("/sys/class/net/can0")
LOGGER_NAME = "cyto_grip" if ENABLE_REAL else "cyto_grip_simu"
str(_PROJECT_ROOT) in sys.path or sys.path.insert(0, str(_PROJECT_ROOT))

import yaml
from cytobot.utils.common import setup_logger
from cytobot.utils.robot_state import GripperStruct

# ========================================================================================================
@dataclass(slots=True)
class CytoGripperConfig:
    # 基础配置
    debug: bool = False
    device_index: int = 0
    actuator_id: int = 1
    log_out: str = "both"

    # 控制参数
    smooth: float = 0.80              # 平滑系数 [0.0-1.0]
    pct_tog: float = 0.50             # 切换所需的开度阈值
    pct_dur: float = 0.1              # 切换所需的开度维持时长(秒)

    # 限制参数
    pct_min: float = 0.0              # 最小开度 [0.0-1.0]
    vel_max: float = 0.0              # 最大速度 (m/s)
    tor_max: float = 0.0              # 最大力矩 (N·m)

    def __post_init__(self):
        """配置验证"""
        self._validate()

    def _validate(self) -> None:
        """验证配置参数的合法性"""
        if not 0.0 <= self.smooth <= 1.0:
            raise ValueError(f"smooth 必须在 [0.0, 1.0] 范围内，当前值: {self.smooth}")
        if not 0.0 <= self.pct_tog <= 1.0:
            raise ValueError(f"pct_tog 必须在 [0.0, 1.0] 范围内，当前值: {self.pct_tog}")
        if not 0.0 <= self.pct_min <= 1.0:
            raise ValueError(f"pct_min 必须在 [0.0, 1.0] 范围内，当前值: {self.pct_min}")
        if self.pct_dur < 0:
            raise ValueError(f"pct_dur 必须为非负数，当前值: {self.pct_dur}")

    @classmethod
    def load(cls, config_path: Optional[str | Path] = None) -> "CytoGripperConfig":
        cfg_path = Path(config_path) if config_path else CONFIG_PATH
        cfg_path = cfg_path.resolve()
        if not cfg_path.exists():
            print(f"配置文件 {cfg_path} 不存在，使用默认配置")
            return cls()

        try:
            raw_text = cfg_path.read_text(encoding="utf-8")
            data = yaml.safe_load(raw_text) or {}
            gripper_cfg = data.get("gripper", {})
            return cls(**gripper_cfg)
        except Exception as exc:
            print("读取配置文件失败: %s，使用默认配置", exc)
            return cls()


# 抽象基类
class BaseGripper(ABC):
    """夹爪基类 - 定义通用接口和共享逻辑"""
    def __init__(self, config: Optional[str | Path | CytoGripperConfig] = None):
        # 配置加载
        if isinstance(config, CytoGripperConfig):
            self.config = config
        else:
            self.config = CytoGripperConfig.load(config)

        # 日志设置
        self.logger = setup_logger(LOGGER_NAME, output=self.config.log_out)
        if self.config.debug:
            self.logger.setLevel(logging.DEBUG)
            self.logger.debug("调试模式已启用")

        # 共享状态
        self._max_travel: float = 0.130  # 默认最大行程
        self._last_pct: float = 1.0      # 上次开度百分比
        self._lock = threading.RLock()   # 线程锁
        self._gripper_closed: bool = False
        self._pinch_zero_start_time: Optional[float] = None

    # ----------------------------------------------------------------
    # 抽象方法 - 子类必须实现
    # ----------------------------------------------------------------
    @property
    @abstractmethod
    def connected(self) -> bool:
        """检查夹爪是否已连接"""
        pass

    @abstractmethod
    def connect(self) -> bool:
        """连接夹爪"""
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """断开夹爪连接"""
        pass

    @abstractmethod
    def _send_target(self, position: float, velocity: float, torque: float) -> None:
        """发送目标位置到硬件/仿真 - 底层实现"""
        pass

    # ----------------------------------------------------------------
    # 通用控制方法
    # ----------------------------------------------------------------
    @abstractmethod
    def stop(self) -> bool:
        """紧急停止"""
        pass

    def open(self, velocity: Optional[float] = None, torque: Optional[float] = None) -> bool:
        """全开"""
        return self.send_action_move(1.0, velocity, torque)

    def close(self, velocity: Optional[float] = None, torque: Optional[float] = None) -> bool:
        """全闭"""
        return self.send_action_move(0.0, velocity, torque)

    def send_action_move(self, percentage: float, velocity: Optional[float] = None, torque: Optional[float] = None) -> bool:
        """发送开合比例的连续控制指令"""
        if not self.connected:
            self.logger.debug("夹爪未连接，尝试自动连接...")
            if not self.connect():
                return False

        pct = self._smooth_pct(percentage)
        target_pos = self._pct_to_pos(pct)
        vel = velocity if velocity is not None else self.config.vel_max
        tor = torque if torque is not None else self.config.tor_max

        try:
            with self._lock:
                self._send_target(target_pos, vel, tor)
                self._last_pct = pct
                self._gripper_closed = pct <= 0.1

            self.logger.debug(f"✅ 发送成功: [{pct*100:>6.2f}%]")
            return True

        except Exception as exc:
            self.logger.error(f"发送指令失败: {exc}")
            return False

    def send_action_toggle(self, percentage: float, velocity: Optional[float] = None, torque: Optional[float] = None) -> bool:
        """发送开合切换的控制指令：当 percentage 持续低于阈值一段时间后切换状态"""
        if not self.connected:
            if not self.connect():
                return False

        vel = velocity if velocity is not None else self.config.vel_max
        tor = torque if torque is not None else self.config.tor_max

        try:
            current_time = time.monotonic()

            # 检测触发条件
            if percentage < self.config.pct_tog:
                if self._pinch_zero_start_time is None:
                    self._pinch_zero_start_time = current_time
                elif current_time - self._pinch_zero_start_time >= self.config.pct_dur:
                    # 切换状态
                    with self._lock:
                        self._gripper_closed = not self._gripper_closed
                        target_pct = 0.0 if self._gripper_closed else 1.0
                        target_pos = self._pct_to_pos(target_pct)
                        self._send_target(target_pos, vel, tor)
                        self._pinch_zero_start_time = None

                    status = "🤏 闭合" if self._gripper_closed else "✋ 张开"
                    self.logger.info(status)
            else:
                self._pinch_zero_start_time = None

            return True

        except Exception as exc:
            self.logger.error(f"发送指令失败: {exc}")
            return False

    @abstractmethod
    def get_state(self) -> GripperStruct:
        """获取当前夹爪状态"""
        pass

    # ----------------------------------------------------------------
    # 辅助方法
    # ----------------------------------------------------------------
    def _smooth_pct(self, pct: float) -> float:
        """开闭比例平滑滤波"""
        clamped = max(0.0, min(1.0, float(pct)))
        return self.config.smooth * clamped + (1 - self.config.smooth) * self._last_pct

    def _pct_to_pos(self, pct: float) -> float:
        """开度比例转夹爪位置"""
        limited = self.config.pct_min + pct * (1 - self.config.pct_min)
        return limited * self._max_travel

    def _pos_to_pct(self, pos: float) -> float:
        """夹爪位置转开度比例"""
        if self._max_travel <= 1e-6:
            return 0.0
        raw = pos / self._max_travel
        return max(0.0, min(1.0, raw))

    def __del__(self):
        """析构函数"""
        self.disconnect()

# 真实硬件实现
if ENABLE_REAL:
    sys.path.insert(0, str(_SRC_FILE.parent / "grip"))
    import gripper  # type: ignore

    class CytoGripper(BaseGripper):
        """Cytobot 夹爪控制接口 - 真实硬件版本"""

        def __init__(self, config: Optional[str | Path | CytoGripperConfig] = None):
            super().__init__(config)
            self._gripper: Optional[Any] = None

        @property
        def connected(self) -> bool:
            return self._gripper is not None and self._gripper.is_connected()

        def connect(self) -> bool:
            """连接夹爪硬件"""
            if self._gripper:
                self.logger.debug("夹爪已连接")
                return True

            try:
                cfg = gripper.GripperConfig()
                cfg.device_index = self.config.device_index
                cfg.actuator_id = self.config.actuator_id

                handler = gripper.create_gripper(cfg)
                if not handler.initialize():
                    self.logger.error("夹爪初始化失败")
                    return False

                if not handler.start_realtime_control_mode():
                    self.logger.error("启动实时控制模式失败")
                    handler.shutdown()
                    return False

                self._gripper = handler
                self._max_travel = handler.get_full_travel()
                self.logger.info(f"✅ 夹爪已连接 (max_travel={self._max_travel:.4f}m)")
                return True

            except Exception as exc:
                self.logger.error(f"夹爪连接失败: {exc}")
                return False

        def disconnect(self) -> None:
            """断开夹爪连接"""
            if not self._gripper:
                return

            try:
                self._gripper.shutdown()
                self.logger.info("🔌 夹爪已断开")
            except Exception as exc:
                self.logger.warning(f"断开夹爪失败: {exc}")
            finally:
                self._gripper = None

        def calibrate(self, wait_time: float = 3.0) -> bool:
            """校准夹爪"""
            if not self.connected:
                self.logger.error("夹爪未连接，无法校准")
                return False

            try:
                self.logger.info("开始校准夹爪...")
                if not self._gripper.calibrate():
                    self.logger.error("❌ 夹爪校准失败")
                    return False

                self.logger.info(f"校准中，等待 {wait_time} 秒...")
                time.sleep(wait_time)

                self._max_travel = self._gripper.get_full_travel()
                self.logger.info(f"✅ 夹爪校准完成 (max_travel={self._max_travel:.4f}m)")
                return True

            except Exception as exc:
                self.logger.error(f"校准过程出错: {exc}")
                return False

        def stop(self) -> bool:
            """紧急停止"""
            if not self.connected:
                self.logger.warning("夹爪未连接，无法停止")
                return False

            try:
                self._gripper.stop()
                self.logger.info("夹爪已停止")
                return True
            except Exception as exc:
                self.logger.error(f"停止失败: {exc}")
                return False

        def _send_target(self, position: float, velocity: float, torque: float) -> None:
            """发送目标位置到硬件"""
            self._gripper.update_realtime_target(position, velocity, torque)

        def get_state(self) -> GripperStruct:
            """获取当前夹爪状态"""
            if not self.connected:
                return GripperStruct()

            try:
                with self._lock:
                    pos = float(self._gripper.get_current_position() or 0.0)
                    vel = float(self._gripper.get_current_velocity() or 0.0)
                    tor = float(self._gripper.get_current_torque() or 0.0)
                    pct = self._pos_to_pct(pos)

                return GripperStruct(pct=pct, vel=vel, tor=tor)

            except Exception as exc:
                self.logger.warning(f"读取状态失败: {exc}")
                return GripperStruct()

# 仿真实现
else:
    class CytoGripper(BaseGripper):
        """Cytobot 夹爪控制接口 - 仿真版本"""

        def __init__(self, config: Optional[str | Path | CytoGripperConfig] = None):
            super().__init__(config)

            # 仿真状态
            self._is_connected = False
            self._current_pos = 0.0
            self._current_vel = 0.0
            self._current_tor = 0.0
            self._target_pos = 0.0
            self._target_vel = 0.0
            self._target_tor = 0.0

            # 仿真线程
            self._simulation_thread: Optional[threading.Thread] = None
            self._simulation_running = False
            self._update_rate = 100.0  # Hz
            self.logger.info("🎭 使用仿真夹爪")

        @property
        def connected(self) -> bool:
            return self._is_connected

        def connect(self) -> bool:
            """连接夹爪（仿真模式）"""
            if self._is_connected:
                self.logger.debug("夹爪已连接")
                return True

            try:
                self._is_connected = True
                self._current_pos = self._max_travel  # 初始状态：完全打开
                self._target_pos = self._max_travel

                # 启动仿真线程
                self._simulation_running = True
                self._simulation_thread = threading.Thread(
                    target=self._simulation_loop,
                    daemon=True,
                    name="SimuGripperThread"
                )
                self._simulation_thread.start()

                self.logger.info(f"✅ 夹爪已连接 (max_travel={self._max_travel:.4f}m)")
                return True

            except Exception as exc:
                self.logger.error(f"夹爪连接失败: {exc}")
                return False

        def disconnect(self) -> None:
            """断开夹爪连接（仿真模式）"""
            if not self._is_connected:
                return

            try:
                self._simulation_running = False
                if self._simulation_thread and self._simulation_thread.is_alive():
                    self._simulation_thread.join(timeout=1.0)

                self.logger.info("🔌 夹爪已断开")
            except Exception as exc:
                self.logger.warning(f"断开仿真夹爪失败: {exc}")
            finally:
                self._is_connected = False

        def stop(self) -> bool:
            """紧急停止（仿真模式）"""
            if not self.connected:
                self.logger.warning("夹爪未连接，无法停止")
                return False

            try:
                with self._lock:
                    self._target_pos = self._current_pos
                    self._target_vel = 0.0
                self.logger.info("夹爪已停止")
                return True
            except Exception as exc:
                self.logger.error(f"停止失败: {exc}")
                return False

        def _send_target(self, position: float, velocity: float, torque: float) -> None:
            """发送目标位置到仿真"""
            self._target_pos = position
            self._target_vel = velocity
            self._target_tor = torque

        def get_state(self) -> GripperStruct:
            """获取当前夹爪状态（仿真模式）"""
            if not self.connected:
                return GripperStruct()

            try:
                with self._lock:
                    pct = self._pos_to_pct(self._current_pos)
                    return GripperStruct(pct=pct, vel=self._current_vel, tor=self._current_tor)
            except Exception as exc:
                self.logger.warning(f"读取状态失败: {exc}")
                return GripperStruct()

        def _simulation_loop(self) -> None:
            """仿真更新循环 - 模拟夹爪物理运动"""
            dt = 1.0 / self._update_rate

            while self._simulation_running:
                try:
                    with self._lock:
                        pos_error = self._target_pos - self._current_pos
                        max_step = self._target_vel * dt

                        if abs(pos_error) < 1e-5:
                            self._current_vel = 0.0
                        else:
                            direction = 1.0 if pos_error > 0 else -1.0
                            step = min(abs(pos_error), max_step) * direction
                            self._current_pos += step
                            self._current_vel = step / dt

                        # 限制范围
                        self._current_pos = max(0.0, min(self._max_travel, self._current_pos))

                        # 模拟力矩
                        if abs(pos_error) < 0.001:
                            self._current_tor = self._target_tor * 0.8
                        else:
                            self._current_tor = self._target_tor * 0.3

                    time.sleep(dt)

                except Exception as exc:
                    self.logger.error(f"仿真循环错误: {exc}")
                    time.sleep(dt)

# 工具函数
class GripperUtils:
    """夹爪工具类 - 包含静态工具方法"""

    @staticmethod
    def discover_grippers() -> List[Tuple[int, int]]:
        """发现所有可用的夹爪设备"""
        if not ENABLE_REAL:
            logging.warning("仿真模式下不支持设备发现")
            return []

        logger = setup_logger("cyto_grip_discover", output="both")
        discovered = []
        logger.info("🔍 开始扫描夹爪设备...")

        # 扫描设备索引 0-3，执行器ID 1-2
        for device_idx in range(4):
            for actuator_id in range(1, 3):
                try:
                    cfg = gripper.GripperConfig()
                    cfg.device_index = device_idx
                    cfg.actuator_id = actuator_id

                    handler = gripper.create_gripper(cfg)
                    if handler.initialize():
                        discovered.append((device_idx, actuator_id))
                        logger.info(f"✅ 发现夹爪: device={device_idx}, actuator={actuator_id}")
                        handler.shutdown()
                    else:
                        handler.shutdown()
                except Exception:
                    pass

        logger.info(f"扫描完成，共发现 {len(discovered)} 个夹爪")
        return discovered

    @staticmethod
    def calibrate_all_grippers(wait_time: float = 3.0) -> Dict[Tuple[int, int], bool]:
        """校准所有发现的夹爪"""
        logger = setup_logger("cyto_grip_calibrate_all", output="both")
        results = {}

        grippers_list = GripperUtils.discover_grippers()
        if not grippers_list:
            logger.warning("未发现任何夹爪设备")
            return results

        logger.info(f"开始校准 {len(grippers_list)} 个夹爪...")

        for device_idx, actuator_id in grippers_list:
            logger.info(f"\n{'='*50}")
            logger.info(f"校准夹爪: device={device_idx}, actuator={actuator_id}")
            logger.info(f"{'='*50}")

            try:
                temp_config = CytoGripperConfig(
                    device_index=device_idx,
                    actuator_id=actuator_id
                )

                gripper_instance = CytoGripper(temp_config)
                if gripper_instance.connect():
                    success = gripper_instance.calibrate(wait_time)
                    results[(device_idx, actuator_id)] = success

                    if success:
                        logger.info(f"✅ 夹爪 ({device_idx}, {actuator_id}) 校准成功")
                    else:
                        logger.error(f"❌ 夹爪 ({device_idx}, {actuator_id}) 校准失败")

                    gripper_instance.disconnect()
                else:
                    logger.error(f"❌ 夹爪 ({device_idx}, {actuator_id}) 连接失败")
                    results[(device_idx, actuator_id)] = False

            except Exception as exc:
                logger.error(f"❌ 夹爪 ({device_idx}, {actuator_id}) 校准出错: {exc}")
                results[(device_idx, actuator_id)] = False

        # 打印总结
        logger.info(f"\n{'='*50}")
        logger.info("校准总结:")
        logger.info(f"{'='*50}")
        success_count = sum(1 for v in results.values() if v)
        logger.info(f"成功: {success_count}/{len(results)}")

        for (dev, act), success in results.items():
            status = "✅ 成功" if success else "❌ 失败"
            logger.info(f"  夹爪 (device={dev}, actuator={act}): {status}")

        return results


# ========================================================================================================
if __name__ == "__main__":
    if ENABLE_REAL:
        print("\n开始校准所有夹爪...")
        results = GripperUtils.calibrate_all_grippers(wait_time=3.0)
        print(f"\n校准完成! 成功: {sum(results.values())}/{len(results)}")

    config = CytoGripperConfig(debug=True)
    gripper = CytoGripper(config)
    if gripper.connect():
        gripper.open()
        time.sleep(1)

        state = gripper.get_state()
        print(f"当前状态: pct={state.pct:.2%}, vel={state.vel:.4f}, tor={state.tor:.4f}")

        gripper.close()
        time.sleep(1)
        gripper.disconnect()
    else:
        gripper.disconnect()
