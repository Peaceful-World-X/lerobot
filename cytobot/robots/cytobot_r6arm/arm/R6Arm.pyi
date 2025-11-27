"""
6-DOF robotic arm control module
"""
from __future__ import annotations

import typing

import pybind11_stubgen.typing_ext

__all__ = ['ArmState', 'CARTESIAN_ADMITTANCE', 'CARTESIAN_IMPEDANCE', 'CartesianPose', 'CartesianVelocity', 'ControlModeType', 'EMERGENCY_STOP', 'ErrorCode', 'ErrorState', 'ExecuteResult', 'FAILED', 'INVERSE_DYNAMICS_FAILURE', 'INVERSE_KINEMATICS_FAILURE', 'JOINT_ADMITTANCE', 'JOINT_IMPEDANCE', 'JointPosition', 'JointTorques', 'JointVelocity', 'LIMIT_VIOLATION', 'MANUAL', 'MOTOR_FAILURE', 'POWER_FAILURE', 'R6Arm', 'SUCCESS', 'Stiffness', 'TIMEOUT', 'TOTAL', 'UNINITIALIZED']
class ArmState:
    """
    表示机械臂的完整状态。
    """
    def __init__(self) -> None:
        """
        默认构造函数。
        """
    def __repr__(self) -> str:
        ...
    @property
    def m_error_state(self) -> ...:
        """
        错误状态 (ErrorState)。
        """
    @property
    def m_pose(self) -> CartesianPose:
        """
        测量到的笛卡尔位姿 (CartesianPose)。
        """
    @property
    def m_q(self) -> JointPosition:
        """
        测量到的关节位置 (JointPosition)。
        """
    @property
    def m_qd(self) -> JointVelocity:
        """
        测量到的关节速度 (JointVelocity)。
        """
    @property
    def m_tau(self) -> JointTorques:
        """
        测量到的关节扭矩 (JointTorques)。
        """
    @property
    def m_velocity(self) -> CartesianVelocity:
        """
        测量到的笛卡尔速度 (CartesianVelocity)。
        """
class CartesianPose:
    """
    表示末端执行器笛卡尔坐标系下的位姿（位置和方向）。
    """
    @typing.overload
    def __init__(self) -> None:
        """
        默认构造函数（单位位姿）。
        """
    @typing.overload
    def __init__(self, position: list[float], orientation: list[float]) -> None:
        """
        从位置和方向数组构造。
        """
    @typing.overload
    def __init__(self, x: float, y: float, z: float, roll: float, pitch: float, yaw: float) -> None:
        """
        从 x, y, z 和 roll(rx), pitch(ry), yaw(rz) 构造。roll, pitch, yaw 单位为弧度。
        """
    def __repr__(self) -> str:
        ...
    @property
    def orientation(self) -> list[float]:
        """
        方向 [roll, pitch, yaw] 弧度。
        """
    @orientation.setter
    def orientation(self, arg1: list[float]) -> None:
        ...
    @property
    def position(self) -> list[float]:
        """
        位置 [x, y, z] 米。
        """
    @position.setter
    def position(self, arg1: list[float]) -> None:
        ...
class CartesianVelocity:
    """
    表示末端执行器笛卡尔坐标系下的速度（线速度和角速度）。
    """
    @typing.overload
    def __init__(self) -> None:
        """
        默认构造函数（零速度）。
        """
    @typing.overload
    def __init__(self, linear_velocity: list[float], angular_velocity: list[float]) -> None:
        """
        从线速度和角速度数组构造。
        """
    @typing.overload
    def __init__(self, vx: float, vy: float, vz: float, wx: float, wy: float, wz: float) -> None:
        """
        从 vx, vy, vz 和 wx, wy, wz 构造。
        """
    def __repr__(self) -> str:
        ...
    @property
    def angular_velocity(self) -> list[float]:
        """
        角速度 [rx, ry, rz] 弧度/秒。
        """
    @angular_velocity.setter
    def angular_velocity(self, arg1: list[float]) -> None:
        ...
    @property
    def linear_velocity(self) -> list[float]:
        """
        线速度 [dx, dy, dz] 米/秒。
        """
    @linear_velocity.setter
    def linear_velocity(self, arg1: list[float]) -> None:
        ...
class ControlModeType:
    """
    机器人控制模式的枚举。

    Members:

      CARTESIAN_IMPEDANCE

      CARTESIAN_ADMITTANCE

      JOINT_IMPEDANCE

      JOINT_ADMITTANCE

      MANUAL
    """
    CARTESIAN_ADMITTANCE: typing.ClassVar[ControlModeType]  # value = <ControlModeType.CARTESIAN_ADMITTANCE: 1>
    CARTESIAN_IMPEDANCE: typing.ClassVar[ControlModeType]  # value = <ControlModeType.CARTESIAN_IMPEDANCE: 0>
    JOINT_ADMITTANCE: typing.ClassVar[ControlModeType]  # value = <ControlModeType.JOINT_ADMITTANCE: 3>
    JOINT_IMPEDANCE: typing.ClassVar[ControlModeType]  # value = <ControlModeType.JOINT_IMPEDANCE: 2>
    MANUAL: typing.ClassVar[ControlModeType]  # value = <ControlModeType.MANUAL: 4>
    __members__: typing.ClassVar[dict[str, ControlModeType]]  # value = {'CARTESIAN_IMPEDANCE': <ControlModeType.CARTESIAN_IMPEDANCE: 0>, 'CARTESIAN_ADMITTANCE': <ControlModeType.CARTESIAN_ADMITTANCE: 1>, 'JOINT_IMPEDANCE': <ControlModeType.JOINT_IMPEDANCE: 2>, 'JOINT_ADMITTANCE': <ControlModeType.JOINT_ADMITTANCE: 3>, 'MANUAL': <ControlModeType.MANUAL: 4>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: int) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: int) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class ErrorCode:
    """
    各种错误代码的枚举。

    Members:

      EMERGENCY_STOP

      LIMIT_VIOLATION

      POWER_FAILURE

      MOTOR_FAILURE

      INVERSE_KINEMATICS_FAILURE

      INVERSE_DYNAMICS_FAILURE

      TOTAL
    """
    EMERGENCY_STOP: typing.ClassVar[ErrorCode]  # value = <ErrorCode.EMERGENCY_STOP: 0>
    INVERSE_DYNAMICS_FAILURE: typing.ClassVar[ErrorCode]  # value = <ErrorCode.INVERSE_DYNAMICS_FAILURE: 5>
    INVERSE_KINEMATICS_FAILURE: typing.ClassVar[ErrorCode]  # value = <ErrorCode.INVERSE_KINEMATICS_FAILURE: 4>
    LIMIT_VIOLATION: typing.ClassVar[ErrorCode]  # value = <ErrorCode.LIMIT_VIOLATION: 1>
    MOTOR_FAILURE: typing.ClassVar[ErrorCode]  # value = <ErrorCode.MOTOR_FAILURE: 3>
    POWER_FAILURE: typing.ClassVar[ErrorCode]  # value = <ErrorCode.POWER_FAILURE: 2>
    TOTAL: typing.ClassVar[ErrorCode]  # value = <ErrorCode.TOTAL: 255>
    __members__: typing.ClassVar[dict[str, ErrorCode]]  # value = {'EMERGENCY_STOP': <ErrorCode.EMERGENCY_STOP: 0>, 'LIMIT_VIOLATION': <ErrorCode.LIMIT_VIOLATION: 1>, 'POWER_FAILURE': <ErrorCode.POWER_FAILURE: 2>, 'MOTOR_FAILURE': <ErrorCode.MOTOR_FAILURE: 3>, 'INVERSE_KINEMATICS_FAILURE': <ErrorCode.INVERSE_KINEMATICS_FAILURE: 4>, 'INVERSE_DYNAMICS_FAILURE': <ErrorCode.INVERSE_DYNAMICS_FAILURE: 5>, 'TOTAL': <ErrorCode.TOTAL: 255>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: int) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: int) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class ErrorState:
    """
    表示机械臂的错误状态。
    """
    def __init__(self) -> None:
        """
        默认构造函数。
        """
    def __repr__(self) -> str:
        ...
    @property
    def emergency_stop(self) -> int:
        """
        如果存在紧急停止错误则为 True。
        """
    @emergency_stop.setter
    def emergency_stop(self, arg1: bool) -> None:
        ...
    @property
    def inverse_dynamics_failure(self) -> int:
        """
        如果存在逆动力学失败错误则为 True。
        """
    @inverse_dynamics_failure.setter
    def inverse_dynamics_failure(self, arg1: bool) -> None:
        ...
    @property
    def inverse_kinematics_failure(self) -> int:
        """
        如果存在逆运动学失败错误则为 True。
        """
    @inverse_kinematics_failure.setter
    def inverse_kinematics_failure(self, arg1: bool) -> None:
        ...
    @property
    def limit_violation(self) -> int:
        """
        如果存在限位违反错误则为 True。
        """
    @limit_violation.setter
    def limit_violation(self, arg1: bool) -> None:
        ...
    @property
    def motor_failure(self) -> int:
        """
        如果存在电机故障错误则为 True。
        """
    @motor_failure.setter
    def motor_failure(self, arg1: bool) -> None:
        ...
    @property
    def power_failure(self) -> int:
        """
        如果存在电源故障错误则为 True。
        """
    @power_failure.setter
    def power_failure(self, arg1: bool) -> None:
        ...
    @property
    def raw_value(self) -> int:
        """
        原始错误值。
        """
    @raw_value.setter
    def raw_value(self, arg0: int) -> None:
        ...
class ExecuteResult:
    """
    执行操作的结果。

    Members:

      SUCCESS

      FAILED

      TIMEOUT

      UNINITIALIZED
    """
    FAILED: typing.ClassVar[ExecuteResult]  # value = <ExecuteResult.FAILED: 1>
    SUCCESS: typing.ClassVar[ExecuteResult]  # value = <ExecuteResult.SUCCESS: 0>
    TIMEOUT: typing.ClassVar[ExecuteResult]  # value = <ExecuteResult.TIMEOUT: 2>
    UNINITIALIZED: typing.ClassVar[ExecuteResult]  # value = <ExecuteResult.UNINITIALIZED: 3>
    __members__: typing.ClassVar[dict[str, ExecuteResult]]  # value = {'SUCCESS': <ExecuteResult.SUCCESS: 0>, 'FAILED': <ExecuteResult.FAILED: 1>, 'TIMEOUT': <ExecuteResult.TIMEOUT: 2>, 'UNINITIALIZED': <ExecuteResult.UNINITIALIZED: 3>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: int) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: int) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
class JointPosition:
    """
    表示关节角度。
    """
    def __getitem__(self, arg0: int) -> float:
        """
        获取指定索引的关节角度。
        """
    @typing.overload
    def __init__(self) -> None:
        """
        默认构造函数。
        """
    @typing.overload
    def __init__(self, position: list[float]) -> None:
        """
        从位置数组构造。
        """
    def __len__(self) -> int:
        ...
    def __repr__(self) -> str:
        ...
    def __setitem__(self, arg0: int, arg1: float) -> None:
        """
        设置指定索引的关节角度。
        """
    @property
    def position(self) -> list[float]:
        """
        关节角度的数组 [rad]。
        """
    @position.setter
    def position(self, arg1: list[float]) -> None:
        ...
class JointTorques:
    """
    表示关节扭矩。
    """
    def __getitem__(self, arg0: int) -> float:
        """
        获取指定索引的关节扭矩。
        """
    @typing.overload
    def __init__(self) -> None:
        """
        默认构造函数。
        """
    @typing.overload
    def __init__(self, torques: list[float]) -> None:
        """
        从扭矩数组构造。
        """
    def __len__(self) -> int:
        ...
    def __repr__(self) -> str:
        ...
    def __setitem__(self, arg0: int, arg1: float) -> None:
        """
        设置指定索引的关节扭矩。
        """
    @property
    def torques(self) -> list[float]:
        """
        关节扭矩的数组 [Nm]。
        """
    @torques.setter
    def torques(self, arg1: list[float]) -> None:
        ...
class JointVelocity:
    """
    表示关节速度。
    """
    def __getitem__(self, arg0: int) -> float:
        """
        获取指定索引的关节速度。
        """
    @typing.overload
    def __init__(self) -> None:
        """
        默认构造函数。
        """
    @typing.overload
    def __init__(self, velocity: list[float]) -> None:
        """
        从速度数组构造。
        """
    def __len__(self) -> int:
        ...
    def __repr__(self) -> str:
        ...
    def __setitem__(self, arg0: int, arg1: float) -> None:
        """
        设置指定索引的关节速度。
        """
    @property
    def velocity(self) -> list[float]:
        """
        关节速度的数组 [rad/s]。
        """
    @velocity.setter
    def velocity(self, arg1: list[float]) -> None:
        ...
class R6Arm:
    """
    提供 R6 机械臂的控制接口。
    """
    def __init__(self, ip_addr: str, port: int) -> None:
        """
        构造函数，用于初始化 R6Arm 对象。
        """
    def async_set_end_effector_pose(self, pose: CartesianPose, callback: typing.Callable[[ExecuteResult], None] = None, velocity: CartesianVelocity = ..., velocity_scaling_factor: float = 1.0) -> None:
        """
        异步设置末端执行器位姿。
        """
    def async_set_end_effector_velocity(self, velocity: CartesianVelocity, callback: typing.Callable[[ExecuteResult], None] = None) -> None:
        """
        异步设置末端执行器速度。
        """
    def async_set_joint_degree(self, joint_angles: JointPosition, callback: typing.Callable[[ExecuteResult], None] = None) -> None:
        """
        异步设置关节角度（度）。
        """
    def async_set_joint_radian(self, joint_angles: JointPosition, callback: typing.Callable[[ExecuteResult], None] = None) -> None:
        """
        异步设置关节角度（弧度）。
        """
    def async_set_joint_velocity(self, joint_velocity: JointVelocity, callback: typing.Callable[[ExecuteResult], None] = None) -> None:
        """
        异步设置关节速度。
        """
    def close(self) -> None:
        """
        关闭与机械臂的连接。
        """
    def get_arm_state(self) -> ArmState:
        """
        检索机械臂的当前状态。
        """
    def get_error_state(self) -> ErrorState:
        """
        获取机械臂的当前错误状态。
        """
    def has_errors(self) -> bool:
        """
        检查机械臂是否有任何活动错误。
        """
    def init(self) -> bool:
        """
        初始化机械臂。
        """
    def recover_error_state(self, error_code: ErrorCode = ...) -> ExecuteResult:
        """
        从特定错误状态中恢复。
        """
    def set_collision_detection(self, lower_torque_thresholds_acceleration: typing.Annotated[list[float], pybind11_stubgen.typing_ext.FixedSize(6)], upper_torque_thresholds_acceleration: typing.Annotated[list[float], pybind11_stubgen.typing_ext.FixedSize(6)], lower_torque_thresholds_nominal: typing.Annotated[list[float], pybind11_stubgen.typing_ext.FixedSize(6)], upper_torque_thresholds_nominal: typing.Annotated[list[float], pybind11_stubgen.typing_ext.FixedSize(6)], lower_force_thresholds_acceleration: typing.Annotated[list[float], pybind11_stubgen.typing_ext.FixedSize(6)], upper_force_thresholds_acceleration: typing.Annotated[list[float], pybind11_stubgen.typing_ext.FixedSize(6)], lower_force_thresholds_nominal: typing.Annotated[list[float], pybind11_stubgen.typing_ext.FixedSize(6)], upper_force_thresholds_nominal: typing.Annotated[list[float], pybind11_stubgen.typing_ext.FixedSize(6)]) -> ExecuteResult:
        """
        设置碰撞检测阈值。

        此函数用于配置机械臂的碰撞检测系统，通过设置关节扭矩和末端执行器力的阈值来检测意外碰撞。
        当检测到的力或扭矩超过设定的阈值时，系统将触发安全保护机制。

        参数:
            lower_torque_thresholds_acceleration (list[float]):
                加速阶段关节扭矩下限阈值，6个双精度数的列表，对应6个关节 [J1, J2, J3, J4, J5, J6]
                单位: N·m (牛顿米)

            upper_torque_thresholds_acceleration (list[float]):
                加速阶段关节扭矩上限阈值，6个双精度数的列表，对应6个关节 [J1, J2, J3, J4, J5, J6]
                单位: N·m (牛顿米)

            lower_torque_thresholds_nominal (list[float]):
                正常运行阶段关节扭矩下限阈值，6个双精度数的列表，对应6个关节 [J1, J2, J3, J4, J5, J6]
                单位: N·m (牛顿米)

            upper_torque_thresholds_nominal (list[float]):
                正常运行阶段关节扭矩上限阈值，6个双精度数的列表，对应6个关节 [J1, J2, J3, J4, J5, J6]
                单位: N·m (牛顿米)

            lower_force_thresholds_acceleration (list[float]):
                加速阶段末端执行器力下限阈值，6个双精度数的列表 [Fx, Fy, Fz, Mx, My, Mz]
                前3个为线性力 (N)，后3个为扭矩 (N·m)

            upper_force_thresholds_acceleration (list[float]):
                加速阶段末端执行器力上限阈值，6个双精度数的列表 [Fx, Fy, Fz, Mx, My, Mz]
                前3个为线性力 (N)，后3个为扭矩 (N·m)

            lower_force_thresholds_nominal (list[float]):
                正常运行阶段末端执行器力下限阈值，6个双精度数的列表 [Fx, Fy, Fz, Mx, My, Mz]
                前3个为线性力 (N)，后3个为扭矩 (N·m)

            upper_force_thresholds_nominal (list[float]):
                正常运行阶段末端执行器力上限阈值，6个双精度数的列表 [Fx, Fy, Fz, Mx, My, Mz]
                前3个为线性力 (N)，后3个为扭矩 (N·m)

        返回:
            ExecuteResult: 执行结果，SUCCESS 表示设置成功，FAILED 表示设置失败

        示例:
            ```python
            # 设置较为宽松的碰撞检测阈值
            lower_torque_acc = [-20.0, -20.0, -15.0, -10.0, -10.0, -5.0]
            upper_torque_acc = [20.0, 20.0, 15.0, 10.0, 10.0, 5.0]
            lower_torque_nom = [-15.0, -15.0, -10.0, -8.0, -8.0, -4.0]
            upper_torque_nom = [15.0, 15.0, 10.0, 8.0, 8.0, 4.0]

            lower_force_acc = [-30.0, -30.0, -30.0, -10.0, -10.0, -10.0]
            upper_force_acc = [30.0, 30.0, 30.0, 10.0, 10.0, 10.0]
            lower_force_nom = [-20.0, -20.0, -20.0, -8.0, -8.0, -8.0]
            upper_force_nom = [20.0, 20.0, 20.0, 8.0, 8.0, 8.0]

            result = arm.set_collision_detection(
                lower_torque_acc, upper_torque_acc,
                lower_torque_nom, upper_torque_nom,
                lower_force_acc, upper_force_acc,
                lower_force_nom, upper_force_nom
            )
            ```

        注意:
            - 加速阶段的阈值通常应该比正常运行阶段更宽松（数值更大）
            - 阈值设置过低可能导致误触发，过高可能无法及时检测到碰撞
            - 建议根据具体应用场景和负载情况调整阈值
            - 所有数组都必须包含恰好6个元素
        """
    def set_control_mode(self, control_mode_type: ControlModeType, stiffness: Stiffness) -> ExecuteResult:
        """
        设置机械臂的控制模式。
        """
    def set_end_effector_load_pose(self, pose: CartesianPose) -> ExecuteResult:
        """
        设置末端执行器负载位姿。
        """
    def set_end_effector_load_weight(self, weight: float) -> ExecuteResult:
        """
        设置末端执行器负载重量。
        """
    def stop_execution(self) -> ExecuteResult:
        """
        停止机械臂的执行。
        """
    def sync_set_end_effector_pose(self, pose: CartesianPose, velocity: CartesianVelocity = ..., velocity_scaling_factor: float = 1.0) -> ExecuteResult:
        """
        同步设置末端执行器位姿。
        """
    def sync_set_end_effector_velocity(self, velocity: CartesianVelocity) -> ExecuteResult:
        """
        同步设置末端执行器速度。
        """
    def sync_set_joint_degree(self, joint_angles: JointPosition) -> ExecuteResult:
        """
        同步设置关节角度（度）。
        """
    def sync_set_joint_radian(self, joint_angles: JointPosition) -> ExecuteResult:
        """
        同步设置关节角度（弧度）。
        """
    def sync_set_joint_velocity(self, joint_velocity: JointVelocity) -> ExecuteResult:
        """
        同步设置关节速度。
        """
    def sync_wait_for_finished(self) -> ExecuteResult:
        """
        等待所有发往机械臂的命令完成。
        """
class Stiffness:
    """
    控制模式的刚度参数。
    """
    def __getitem__(self, arg0: int) -> float:
        """
        获取指定索引的刚度值。
        """
    @typing.overload
    def __init__(self) -> None:
        """
        默认构造函数（零刚度）。
        """
    @typing.overload
    def __init__(self, stiffness: list[float]) -> None:
        """
        从刚度数组构造。
        """
    def __len__(self) -> int:
        ...
    def __repr__(self) -> str:
        ...
    def __setitem__(self, arg0: int, arg1: float) -> None:
        """
        设置指定索引的刚度值。
        """
    @property
    def stiffness(self) -> list[float]:
        """
        刚度值（6个双精度数的数组）。
        """
    @stiffness.setter
    def stiffness(self, arg1: list[float]) -> None:
        ...

CARTESIAN_ADMITTANCE: ControlModeType  # value = <ControlModeType.CARTESIAN_ADMITTANCE: 1>
CARTESIAN_IMPEDANCE: ControlModeType  # value = <ControlModeType.CARTESIAN_IMPEDANCE: 0>
EMERGENCY_STOP: ErrorCode  # value = <ErrorCode.EMERGENCY_STOP: 0>
FAILED: ExecuteResult  # value = <ExecuteResult.FAILED: 1>
INVERSE_DYNAMICS_FAILURE: ErrorCode  # value = <ErrorCode.INVERSE_DYNAMICS_FAILURE: 5>
INVERSE_KINEMATICS_FAILURE: ErrorCode  # value = <ErrorCode.INVERSE_KINEMATICS_FAILURE: 4>
JOINT_ADMITTANCE: ControlModeType  # value = <ControlModeType.JOINT_ADMITTANCE: 3>
JOINT_IMPEDANCE: ControlModeType  # value = <ControlModeType.JOINT_IMPEDANCE: 2>
LIMIT_VIOLATION: ErrorCode  # value = <ErrorCode.LIMIT_VIOLATION: 1>
MANUAL: ControlModeType  # value = <ControlModeType.MANUAL: 4>
MOTOR_FAILURE: ErrorCode  # value = <ErrorCode.MOTOR_FAILURE: 3>
POWER_FAILURE: ErrorCode  # value = <ErrorCode.POWER_FAILURE: 2>
SUCCESS: ExecuteResult  # value = <ExecuteResult.SUCCESS: 0>
TIMEOUT: ExecuteResult  # value = <ExecuteResult.TIMEOUT: 2>
TOTAL: ErrorCode  # value = <ErrorCode.TOTAL: 255>
UNINITIALIZED: ExecuteResult  # value = <ExecuteResult.UNINITIALIZED: 3>
