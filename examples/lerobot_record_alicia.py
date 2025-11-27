
#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
    Alicia-D 主臂遥操作 Cytobot R6 机械臂同步控制
    Date: 2025-12-02
"""
import time
from cytobot.robots.cytobot_r6arm import CytoArm, CytoArmConfig
from cytobot.teleoperators.alicia import Alicia, AliciaConfig
from cytobot.utils.common import setup_logger
from cytobot.utils.robot_state import JointList

def main_sync_control(frequency: int = 30):
    """Alicia 主臂遥操作控制 CytoArm 从臂"""
    logger = setup_logger("lerobot_record_alicia")
    alicia = Alicia(AliciaConfig(debug=True))
    cyto_arm = CytoArm(CytoArmConfig(debug=False))

    try:
        # 连接设备
        if not (alicia.connect() and cyto_arm.connect()):
            logger.error("❌ 设备连接失败")
            return
        logger.info("✅ 设备连接成功")

        # 解锁主臂并同步初始位姿
        # alicia.set_torque_mode(is_lock=False)
        if not alicia.move_to_start_joints(cyto_arm.get_arm_joint()):
            logger.error("❌ 初始位姿同步失败")
            return
        logger.info("✅ 开始同步控制 (按 Ctrl+C 停止)")

        # 同步控制循环
        control_period = 1.0 / frequency
        while True:
            loop_start = time.perf_counter()

            # 获取主臂状态并转换为从臂动作
            leader_state = alicia.get_raw_state()
            robot_action = alicia.get_robot_action_from_alicia(leader_state)
            alicia._print_alicia_state(leader_state)

            if robot_action is None:
                time.sleep(control_period)
                continue

            # 控制从臂和夹爪
            cyto_arm.move_to_joint(JointList(robot_action), vel_factor=0.3, wait=False, is_rad=True)
            cyto_arm.gripper.send_action_move(robot_action.grip_pct)

            # 精确延时
            sleep_time = max(0.0, control_period - (time.perf_counter() - loop_start))
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        logger.info("🛑 用户中断")
    except Exception as e:
        logger.error(f"❌ 错误: {e}", exc_info=True)
    finally:
        alicia.disconnect()
        cyto_arm.disconnect()
        logger.info("✅ 已断开连接")


if __name__ == '__main__':
    main_sync_control(frequency=30)
