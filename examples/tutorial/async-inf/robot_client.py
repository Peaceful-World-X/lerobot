import threading

from lerobot.async_inference.configs import RobotClientConfig
from lerobot.async_inference.helpers import visualize_action_queue_size
from lerobot.async_inference.robot_client import RobotClient
from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.robots.so_follower import SO100FollowerConfig


def main():
    # 这些相机必须与策略期望的相机匹配 - 使用 lerobot-find-cameras 查找您的相机
    # 检查 Hub 上您正在使用的策略的 config.json 以查看期望的相机规格
    camera_cfg = {
        "up": OpenCVCameraConfig(index_or_path=0, width=640, height=480, fps=30),
        "side": OpenCVCameraConfig(index_or_path=1, width=640, height=480, fps=30),
    }

    # # 使用 lerobot-find-port 查找端口
    follower_port = ...  # 类似 "/dev/tty.usbmodem58760431631"

    # # 机器人 ID 用于加载正确的校准文件
    follower_id = ...  # 类似 "follower_so100"

    robot_cfg = SO100FollowerConfig(port=follower_port, id=follower_id, cameras=camera_cfg)

    server_address = ...  # 类似 "127.0.0.1:8080" 如果使用 localhost

    # 3. 创建客户端配置
    client_cfg = RobotClientConfig(
        robot=robot_cfg,
        server_address=server_address,
        policy_device="mps",
        client_device="cpu",
        policy_type="act",
        pretrained_name_or_path="<user>/robot_learning_tutorial_act",
        chunk_size_threshold=0.5,  # g
        actions_per_chunk=50,  # 确保这小于策略的最大动作数
    )

    # 4. 创建并启动客户端
    client = RobotClient(client_cfg)

    # 5. 提供任务的文本描述
    task = ...

    if client.start():
        # 启动动作接收线程
        action_receiver_thread = threading.Thread(target=client.receive_actions, daemon=True)
        action_receiver_thread.start()

        try:
            # 运行控制循环
            client.control_loop(task)
        except KeyboardInterrupt:
            client.stop()
            action_receiver_thread.join()
            # （可选）绘制动作队列大小
            visualize_action_queue_size(client.action_queue_size)


if __name__ == "__main__":
    main()
