import torch

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.datasets.utils import hw_to_dataset_features
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.pi0.modeling_pi0 import PI0Policy
from lerobot.policies.utils import build_inference_frame, make_robot_action
from lerobot.robots.so_follower import SO100Follower, SO100FollowerConfig

MAX_EPISODES = 5
MAX_STEPS_PER_EPISODE = 20


def main():
    device = torch.device("mps")  # 或 "cuda" 或 "cpu"
    model_id = "lerobot/pi0_base"

    model = PI0Policy.from_pretrained(model_id)

    preprocess, postprocess = make_pre_post_processors(
        model.config,
        model_id,
        # 此覆盖允许在 MPS 上运行，否则默认使用 CUDA（如果可用）
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )

    # 使用 lerobot-find-port 查找端口
    follower_port = ...  # 类似 "/dev/tty.usbmodem58760431631"

    # 机器人 ID 用于加载正确的校准文件
    follower_id = ...  # 类似 "follower_so100"

    # 机器人和环境配置
    # 相机键名必须与训练时使用的名称和分辨率匹配！
    # 您可以在 Hub 上模型卡片的 info.json 中查看模型期望的相机键名
    camera_config = {
        "base_0_rgb": OpenCVCameraConfig(index_or_path=0, width=640, height=480, fps=30),
        "left_wrist_0_rgb": OpenCVCameraConfig(index_or_path=1, width=640, height=480, fps=30),
        "right_wrist_0_rgb": OpenCVCameraConfig(index_or_path=2, width=640, height=480, fps=30),
    }

    robot_cfg = SO100FollowerConfig(port=follower_port, id=follower_id, cameras=camera_config)
    robot = SO100Follower(robot_cfg)
    robot.connect()

    task = ""  # 类似 "pick the red block"
    robot_type = ""  # 类似 "so100_follower"，用于多具身数据集

    # 用于将原始观测键名映射到策略期望的键名
    action_features = hw_to_dataset_features(robot.action_features, "action")
    obs_features = hw_to_dataset_features(robot.observation_features, "observation")
    dataset_features = {**action_features, **obs_features}

    for _ in range(MAX_EPISODES):
        for _ in range(MAX_STEPS_PER_EPISODE):
            obs = robot.get_observation()
            obs_frame = build_inference_frame(
                observation=obs, ds_features=dataset_features, device=device, task=task, robot_type=robot_type
            )

            obs = preprocess(obs_frame)

            action = model.select_action(obs)
            action = postprocess(action)
            action = make_robot_action(action, dataset_features)
            robot.send_action(action)

        print("Episode finished! Starting new episode...")


if __name__ == "__main__":
    main()
