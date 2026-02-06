"""此脚本演示如何在真实世界数据集上训练 Diffusion 策略。"""

from pathlib import Path

import torch

from lerobot.configs.types import FeatureType
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.utils import dataset_to_policy_features
from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
from lerobot.policies.factory import make_pre_post_processors


def make_delta_timestamps(delta_indices: list[int] | None, fps: int) -> list[float]:
    if delta_indices is None:
        return [0]

    return [i / fps for i in delta_indices]


def main():
    output_directory = Path("outputs/robot_learning_tutorial/diffusion")
    output_directory.mkdir(parents=True, exist_ok=True)

    # 选择您的设备
    device = torch.device("mps")  # 或 "cuda" 或 "cpu"

    dataset_id = "lerobot/svla_so101_pickplace"

    # 这指定了模型将期望的输入和将产生的输出
    dataset_metadata = LeRobotDatasetMetadata(dataset_id)
    features = dataset_to_policy_features(dataset_metadata.features)

    output_features = {key: ft for key, ft in features.items() if ft.type is FeatureType.ACTION}
    input_features = {key: ft for key, ft in features.items() if key not in output_features}

    cfg = DiffusionConfig(input_features=input_features, output_features=output_features)
    policy = DiffusionPolicy(cfg)
    preprocessor, postprocessor = make_pre_post_processors(cfg, dataset_stats=dataset_metadata.stats)

    policy.train()
    policy.to(device)

    # 为了执行动作分块，ACT 期望一定数量的动作作为目标
    delta_timestamps = {
        "observation.state": make_delta_timestamps(cfg.observation_delta_indices, dataset_metadata.fps),
        "action": make_delta_timestamps(cfg.action_delta_indices, dataset_metadata.fps),
    }

    # 如果存在图像特征，则添加
    delta_timestamps |= {
        k: make_delta_timestamps(cfg.observation_delta_indices, dataset_metadata.fps)
        for k in cfg.image_features
    }

    # 实例化数据集
    dataset = LeRobotDataset(dataset_id, delta_timestamps=delta_timestamps)

    # 为离线训练创建优化器和数据加载器
    optimizer = cfg.get_optimizer_preset().build(policy.parameters())
    batch_size = 32
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=device.type != "cpu",
        drop_last=True,
    )

    # 训练步数和日志记录频率
    training_steps = 1
    log_freq = 1

    # 运行训练循环
    step = 0
    done = False
    while not done:
        for batch in dataloader:
            batch = preprocessor(batch)
            loss, _ = policy.forward(batch)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

            if step % log_freq == 0:
                print(f"step: {step} loss: {loss.item():.3f}")
            step += 1
            if step >= training_steps:
                done = True
                break

    # 保存策略检查点，以及预处理器/后处理器
    policy.save_pretrained(output_directory)
    preprocessor.save_pretrained(output_directory)
    postprocessor.save_pretrained(output_directory)

    # 将所有资源保存到 Hub
    policy.push_to_hub("<user>/robot_learning_tutorial_diffusion")
    preprocessor.push_to_hub("<user>/robot_learning_tutorial_diffusion")
    postprocessor.push_to_hub("<user>/robot_learning_tutorial_diffusion")


if __name__ == "__main__":
    main()
