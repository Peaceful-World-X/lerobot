import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_policy, make_pre_post_processors
from lerobot.policies.sac.reward_model.configuration_classifier import RewardClassifierConfig


def main():
    # 用于训练的设备
    device = "mps"  # 或 "cuda"，或 "cpu"

    # Load the dataset used for training
    repo_id = "lerobot/example_hil_serl_dataset"
    dataset = LeRobotDataset(repo_id)

    # Configure the policy to extract features from the image frames
    camera_keys = dataset.meta.camera_keys

    config = RewardClassifierConfig(
        num_cameras=len(camera_keys),
        device=device,
        # 用于从图像帧中提取特征的骨干模型
        model_name="microsoft/resnet-18",
    )

    # 创建策略、预处理器和优化器
    policy = make_policy(config, ds_meta=dataset.meta)
    optimizer = config.get_optimizer_preset().build(policy.parameters())
    preprocessor, _ = make_pre_post_processors(policy_cfg=config, dataset_stats=dataset.meta.stats)

    classifier_id = "<user>/reward_classifier_hil_serl_example"

    # 实例化数据加载器
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=16, shuffle=True)

    # 训练循环
    num_epochs = 5
    for epoch in range(num_epochs):
        total_loss = 0
        total_accuracy = 0
        for batch in dataloader:
            # 预处理批次并将其移动到正确的设备。
            batch = preprocessor(batch)

            # 前向传播
            loss, output_dict = policy.forward(batch)

            # 反向传播和优化
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()
            total_accuracy += output_dict["accuracy"]

        avg_loss = total_loss / len(dataloader)
        avg_accuracy = total_accuracy / len(dataloader)
        print(f"Epoch {epoch + 1}/{num_epochs}, Loss: {avg_loss:.4f}, Accuracy: {avg_accuracy:.2f}%")

    print("训练完成！")

    # 现在您可以保存训练好的策略。
    policy.push_to_hub(classifier_id)


if __name__ == "__main__":
    main()
