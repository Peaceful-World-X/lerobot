# ========================================= 1. 微调SmolVLA =========================================
# 拉取镜像
docker pull docker.1ms.run/huggingface/lerobot-gpu:latest

# 初始化容器
docker run -it \
  --name xwy_lerobot \
  --init \
  --gpus all \
  -e NVIDIA_VISIBLE_DEVICES=all \
  -e CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7 \
  --shm-size=64G \
  --network host \
  -v /home/xuewenya/code:/home/xuewenya/code \
  -v /home/models:/home/models \
  -v /home/results:/home/results \
  -v /home/datasets:/home/datasets \
  -v /home/datasets_v2:/home/datasets_v2 \
  docker.1ms.run/huggingface/lerobot-gpu:latest

# 管理员权限进入命令行
docker exec -u 0 -it xwy_lerobot /bin/bash
# 普通用户进入命令行
docker exec -it xwy_lerobot /bin/bash

# 激活环境
cd /home/xuewenya/code/lerobot
source /lerobot/.venv/bin/activate
export HF_ENDPOINT=https://hf-mirror.com


# ------------------------------------------ 微调 ------------------------------------------
chmod -R a+rX .../datasets/cytoderm10_lerobot_v2
python -m ensurepip --upgrade && python -m pip install websockets msgpack

# 2.1 ->3.0
python3 src/lerobot/datasets/v30/convert_dataset_v21_to_v30.py \
  --repo-id=cytoderm10_lerobot_v2 \
  --root=/home/xuewenya/code/lerobot/datasets \
  --push-to-hub=false

# 示例：SmolVLA 从零开始预训练
lerobot-train \
  --policy.type=smolvla \
  --policy.model_id=microsoft/phi-2 \
  --policy.vision_backbone=openai/clip-vit-large-patch14 \
  --dataset.repo_id=lerobot/libero_100 \
  --batch_size=8 \
  --steps=200000 \
  --eval_freq=50000 \
  --num_workers=4 \
  --policy.device=cuda \
  --wandb.enable=true \
  --policy.push_to_hub=true \
  --policy.repo_id=username/smolvla_libero_100

## 示例：SmolVLA 单卡微调预训练模型
lerobot-train \
  --policy.path=./pretrain/smolvla_base \                     # 预训练基座模型（450M参数）
  --dataset.repo_id=/path/to/local/dataset \                  # 本地数据集路径
  --policy.chunk_size=10 \                                    # 每次推理输出的步数
  --batch_size=8 \                                            # 批大小
  --steps=20000 \
  --policy.push_to_hub=false \                                # PyTorch 会在每次训练时检查是否有参数未被使用
  --wandb.enable=false \
  --rename_map='{"observation.images.camera_front": "observation.images.camera1", "observation.images.camera_wrist": "observation.images.camera2"}'

## 示例：SmolVLA 多卡分布式训练（8 GPU）
accelerate launch \
  --multi_gpu \
  --num_processes=8 \
  $(which lerobot-train) \
  --policy.path=/home/xuewenya/code/lerobot/pretrain/smolvla_base \
  --dataset.repo_id=/home/xuewenya/code/lerobot/datasets/cytoderm10_lerobot_v2 \
  --output_dir=/home/results/xuewenyao/smolvla/ \
  --policy.chunk_size=50 \
  --batch_size=64 \
  --steps=80000 \
  --save_freq=20000 \
  --policy.push_to_hub=false \
  --ddp_find_unused_parameters=false \
  --wandb.enable=false \
  --rename_map='{"observation.images.exterior_image": "observation.images.camera1", "observation.images.wrist_image_right": "observation.images.camera2"}' \
```

# ------------------------------------------ websocket 推理 ------------------------------------------
/home/results/xuewenyao/smolvla/080000/pretrained_model
/home/results/xuewenyao/smolvla/020000/pretrained_model

ps aux | grep python
pkill -f "websocket_policy_server"

cd /home/xuewenya/code/lerobot
PYTHONPATH=src python -m lerobot.serving.websocket_policy_server \
  --host=0.0.0.0 \
  --port=8011 \
  --policy.path=/Users/cytoderm-02/code/models/smolvla/080000/pretrained_model \
  --policy.device=cpu

lerobot-serve-policy \
  --host=0.0.0.0 \
  --port=8011 \
  --policy.path=/Users/cytoderm-02/code/models/smolvla/080000/pretrained_model \
  --policy.device=mps \
  --policy.num_steps=6 \
  --policy.chunk_size=8 \
  --policy.use_cache=true \
  --policy.n_action_steps=10 \
  --policy.use_cache=true \
  --policy.seed=42