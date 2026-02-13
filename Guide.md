# 1.SmolVLA

## 1.1 初始化
```bash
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

# 管理员权限进入容器
docker exec -u 0 -it xwy_lerobot /bin/bash
# 普通用户进入容器
docker exec -it xwy_lerobot /bin/bash

# 修改HF镜像
echo 'export HF_ENDPOINT=https://hf-mirror.com' >> ~/.bashrc 
source ~/.bashrc 

# 激活环境
cd /home/xuewenya/code/lerobot
source .venv/bin/activate
pip install "lerobot[smolvla,openpi-serving]"

# 清理进程
ps aux | grep python
pkill -9 -f "websocket_policy_server"

# 2.1 -> 3.0 数据集转换
python3 src/lerobot/datasets/v30/convert_dataset_v21_to_v30.py \
  --repo-id=cytoderm10_lerobot_v2 \
  --root=/home/xuewenya/code/lerobot/datasets \
  --push-to-hub=false

# 数据集版本验证
python3 - <<'PY'
import json
p="/home/xuewenya/code/lerobot/datasets/cytoderm10_lerobot_v2/meta/info.json"
print("codebase_version =", json.load(open(p))["codebase_version"])
PY

```

## 1.2 云端微调
### SmolVLA 从零预训练
```bash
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
```

### SmolVLA 单卡微调
```bash
lerobot-train \
  --policy.path=./pretrain/smolvla_base \
  --dataset.repo_id=/path/to/local/dataset \
  --policy.chunk_size=10 \
  --batch_size=8 \
  --steps=20000 \
  --policy.push_to_hub=false \
  --wandb.enable=false \
  --rename_map='{"observation.images.camera_front": "observation.images.camera1", "observation.images.camera_wrist": "observation.images.camera2"}'
```

### SmolVLA 多卡训练（8 GPU）
```bash
# 常用路径
/home/results/xuewenyao/smolvla/080000/pretrained_model
/home/results/xuewenyao/smolvla/020000/pretrained_model

# 使用tmux
tmux new -s smolvla
tmux ls
tmux attach -t smolvla

# 微调
cd /home/xuewenya/code/lerobot
source .venv/bin/activate
accelerate launch \
  --multi_gpu \
  --num_processes=8 \
  $(which lerobot-train) \
  --policy.path=/home/xuewenya/code/lerobot/pretrain/smolvla_base \
  --policy.vlm_model_name=/home/models/lerobot/SmolVLM2-500M-Video-Instruct \
  --dataset.repo_id=/home/datasets/ours_dataset/cytoderm11_lerobot_v2 \
  --output_dir=/home/results/xuewenyao/smolvla/ \
  --policy.chunk_size=16 \
  --batch_size=64 \
  --steps=80000 \
  --save_freq=20000 \
  --log_freq=50 \
  --policy.push_to_hub=false \
  --ddp_find_unused_parameters=false \
  --wandb.enable=false \
  --rename_map='{"observation.images.exterior_image": "observation.images.camera1", "observation.images.wrist_image_right": "observation.images.camera2"}'
```

## 1.3 推理运行
### MacMini 本地推理
```bash
# 常用路径
/Users/cytoderm-02/.cache/huggingface/hub/models--HuggingFaceTB--SmolVLM2-500M-Video-Instruct
/Users/cytoderm-02/code/models/smolvla/080000/pretrained_model

# 推理
cd ~/code/lerobot
source .venv/bin/activate
PYTHONPATH=src python -m lerobot.serving.websocket_policy_server \
  --host=0.0.0.0 \
  --port=8011 \
  --policy.path=/Users/cytoderm-02/code/models/smolvla/080000/pretrained_model \
  --policy.device=mps \
  --policy.num_steps=6 \
  --policy.chunk_size=8 \
  --policy.n_action_steps=10 \
  --policy.use_cache=true \
  --policy.seed=42
```

### A800 云端推理
```bash
# 进入环境
docker exec -u 0 -it xwy_lerobot /bin/bash
source .venv/bin/activate
cd /home/xuewenya/code/lerobot
# 推理
PYTHONPATH=src python -m lerobot.serving.websocket_policy_server \
  --host=0.0.0.0 \
  --port=8011 \
  --policy.path=/Users/cytoderm-02/code/models/smolvla/080000/pretrained_model \
  --policy.device=mps \
  --policy.num_steps=6 \
  --policy.chunk_size=8 \
  --policy.n_action_steps=10 \
  --policy.use_cache=true \
  --policy.seed=42
```


# 2.Openpi
# 3.OpenVLA