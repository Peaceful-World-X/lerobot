# LeRobot Examples 示例代码介绍

本目录包含 LeRobot 框架的实用示例代码，涵盖从入门教程到复杂机器人部署的完整流程。

---

## 📂 目录结构

```bash
examples/
│
├── tutorial/                      # 🟢入门教程（新手首选）
│   ├── smolvla/                   # SmolVLA 轻量级 VLA 使用示例
│   │   └── using_smolvla_example.py
│   ├── act/                       # ACT 模型教程
│   ├── diffusion/                 # Diffusion Policy 教程
│   ├── pi0/                       # Pi0 VLA 模型教程
│   ├── rl/                        # 强化学习教程（SAC、TDMPC）
│   └── async-inf/                 # 异步推理教程
│
├── training/                      # 训练示例
│   ├── train_policy.py            # 标准策略训练流程
│   └── train_with_streaming.py    # 流式数据集训练（大规模数据）
│
├── dataset/                       # 数据集使用示例
│   ├── load_lerobot_dataset.py    # 加载 LeRobot 数据集
│   ├── use_dataset_image_transforms.py  # 图像增强和预处理
│   └── use_dataset_tools.py       # 数据集操作工具函数
│
├── lekiwi/                        # LeKiwi 机器人完整流程
│   ├── teleoperate.py             # 遥操控制 LeKiwi
│   ├── record.py                  # 数据采集
│   ├── replay.py                  # 数据回放验证
│   └── evaluate.py                # 策略评估
│
├── phone_to_so100/                # 手机遥操 SO-100 机械臂
│   ├── teleoperate.py             # 手机作为 Leader 控制 SO-100
│   ├── record.py                  # 采集手机-SO100 数据
│   ├── replay.py                  # 回放验证
│   └── evaluate.py                # 评估部署
│
├── so100_to_so100_EE/             # SO-100 到 SO-100 末端执行器映射
│
├── unitree_g1/                    # Unitree G1 人形机器人示例
│
├── rtc/                           # 实时控制（Real-Time Control）
│   ├── eval_dataset.py            # 使用数据集评估 RTC
│   └── eval_with_real_robot.py    # 真实机器人评估
│
├── port_datasets/                 # 数据集格式迁移工具
│
└── backward_compatibility/        # 向后兼容性示例
    └── replay.py                  # 旧版数据回放
```

---

## 🚀 快速开始

```bash
# 1. 新手入门：SmolVLA 使用示例
python examples/tutorial/smolvla/using_smolvla_example.py

# 2. 数据集加载和使用
python examples/dataset/load_lerobot_dataset.py

# 3. 训练自定义策略
python examples/training/train_policy.py

# 4. 完整机器人流程（以 LeKiwi 为例）
python examples/lekiwi/teleoperate.py   # 遥操
python examples/lekiwi/record.py        # 录制
python examples/lekiwi/replay.py        # 回放
python examples/lekiwi/evaluate.py      # 评估
```

---

## 🎯 使用场景

**学习框架基础**
- 第一次使用 → `tutorial/smolvla/using_smolvla_example.py`
- 数据集操作 → `dataset/load_lerobot_dataset.py`
- 训练流程 → `training/train_policy.py`

**特定模型教程**
- ACT 模型 → `tutorial/act/`
- Diffusion Policy → `tutorial/diffusion/`
- Pi0 VLA → `tutorial/pi0/`
- 强化学习 → `tutorial/rl/`

**机器人部署**
- LeKiwi 机器人 → `lekiwi/`（完整的遥操-录制-评估流程）
- 手机控制机械臂 → `phone_to_so100/`
- Unitree G1 人形 → `unitree_g1/`

**高级用法**
- 大规模数据训练 → `training/train_with_streaming.py`
- 异步推理优化 → `tutorial/async-inf/`
- 实时控制 → `rtc/eval_with_real_robot.py`

---

## 💡 示例分类

**按难度级别**
- 🟢 **入门级** - `tutorial/` 中的所有示例
- 🟡 **中级** - `training/`, `dataset/` 示例
- 🔴 **高级** - `rtc/`, `async-inf/`, 机器人特定示例

**按功能类型**
- **数据处理** - `dataset/`, `port_datasets/`
- **模型训练** - `training/`, `tutorial/` 中的训练脚本
- **机器人控制** - `lekiwi/`, `phone_to_so100/`, `unitree_g1/`
- **策略评估** - 各子目录中的 `evaluate.py` 文件

---

## 📋 常见工作流程

**1. 快速原型验证**
```bash
# 加载预训练模型 → 直接评估
python examples/tutorial/smolvla/using_smolvla_example.py
```

**2. 自定义数据训练**
```bash
# 遥操采集 → 训练 → 评估
python examples/lekiwi/record.py
python examples/training/train_policy.py
python examples/lekiwi/evaluate.py
```

**3. 数据集迁移**
```bash
# 转换旧格式数据集 → 训练新模型
python examples/port_datasets/[specific_script].py
python examples/training/train_policy.py
```

**4. 大规模训练**
```bash
# 使用流式加载处理大数据集
python examples/training/train_with_streaming.py
```

---

## 🛠️ 示例文件命名规范

- `teleoperate.py` - 遥操控制脚本
- `record.py` - 数据采集脚本
- `replay.py` - 数据回放验证
- `evaluate.py` - 策略评估脚本
- `train_*.py` - 训练相关脚本
- `eval_*.py` - 评估相关脚本（RTC 风格）

---
