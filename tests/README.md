# LeRobot Tests 测试目录介绍

本目录包含 LeRobot 框架的自动化测试套件，用于验证代码质量、功能正确性和硬件兼容性。

## 📂 目录结构

```bash
tests/
├── conftest.py                    # pytest 全局配置，定义 fixtures 和测试钩子
├── utils.py                       # 测试辅助函数（设备检测、环境标记等）
├── test_available.py              # 验证环境、策略、任务可用性（新手首选）
├── test_control_robot.py          # 机器人控制流程集成测试
├── test_cli_peft.py               # PEFT 参数高效微调命令行测试
│
├── policies/                      # 策略模型测试
│   ├── test_policies.py           # 通用策略接口测试
│   ├── smolvla/                   # SmolVLA 轻量级 VLA 模型测试
│   ├── groot/                     # GR00T NVIDIA 人形机器人策略测试
│   ├── pi0_pi05/                  # Pi0/Pi0.5 Physical Intelligence VLA 测试
│   ├── xvla/                      # XVLA 跨模态 VLA 测试
│   ├── rtc/                       # RTC 实时控制策略测试
│   ├── test_sac_policy.py         # SAC+RAD 强化学习测试
│   └── test_sarm_*.py             # SARM 奖励加权策略测试
│
├── datasets/                      # 数据集测试
│   ├── test_datasets.py           # LeRobotDataset 核心功能测试
│   ├── test_compute_stats.py      # 数据归一化统计量计算
│   ├── test_image_writer.py       # 多线程图像保存性能测试
│   ├── test_streaming.py          # 大规模数据集流式访问
│   ├── test_sampler.py            # Episode-aware 数据采样器
│   ├── test_image_transforms.py   # 数据增强管道测试
│   ├── test_online_buffer.py      # 在线学习数据缓冲
│   └── test_dataset_tools.py      # 数据集操作工具函数
│
├── robots/                        # 机器人硬件测试（需要实际硬件）
│   ├── test_so100_follower.py     # SO-100/101 Stanford 开源机械臂
│   └── test_reachy2.py            # Reachy2 Pollen Robotics 人形机器人
│
├── cameras/                       # 相机接口测试（OpenCV、RealSense、ZMQ）
├── teleoperators/                 # 遥操设备测试（Leader 臂、手柄、键盘）
├── processor/                     # 数据处理器测试（预处理、后处理、归一化）
├── training/                      # 端到端训练流程测试
├── envs/                          # 仿真环境测试（LIBERO、MetaWorld、Aloha）
├── async_inference/               # 异步推理管道和批处理优化
├── optim/                         # 优化器和学习率调度器测试
├── transport/                     # 数据传输协议和序列化测试
│
├── fixtures/                      # 测试辅助工具
│   ├── dataset_factories.py       # 测试数据集生成工厂
│   ├── files.py                   # 临时文件和目录管理
│   ├── hub.py                     # Hugging Face Hub 模拟
│   └── optimizers.py              # 优化器配置 fixtures
│
├── mocks/                         # Mock 对象（模拟外部依赖）
└── artifacts/                     # 测试资源（小规模数据集、配置文件）
```

---

## 📋 测试标记

- `@require_env` - 需要特定仿真环境（跳过没有安装环境的测试）
- `@require_robot` - 需要真实机器人硬件
- `@pytest.mark.slow` - 慢速测试（可用 `-m "not slow"` 跳过）
- `@pytest.mark.gpu` - 需要 GPU

---

## 🔍 使用场景

**学习框架使用方法**
- 数据集加载 → `tests/datasets/test_datasets.py`
- 模型训练 → `tests/training/`
- 优化器配置 → `tests/optim/`

**硬件调试**
- SO-100 连接失败 → `pytest tests/robots/test_so100_follower.py -v`
- 相机无法识别 → `pytest tests/cameras/ -v`

**代码验证**
- 修改了处理器 → `pytest tests/processor/ -v`
- 修改了数据集工具 → `pytest tests/datasets/ -v`

---
