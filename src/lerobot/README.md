# LeRobot 源码模块介绍

本目录包含 LeRobot 框架的核心源代码，涵盖策略模型、数据处理、机器人控制、传感器管理等完整机器人学习系统。

---

## 📂 目录结构

```bash
lerobot/
│
├── __init__.py                    # LeRobot 包初始化文件
├── __version__.py                 # 版本信息管理
│
├── async_inference/               # 🚀 异步推理模块（高性能部署）
│   ├── configs.py                 # 异步推理配置参数
│   ├── constants.py               # 异步推理常量定义
│   ├── helpers.py                 # 异步推理辅助函数
│   ├── policy_server.py           # 策略推理服务器（提供推理服务）
│   └── robot_client.py            # 机器人客户端（连接推理服务器）
│
├── cameras/                       # 📷 相机管理模块（多种相机支持）
│   ├── __init__.py                # 相机模块初始化
│   ├── camera.py                  # 相机基类定义
│   ├── configs.py                 # 相机配置管理
│   ├── utils.py                   # 相机工具函数
│   ├── opencv/                    # OpenCV 相机实现
│   ├── reachy2_camera/            # Reachy2 机器人专用相机
│   ├── realsense/                 # Intel RealSense 深度相机
│   └── zmq/                       # ZMQ 网络相机传输
│
├── configs/                       # ⚙️ 配置模块（全局配置管理）
│   ├── default.py                 # 默认配置参数
│   ├── eval.py                    # 评估配置
│   ├── parser.py                  # 配置解析器
│   ├── policies.py                # 策略配置定义
│   ├── train.py                   # 训练配置
│   └── types.py                   # 配置类型定义
│
├── data_processing/               # 🛠️ 数据处理模块（专用数据工具）
│   ├── __init__.py                # 数据处理初始化
│   └── sarm_annotations/          # SARM 数据集标注工具
│
├── datasets/                      # 💾 数据集模块（核心数据管理）
│   ├── aggregate.py               # 数据聚合工具
│   ├── backward_compatibility.py  # 向后兼容性支持
│   ├── card_template.md           # 数据集卡片模板
│   ├── compute_stats.py           # 数据统计计算
│   ├── dataset_tools.py           # 数据集操作工具
│   ├── factory.py                 # 数据集工厂类（创建数据集）
│   ├── image_writer.py            # 图像写入工具
│   ├── lerobot_dataset.py         # LeRobot 数据集核心实现
│   ├── online_buffer.py           # 在线缓冲区（实时数据）
│   ├── pipeline_features.py       # 数据管道特征定义
│   ├── sampler.py                 # 数据采样器
│   ├── streaming_dataset.py       # 流式数据集（大规模数据）
│   ├── transforms.py              # 数据变换和增强
│   ├── utils.py                   # 数据集工具函数
│   ├── video_utils.py             # 视频处理工具
│   ├── push_dataset_to_hub/       # 数据集上传到 HuggingFace Hub
│   └── v30/                       # 数据集版本 3.0 兼容
│
├── envs/                          # 🎮 环境模块（仿真环境集成）
│   ├── __init__.py                # 环境模块初始化
│   ├── configs.py                 # 环境配置
│   ├── factory.py                 # 环境工厂类
│   ├── libero.py                  # LIBERO 基准环境
│   ├── metaworld.py               # Meta-World 多任务环境
│   ├── metaworld_config.json      # Meta-World 配置文件
│   └── utils.py                   # 环境工具函数
│
├── model/                         # 🤖 模型模块（运动学和模型）
│   └── kinematics.py              # 机器人运动学计算
│
├── motors/                        # ⚙️ 电机模块（硬件驱动）
│   ├── __init__.py                # 电机模块初始化
│   ├── calibration_gui.py         # 电机校准图形界面
│   ├── encoding_utils.py          # 编码器工具
│   ├── motors_bus.py              # 电机总线管理（多电机通信）
│   ├── damiao/                    # 达妙电机驱动
│   ├── dynamixel/                 # Dynamixel 舵机驱动
│   └── feetech/                   # 飞特舵机驱动
│
├── optim/                         # 📊 优化器模块（训练优化）
│   ├── __init__.py                # 优化模块初始化
│   ├── factory.py                 # 优化器工厂类
│   ├── optimizers.py              # 优化器实现（Adam、SGD 等）
│   └── schedulers.py              # 学习率调度器
│
├── policies/                      # 🧠 策略模块（核心算法实现）
│   ├── __init__.py                # 策略模块初始化
│   ├── factory.py                 # 策略工厂类（创建策略实例）
│   ├── pretrained.py              # 预训练模型加载
│   ├── utils.py                   # 策略工具函数
│   │
│   ├── act/                       # ACT（Action Chunking Transformer）
│   │   ├── configuration_act.py   # ACT 配置
│   │   ├── modeling_act.py        # ACT 模型实现
│   │   ├── processor_act.py       # ACT 数据处理器
│   │   └── README.md              # ACT 说明文档
│   │
│   ├── diffusion/                 # Diffusion Policy（扩散策略）
│   │   ├── configuration_diffusion.py  # Diffusion 配置
│   │   ├── modeling_diffusion.py  # Diffusion 模型实现
│   │   ├── processor_diffusion.py # Diffusion 数据处理器
│   │   └── README.md              # Diffusion 说明文档
│   │
│   ├── pi0/                       # Pi0 VLA（视觉-语言-动作模型）
│   │   ├── __init__.py            # Pi0 初始化
│   │   ├── configuration_pi0.py   # Pi0 配置
│   │   ├── modeling_pi0.py        # Pi0 模型实现
│   │   ├── processor_pi0.py       # Pi0 数据处理器
│   │   └── README.md              # Pi0 说明文档
│   │
│   ├── pi05/                      # Pi0.5 VLA 改进版
│   ├── pi0_fast/                  # Pi0 Fast 加速版本
│   │
│   ├── sac/                       # SAC（Soft Actor-Critic）强化学习
│   │   ├── configuration_sac.py   # SAC 配置
│   │   ├── modeling_sac.py        # SAC 模型实现
│   │   ├── processor_sac.py       # SAC 数据处理器
│   │   └── reward_model/          # 奖励模型定义
│   │
│   ├── tdmpc/                     # TD-MPC（时序差分模型预测控制）
│   │   ├── configuration_tdmpc.py # TD-MPC 配置
│   │   ├── modeling_tdmpc.py      # TD-MPC 模型实现
│   │   ├── processor_tdmpc.py     # TD-MPC 数据处理器
│   │   └── README.md              # TD-MPC 说明文档
│   │
│   ├── smolvla/                   # SmolVLA 轻量级 VLA
│   ├── groot/                     # Groot 策略
│   ├── rtc/                       # RTC（实时控制）策略
│   ├── sarm/                      # SARM 策略
│   ├── vqbet/                     # VQ-BeT 策略
│   ├── wall_x/                    # Wall-X 策略
│   └── xvla/                      # XVLA 策略
│
├── processor/                     # 🔄 处理器模块（数据预处理流水线）
│   ├── __init__.py                # 处理器初始化
│   ├── batch_processor.py         # 批处理器
│   ├── converters.py              # 数据格式转换器
│   ├── core.py                    # 处理器核心基类
│   ├── delta_action_processor.py  # 增量动作处理器
│   ├── device_processor.py        # 设备数据处理器
│   ├── env_processor.py           # 环境数据处理器
│   ├── factory.py                 # 处理器工厂类
│   ├── gym_action_processor.py    # Gym 动作空间处理器
│   ├── hil_processor.py           # HIL（硬件在环）处理器
│   ├── migrate_policy_normalization.py  # 策略归一化迁移工具
│   ├── normalize_processor.py     # 归一化处理器
│   ├── observation_processor.py   # 观测数据处理器
│   ├── pipeline.py                # 处理器流水线
│   ├── policy_robot_bridge.py     # 策略-机器人通信桥接
│   ├── rename_processor.py        # 数据重命名处理器
│   └── tokenizer_processor.py     # 分词器处理器（VLA 用）
│
├── rl/                            # 🎯 强化学习模块（在线学习）
│   ├── actor.py                   # RL Actor（策略交互）
│   ├── buffer.py                  # 经验回放缓冲区
│   ├── crop_dataset_roi.py        # 数据集 ROI 裁剪
│   ├── eval_policy.py             # 策略评估工具
│   ├── gym_manipulator.py         # Gym 机械臂环境
│   ├── joint_observations_processor.py  # 关节观测处理器
│   ├── learner.py                 # RL Learner（学习更新）
│   ├── learner_service.py         # Learner 服务化接口
│   ├── process.py                 # RL 进程管理
│   ├── queue.py                   # 数据队列管理
│   └── wandb_utils.py             # Weights & Biases 日志工具
│
├── robots/                        # 🦾 机器人模块（硬件抽象层）
│   ├── __init__.py                # 机器人模块初始化
│   ├── config.py                  # 机器人配置
│   ├── robot.py                   # 机器人基类定义
│   ├── utils.py                   # 机器人工具函数
│   ├── bi_openarm_follower/       # 双臂 OpenArm 从臂
│   ├── bi_so_follower/            # 双臂 SO-100 从臂
│   ├── earthrover_mini_plus/      # EarthRover 移动机器人
│   ├── hope_jr/                   # Hope-JR 机器人
│   ├── koch_follower/             # Koch 从臂
│   ├── lekiwi/                    # LeKiwi 移动平台
│   ├── omx_follower/              # OMX 从臂
│   ├── openarm_follower/          # OpenArm 从臂
│   ├── reachy2/                   # Reachy2 人形机器人
│   ├── so_follower/               # SO-100 从臂
│   └── unitree_g1/                # Unitree G1 人形机器人
│
├── scripts/                       # 📜 脚本模块（命令行工具）
│   ├── lerobot_calibrate.py       # 机器人校准脚本
│   ├── lerobot_dataset_viz.py     # 数据集可视化工具
│   ├── lerobot_edit_dataset.py    # 数据集编辑工具
│   ├── lerobot_eval.py            # 策略评估脚本
│   ├── lerobot_find_cameras.py    # 相机设备查找
│   ├── lerobot_find_joint_limits.py  # 关节限位查找
│   ├── lerobot_find_port.py       # 串口设备查找
│   ├── lerobot_imgtransform_viz.py   # 图像变换可视化
│   ├── lerobot_info.py            # LeRobot 信息查看
│   ├── lerobot_record.py          # 数据采集脚本
│   ├── lerobot_replay.py          # 数据回放脚本
│   ├── lerobot_setup_can.py       # CAN 总线配置
│   ├── lerobot_setup_motors.py    # 电机初始化配置
│   ├── lerobot_teleoperate.py     # 遥操控制脚本
│   ├── lerobot_train.py           # 训练脚本
│   └── lerobot_train_tokenizer.py # 分词器训练脚本
│
├── teleoperators/                 # 🎮 遥操器模块（多输入设备）
│   ├── __init__.py                # 遥操器初始化
│   ├── config.py                  # 遥操器配置
│   ├── teleoperator.py            # 遥操器基类
│   ├── utils.py                   # 遥操器工具函数
│   ├── bi_openarm_leader/         # 双臂 OpenArm 主臂
│   ├── bi_so_leader/              # 双臂 SO-100 主臂
│   ├── gamepad/                   # 游戏手柄控制
│   ├── homunculus/                # Homunculus 远程控制
│   ├── keyboard/                  # 键盘控制
│   ├── koch_leader/               # Koch 主臂
│   ├── omx_leader/                # OMX 主臂
│   ├── openarm_leader/            # OpenArm 主臂
│   ├── phone/                     # 手机控制
│   ├── reachy2_teleoperator/      # Reachy2 遥操
│   ├── so_leader/                 # SO-100 主臂
│   └── unitree_g1/                # Unitree G1 遥操
│
├── templates/                     # 📋 模板模块（文档模板）
│   └── lerobot_modelcard_template.md  # 模型卡片 Markdown 模板
│
├── transport/                     # 🚚 传输模块（网络通信）
│   ├── services.proto             # gRPC 服务定义（Protocol Buffers）
│   ├── services_pb2.py            # gRPC 服务代码（自动生成）
│   ├── services_pb2_grpc.py       # gRPC 服务代码（自动生成）
│   └── utils.py                   # 传输工具函数
│
└── utils/                         # 🔧 工具模块（通用工具函数）
    ├── constants.py               # 全局常量定义
    ├── control_utils.py           # 控制工具函数
    ├── decorators.py              # 装饰器工具
    ├── errors.py                  # 错误和异常定义
    ├── hub.py                     # HuggingFace Hub 交互
    ├── import_utils.py            # 导入工具（依赖检查）
    ├── io_utils.py                # 输入输出工具
    ├── logging_utils.py           # 日志工具
    ├── rabc.py                    # RABC（可能是权限控制）
    ├── random_utils.py            # 随机数工具
    ├── robot_utils.py             # 机器人通用工具
    ├── rotation.py                # 旋转矩阵和四元数转换
    ├── train_utils.py             # 训练工具函数
    ├── transition.py              # 状态转移数据结构
    ├── utils.py                   # 通用工具函数
    └── visualization_utils.py     # 可视化工具
```

---

## 🎯 核心模块说明

### 1️⃣ 策略模块 (policies/)
LeRobot 支持多种主流机器人学习算法：
- **ACT**: Action Chunking Transformer，基于 Transformer 的动作序列预测
- **Diffusion Policy**: 基于扩散模型的策略学习
- **Pi0/Pi0.5/Pi0 Fast**: 多模态视觉-语言-动作（VLA）模型系列
- **SAC**: 强化学习 Soft Actor-Critic 算法
- **TD-MPC**: 时序差分模型预测控制
- **SmolVLA**: 轻量级 VLA 模型，适合边缘设备部署

### 2️⃣ 数据集模块 (datasets/)
提供完整的数据管理流程：
- 数据采集、存储、加载、变换
- 支持流式数据集（大规模数据）
- 自动计算归一化统计
- HuggingFace Hub 集成

### 3️⃣ 机器人模块 (robots/ & teleoperators/)
硬件抽象层，支持多种机器人平台：
- 单臂/双臂机械臂（SO-100、OpenArm、Koch）
- 人形机器人（Reachy2、Unitree G1）
- 移动机器人（LeKiwi、EarthRover）
- 多种遥操设备（主臂、手柄、手机、键盘）

### 4️⃣ 处理器模块 (processor/)
数据预处理流水线，实现策略与机器人之间的数据转换：
- 观测数据标准化
- 动作空间映射
- 设备数据格式转换
- 分词器（VLA 模型用）

### 5️⃣ 异步推理模块 (async_inference/)
高性能部署方案，实现策略服务器和机器人客户端分离：
- 策略推理服务化
- 支持多机器人并发控制
- 降低机器人端计算负担

### 6️⃣ 强化学习模块 (rl/)
在线学习和环境交互：
- Actor-Learner 架构
- 经验回放缓冲区
- 多进程并行训练

---

## 🚀 快速导航

| 功能需求 | 相关模块 |
|---------|---------|
| 训练新策略 | `policies/`, `configs/train.py`, `scripts/lerobot_train.py` |
| 数据采集 | `scripts/lerobot_record.py`, `datasets/`, `cameras/` |
| 策略评估 | `scripts/lerobot_eval.py`, `configs/eval.py` |
| 添加新机器人 | `robots/`, `teleoperators/`, `motors/` |
| 数据处理 | `datasets/transforms.py`, `processor/` |
| 高性能部署 | `async_inference/` |
| 强化学习 | `rl/`, `policies/sac/`, `policies/tdmpc/` |
| 相机配置 | `cameras/`, `scripts/lerobot_find_cameras.py` |

---

## 📖 学习路径建议

### 入门阶段
1. **了解数据流**: `datasets/lerobot_dataset.py` → 理解数据格式
2. **运行简单策略**: `policies/act/` 或 `policies/diffusion/` → 理解策略结构
3. **数据采集**: `scripts/lerobot_record.py` → 学习数据采集流程

### 进阶阶段
4. **处理器流水线**: `processor/pipeline.py` → 掌握数据预处理
5. **训练流程**: `scripts/lerobot_train.py` → 完整训练过程
6. **添加新硬件**: `robots/`, `motors/` → 硬件抽象层

### 高级阶段
7. **VLA 模型**: `policies/pi0/` → 多模态模型架构
8. **强化学习**: `rl/` → 在线学习系统
9. **异步部署**: `async_inference/` → 生产环境部署

---

## 💡 代码风格说明

LeRobot 遵循以下设计模式：
- **工厂模式**: 各模块提供 `factory.py` 用于动态创建实例
- **处理器模式**: 数据转换采用处理器链式调用
- **配置驱动**: 使用 Hydra 配置系统，所有参数可配置
- **模块化设计**: 各模块职责单一，易于扩展

---

## 🔗 相关资源

- **示例代码**: 参考 `/examples/` 目录
- **文档**: 参考 `/docs/` 目录
- **HuggingFace Hub**: https://huggingface.co/lerobot

---

**祝学习愉快！** 🚀
