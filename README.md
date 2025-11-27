# 1.项目部署

# 2.项目目录

```
lerobot/
├── .gitignore
├── README.md
├── cytobot/                    # Cytobot R6 机械臂
│   ├── cyto_people_control.py    # 人体控制接口
│   ├── cyto_policies_control.py  # 策略控制接口
│   ├── dep/                      # Cytobot 依赖管理
│   ├── policies/                 # Cytobot 专用策略
│   ├── robots/                   # Cytobot 机器人接口
│   ├── teleoperators/            # Cytobot 远程操作
│   └── utils/                    # Cytobot 工具函数
└── lerobot/                    # LeRobot 核心库
    ├── README.md
    ├── __init__.py
    ├── __version__.py
    ├── async_inference/            # 异步推理模块
    ├── cameras/                    # 相机模块，相机设备接口和图像处理
    ├── configs/                    # 配置模块，各种配置文件
    ├── datasets/                   # 数据集处理模块
    │   ├── aggregate.py            # 数据聚合
    │   ├── backward_compatibility.py  # 向后兼容性
    │   ├── card_template.md       # 数据集卡片模板
    │   ├── compute_stats.py       # 统计计算
    │   ├── dataset_tools.py       # 数据集工具
    │   ├── factory.py             # 数据集工厂
    │   ├── image_writer.py        # 图像写入器
    │   ├── lerobot_dataset.py     # LeRobot 数据集主要类
    │   ├── online_buffer.py       # 在线数据缓冲
    │   ├── pipeline_features.py   # 管道特征处理
    │   ├── push_dataset_to_hub/   # 数据集上传到 Hugging Face Hub
    │   ├── sampler.py             # 数据采样器
    │   ├── streaming_dataset.py   # 流式数据集处理
    │   ├── transforms.py          # 数据转换
    │   ├── utils.py               # 数据集工具函数
    │   ├── v30/                   # 版本 3.0 相关
    │   └── video_utils.py         # 视频处理工具
    ├── dep/                       # 依赖管理
    ├── envs/                      # 环境模块，模拟和真实环境接口
    ├── examples/                  # 示例代码目录
    │   ├── backward_compatibility # 向后兼容性示例
    │   ├── dataset/               # 数据集使用示例
    │   ├── lekiwi/                # LeKiwi 机器人示例
    │   ├── phone_to_so100/        # 手机控制 SO100 示例
    │   ├── port_datasets/         # 数据集迁移示例
    │   ├── rtc/                   # 实时控制示例
    │   ├── so100_to_so100_EE/     # SO100 到 SO100 末端执行器示例
    │   ├── training/              # 训练示例
    │   └── tutorial/              # 教程示例
    ├── model/                     # 模型模块，基础模型定义
    ├── motors/                    # 电机模块，电机控制接口
    ├── optim/                     # 优化模块，优化算法
    ├── policies/                  # 策略模块，包含各种机器学习策略实现
    │   ├── __init__.py           # 策略包初始化
    │   ├── act/                  # Action Chunking Transformer 策略
    │   ├── diffusion/            # 扩散模型策略
    │   ├── factory.py            # 策略工厂类
    │   ├── groot/                # Groot 策略模型
    │   ├── pi0/                  # Pi0 策略模型
    │   ├── pi05/                 # Pi0.5 策略模型
    │   ├── pretrained.py         # 预训练模型处理
    │   ├── rtc/                  # Real-Time Control 策略
    │   ├── sac/                  # Soft Actor-Critic 策略
    │   ├── smolvla/              # Small Vision-Language-Action 模型
    │   ├── tdmpc/                # Temporal Difference Model Predictive Control
    │   ├── utils.py              # 策略工具函数
    │   └── vqbet/                # Vector Quantized Behavior Transformer
    ├── processor/                # 处理器模块，数据预处理和后处理
    ├── rl/                       # 强化学习模块，强化学习相关功能
    ├── robots/                   # 机器人硬件接口模块
    │   ├── __init__.py           # 机器人包初始化
    │   ├── bi_so100_follower/    # 双臂 SO100 跟随者机器人
    │   ├── config.py             # 机器人配置
    │   ├── hope_jr/              # HopeJR 人形机器人臂和手
    │   ├── koch_follower/        # Koch 跟随者机器人
    │   ├── lekiwi/               # LeKiwi 移动机器人
    │   ├── reachy2/              # Reachy2 机器人
    │   ├── robot.py              # 机器人基础类
    │   ├── so100_follower/       # SO100 跟随者机器人
    │   ├── so101_follower/       # SO101 跟随者机器人
    │   └── utils.py              # 机器人工具函数
    ├── scripts/                  # 脚本模块，实用脚本
    ├── teleoperators/            # 远程操作模块，远程操控功能
    ├── templates/                # 模板模块，代码模板
    ├── tests/                    # 🧪 测试代码目录
    │   ├── __init__.py           # 测试包初始化
    │   ├── conftest.py           # pytest 配置文件
    │   ├── test_available.py     # 可用性测试
    │   ├── test_control_robot.py # 机器人控制测试
    │   ├── utils.py              # 测试工具
    │   ├── artifacts/            # 测试产物
    │   ├── async_inference/      # 异步推理测试
    │   ├── cameras/              # 相机模块测试
    │   ├── configs/              # 配置测试
    │   ├── datasets/             # 数据集测试
    │   ├── envs/                 # 环境测试
    │   ├── fixtures/             # 测试夹具
    │   ├── mocks/                # 模拟对象
    │   ├── motors/               # 电机测试
    │   ├── optim/                # 优化器测试
    │   ├── plugins/              # 测试插件
    │   ├── policies/             # 策略测试
    │   ├── processor/            # 处理器测试
    │   ├── rl/                   # 强化学习测试
    │   ├── robots/               # 机器人测试
    │   ├── teleoperators/        # 远程操作测试
    │   ├── training/             # 训练测试
    │   ├── transport/            # 传输测试
    │   ├── utils/                # 工具测试
    │   └── video/                # 视频相关基准测试
    ├── transport/                # 传输模块，数据传输和通信
    └── utils/                    # 工具模块，通用工具函数
```

# 3.项目使用