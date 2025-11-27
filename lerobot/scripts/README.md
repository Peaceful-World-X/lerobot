# LeRobot Scripts 脚本使用指南

本目录包含了 LeRobot 框架的核心脚本工具，用于机器人操控、数据录制、模型训练、评估等完整的机器人学习工作流程。

## 📋 脚本功能总览

| 脚本名称 | 主要功能 | 使用场景 |
|---------|----------|----------|
| `lerobot_calibrate.py` | 设备校准 | 机器人或遥操器初始设置 |
| `lerobot_dataset_viz.py` | 数据集可视化 | 数据验证和分析 |
| `lerobot_edit_dataset.py` | 数据集编辑 | 数据清理和修正 |
| `lerobot_eval.py` | 策略评估 | 模型性能测试 |
| `lerobot_find_cameras.py` | 相机设备发现 | 硬件配置 |
| `lerobot_find_joint_limits.py` | 关节限位查找 | 机器人安全设置 |
| `lerobot_find_port.py` | 串口设备发现 | 硬件连接 |
| `lerobot_imgtransform_viz.py` | 图像变换可视化 | 数据预处理验证 |
| `lerobot_info.py` | 系统信息 | 环境检查 |
| `lerobot_record.py` | 数据录制 | 数据收集 |
| `lerobot_replay.py` | 动作重放 | 数据验证 |
| `lerobot_setup_motors.py` | 电机设置 | 硬件初始化 |
| `lerobot_teleoperate.py` | 远程操控 | 实时控制 |
| `lerobot_train.py` | 模型训练 | 策略学习 |

---

## 🔧 硬件配置和检测脚本

### `lerobot_info.py` - 系统信息查看
**功能**: 显示系统配置和 LeRobot 环境信息
**用法**:
```bash
python -m lerobot.scripts.lerobot_info
```
**适用场景**:
- 环境配置检查
- 问题排查
- 系统兼容性验证

---

### `lerobot_find_cameras.py` - 相机设备发现
**功能**: 自动检测系统中可用的相机设备
**用法**:
```bash
python -m lerobot.scripts.lerobot_find_cameras
```
**适用场景**:
- 配置机器人相机
- 验证相机连接
- 多相机系统设置

---

### `lerobot_find_port.py` - 串口设备发现
**功能**: 查找可用的 USB 串口设备
**用法**:
```bash
python -m lerobot.scripts.lerobot_find_port
```
**适用场景**:
- 查找机器人控制器端口
- 配置电机总线连接
- 硬件连接验证

---

### `lerobot_find_joint_limits.py` - 关节限位查找
**功能**: 自动检测机器人关节的运动极限
**用法**:
```bash
python -m lerobot.scripts.lerobot_find_joint_limits \
    --robot.type=cytobot_r6arm_single \
    --robot.arm_ip=127.0.0.1
```
**适用场景**:
- 机器人安全设置
- 运动范围标定
- 新机器人配置

---

### `lerobot_calibrate.py` - 设备校准
**功能**: 校准机器人或遥操器设备
**用法**:
```bash
# 校准遥操器
python -m lerobot.scripts.lerobot_calibrate \
    --teleop.type=so100_leader \
    --teleop.port=/dev/ttyUSB0 \
    --teleop.id=blue

# 校准机器人
python -m lerobot.scripts.lerobot_calibrate \
    --robot.type=cytobot_r6arm_single \
    --robot.arm_ip=127.0.0.1
```
**适用场景**:
- 设备初始设置
- 定期维护校准
- 精度调整

---

### `lerobot_setup_motors.py` - 电机设置
**功能**: 初始化和配置机器人电机系统
**用法**:
```bash
python -m lerobot.scripts.lerobot_setup_motors \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyUSB0
```
**适用场景**:
- 新机器人首次配置
- 电机参数设置
- 硬件故障恢复

---

## 🎮 机器人操控脚本

### `lerobot_teleoperate.py` - 远程操控
**功能**: 通过遥操器实时控制机器人
**用法**:
```bash
# Cytobot R6 + LeapMotion2
python -m lerobot.scripts.lerobot_teleoperate \
    --robot.type=cytobot_r6arm_single \
    --robot.arm_ip=127.0.0.1 \
    --teleop.type=leapmotion2

# SO100 机械臂 + 主从控制
python -m lerobot.scripts.lerobot_teleoperate \
    --robot.type=so100_follower \
    --robot.port=/dev/ttyUSB0 \
    --teleop.type=so100_leader \
    --teleop.port=/dev/ttyUSB1
```
**控制方式**:
- 手势控制 (LeapMotion2)
- 主从机械臂控制
- 键盘控制
- 游戏手柄控制

**适用场景**:
- 数据录制前的测试
- 实时机器人操控
- 演示和调试

---

## 📊 数据管理脚本

### `lerobot_record.py` - 数据录制
**功能**: 录制机器人演示数据用于训练
**用法**:
```bash
# 基础录制
python -m lerobot.scripts.lerobot_record \
    --robot.type=cytobot_r6arm_single \
    --robot.arm_ip=127.0.0.1 \
    --teleop.type=leapmotion2 \
    --dataset.repo_id=your_username/dataset_name \
    --dataset.single_task="pick_and_place" \
    --dataset.num_episodes=50

# 带相机录制
python -m lerobot.scripts.lerobot_record \
    --robot.type=so100_follower \
    --robot.cameras="{front: {type: opencv, index_or_path: 0, width: 640, height: 480, fps: 30}}" \
    --dataset.repo_id=your_username/dataset_name \
    --display_data=true
```

**录制模式**:
- **遥操录制**: 通过遥操器控制录制
- **策略录制**: 使用已训练策略自动录制
- **混合录制**: 结合遥操和策略录制

**控制键**:
- `Enter`: 开始/停止录制
- `Space`: 暂停/继续
- `Q`: 退出程序

**适用场景**:
- 收集训练数据
- 创建演示数据集
- 行为克隆数据收集

---

### `lerobot_replay.py` - 动作重放
**功能**: 在机器人上重放已录制的动作序列
**用法**:
```bash
python -m lerobot.scripts.lerobot_replay \
    --robot.type=cytobot_r6arm_single \
    --robot.arm_ip=127.0.0.1 \
    --dataset.repo_id=your_username/dataset_name \
    --episode_index=0
```
**适用场景**:
- 验证录制数据质量
- 测试数据可重现性
- 动作序列调试

---

### `lerobot_dataset_viz.py` - 数据集可视化
**功能**: 可视化数据集中的所有帧数据
**用法**:
```bash
# 可视化本地数据集
python -m lerobot.scripts.lerobot_dataset_viz \
    --dataset.repo_id=your_username/dataset_name

# 可视化 Hub 数据集
python -m lerobot.scripts.lerobot_dataset_viz \
    --dataset.repo_id=lerobot/pusht \
    --episode_index=0

# 指定显示模式
python -m lerobot.scripts.lerobot_dataset_viz \
    --dataset.repo_id=your_dataset \
    --display_data=true \
    --plot_fps=30
```

**显示内容**:
- 图像序列播放
- 关节角度曲线
- 动作轨迹图
- 统计信息面板

**适用场景**:
- 数据质量检查
- 数据集分析
- 问题诊断
- 数据展示

---

### `lerobot_edit_dataset.py` - 数据集编辑
**功能**: 编辑和修正数据集内容
**用法**:
```bash
python -m lerobot.scripts.lerobot_edit_dataset \
    --dataset.repo_id=your_username/dataset_name \
    --episode_index=5
```

**编辑功能**:
- 删除错误的 episode
- 修正标注信息
- 裁剪动作序列
- 合并数据集

**适用场景**:
- 数据清理
- 错误修正
- 数据集优化
- 质量控制

---

### `lerobot_imgtransform_viz.py` - 图像变换可视化
**功能**: 可视化图像预处理变换效果
**用法**:
```bash
python -m lerobot.scripts.lerobot_imgtransform_viz \
    --dataset.repo_id=your_username/dataset_name \
    --config.training.image_transforms.brightness=0.2
```
**适用场景**:
- 数据增强验证
- 预处理参数调优
- 变换效果确认

---

## 🧠 模型训练和评估脚本

### `lerobot_train.py` - 模型训练
**功能**: 训练机器人策略模型
**用法**:
```bash
# ACT 策略训练
python -m lerobot.scripts.lerobot_train \
    --config.policy.type=act \
    --config.dataset.repo_id=your_username/dataset_name \
    --config.training.num_epochs=1000 \
    --config.training.batch_size=32

# Diffusion 策略训练
python -m lerobot.scripts.lerobot_train \
    --config.policy.type=diffusion \
    --config.dataset.repo_id=your_username/dataset_name \
    --config.training.lr=1e-4

# Pi0 策略训练
python -m lerobot.scripts.lerobot_train \
    --config.policy.type=pi0 \
    --config.dataset.repo_id=your_username/dataset_name \
    --config.training.offline_steps=100000
```

**支持的策略**:
- **ACT**: Action Chunking Transformer
- **Diffusion**: 扩散策略模型
- **Pi0**: 预训练基础策略
- **GROOT**: 通用机器人策略
- **VQ-BeT**: 向量量化行为变换器
- **SAC**: Soft Actor-Critic (强化学习)

**训练配置**:
- 学习率调度
- 批次大小优化
- 数据增强
- 模型检查点
- 分布式训练

**适用场景**:
- 行为克隆训练
- 策略优化
- 模型微调
- 实验研究

---

### `lerobot_eval.py` - 策略评估
**功能**: 评估训练好的策略模型性能
**用法**:
```bash
# 评估 Hub 模型
python -m lerobot.scripts.lerobot_eval \
    --policy.path=lerobot/diffusion_pusht \
    --env.type=pusht \
    --eval.n_episodes=10 \
    --policy.device=cuda

# 评估本地模型
python -m lerobot.scripts.lerobot_eval \
    --policy.path=./checkpoints/act_model \
    --env.type=cytobot_r6arm_single \
    --eval.batch_size=1 \
    --eval.n_episodes=50

# 实机评估
python -m lerobot.scripts.lerobot_eval \
    --policy.path=your_model_path \
    --robot.type=cytobot_r6arm_single \
    --robot.arm_ip=127.0.0.1 \
    --eval.n_episodes=5
```

**评估指标**:
- 成功率 (Success Rate)
- 平均奖励 (Average Reward)
- 完成时间 (Completion Time)
- 轨迹误差 (Trajectory Error)

**评估环境**:
- 仿真环境评估
- 实机环境评估
- 批量评估

**适用场景**:
- 模型性能测试
- 策略对比分析
- 部署前验证
- 基准测试

---

## 🚀 使用工作流程

### 1. 环境准备
```bash
# 检查系统信息
python -m lerobot.scripts.lerobot_info

# 查找设备
python -m lerobot.scripts.lerobot_find_cameras
python -m lerobot.scripts.lerobot_find_port

# 设备校准
python -m lerobot.scripts.lerobot_calibrate --robot.type=your_robot
```

### 2. 数据收集
```bash
# 测试遥操控制
python -m lerobot.scripts.lerobot_teleoperate --robot.type=your_robot

# 录制演示数据
python -m lerobot.scripts.lerobot_record --dataset.repo_id=your_dataset

# 验证数据质量
python -m lerobot.scripts.lerobot_dataset_viz --dataset.repo_id=your_dataset
```

### 3. 模型训练
```bash
# 训练策略模型
python -m lerobot.scripts.lerobot_train --config.policy.type=act

# 可视化训练效果
python -m lerobot.scripts.lerobot_imgtransform_viz --dataset.repo_id=your_dataset
```

### 4. 评估部署
```bash
# 评估模型性能
python -m lerobot.scripts.lerobot_eval --policy.path=your_model

# 实机验证
python -m lerobot.scripts.lerobot_replay --dataset.repo_id=your_dataset
```

---

## 📝 配置说明

所有脚本都使用统一的配置系统，支持命令行参数覆盖默认配置：

### 机器人配置
```bash
--robot.type=cytobot_r6arm_single    # 机器人类型
--robot.arm_ip=127.0.0.1             # 机器人IP地址
--robot.port=/dev/ttyUSB0            # 串口地址
```

### 遥操器配置
```bash
--teleop.type=leapmotion2            # 遥操器类型
--teleop.port=/dev/ttyUSB1           # 遥操器端口
```

### 数据集配置
```bash
--dataset.repo_id=user/dataset       # 数据集ID
--dataset.single_task="task_name"    # 任务名称
--dataset.num_episodes=50            # episode数量
--dataset.fps=30                     # 帧率
```

### 训练配置
```bash
--config.policy.type=act             # 策略类型
--config.training.batch_size=32      # 批次大小
--config.training.lr=1e-4            # 学习率
--config.training.num_epochs=1000    # 训练轮数
```

---