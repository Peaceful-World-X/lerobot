## 资料链接
1. https://huggingface.co/docs/lerobot/index
2. https://hugging-face.cn/docs/lerobot
3. https://zread.ai/huggingface/lerobot
4. https://deepwiki.com/huggingface/lerobot

## 重要类
1. [policy](src/lerobot/configs/policies.py): 策略机配置
2. [train](src/lerobot/configs/train.py): 模型训练配置

## 0. 命令行工具 =======================================================================================================================

LeRobot 提供了 17 个便捷的 CLI 命令，用于数据采集、模型训练、评估和机器人控制等任务。
```toml
[project.scripts]
# ==================== 硬件配置和查找 ====================
lerobot-calibrate              = "lerobot.scripts.lerobot_calibrate:main"              # 机器人标定和参数配置
lerobot-find-cameras           = "lerobot.scripts.lerobot_find_cameras:main"           # 检测并列出连接的相机设备
lerobot-find-port              = "lerobot.scripts.lerobot_find_port:main"              # 查找机器人/设备的串口端口
lerobot-find-joint-limits      = "lerobot.scripts.lerobot_find_joint_limits:main"      # 探测和标定关节运动范围
lerobot-setup-motors           = "lerobot.scripts.lerobot_setup_motors:main"           # 初始化和配置电机驱动
lerobot-setup-can              = "lerobot.scripts.lerobot_setup_can:main"              # 配置 CAN 总线通信
# ==================== 数据采集和处理 ====================
lerobot-teleoperate            = "lerobot.scripts.lerobot_teleoperate:main"            # 遥操控制机器人
lerobot-record                 = "lerobot.scripts.lerobot_record:main"                 # 记录机器人动作和传感器数据到数据集
lerobot-replay                 = "lerobot.scripts.lerobot_replay:main"                 # 回放已保存的演示数据或动作序列
lerobot-dataset-viz            = "lerobot.scripts.lerobot_dataset_viz:main"            # 可视化数据集中的图像、动作等
lerobot-edit-dataset           = "lerobot.scripts.lerobot_edit_dataset:main"           # 编辑数据集（删除、合并、修改等）
lerobot-imgtransform-viz       = "lerobot.scripts.lerobot_imgtransform_viz:main"       # 预览图像数据增强和变换效果
# ==================== 模型训练和评估 ====================
lerobot-train                  = "lerobot.scripts.lerobot_train:main"                  # 训练机器人策略模型（ACT、Diffusion 等）
lerobot-train-tokenizer        = "lerobot.scripts.lerobot_train_tokenizer:main"        # 训练分词器（用于 VLA 文本处理）
lerobot-eval                   = "lerobot.scripts.lerobot_eval:main"                   # 评估训练好的模型性能
# ==================== 远程推理和部署 ====================
lerobot-serve-policy           = "lerobot.scripts.lerobot_serve_policy:main"           # 启动 WebSocket 策略服务器（兼容 OpenPI 客户端）
# ==================== 信息和调试 ====================
lerobot-info                   = "lerobot.scripts.lerobot_info:main"                   # 显示 LeRobot 版本、依赖等项目信息
```


## 1. lerobot-teleoperate - 遥操控制机器人 -------------------------------------------------------------------------------------------------
[lerobot_teleoperate.py](src/lerobot/scripts/lerobot_teleoperate.py)

`lerobot-teleoperate` 用于通过遥操器（Leader-Follower 架构）实时控制机器人。
遥操设备（Leader）→ 读取输入动作 → 处理 → 发送给机器人（Follower） → 执行动作 → 获取反馈

```bash
lerobot-teleoperate
  # ============== 机器人参数 ==============
  --robot.type=bi_so_follower                                  # [必选] 从机器人类型
  --robot.port=/dev/ttyUSB0                                    # [必选-单臂] 从机器人串口
/  --robot.left_arm_config.port=/dev/ttyUSB0                   # [必选-双臂] 双臂左臂串口
/  --robot.right_arm_config.port=/dev/ttyUSB1                  # [必选-双臂] 双臂右臂串口
  --robot.id=bimanual_follower                                 # [可选|Default:None] 从机器人的唯一标识符
  --robot.cameras='{"front": {"type": "opencv", "index_or_path": 0, "width": 1920, "height": 1080, "fps": 30}}'                 # [可选|Default:{}] 相机配置（JSON格式）
/  --robot.left_arm_config.cameras='{"wrist": {"type": "opencv", "index_or_path": 1, "width": 640, "height": 480, "fps": 30}}'  # [可选|Default:{}] 双臂左臂相机
/  --robot.right_arm_config.cameras='{"wrist": {"type": "opencv", "index_or_path": 2, "width": 640, "height": 480, "fps": 30}}' # [可选|Default:{}] 双臂右臂相机
  --robot.disable_torque_on_disconnect=true                    # [可选|Default:True] 断开连接时是否断电（单臂）
/  --robot.left_arm_config.disable_torque_on_disconnect=true   # [可选|Default:True] 左臂断电设置
/  --robot.right_arm_config.disable_torque_on_disconnect=true  # [可选|Default:True] 右臂断电设置
  --robot.max_relative_target=0.5                              # [可选|Default:None] 安全限制-相对目标最大幅度（单臂）
/  --robot.left_arm_config.max_relative_target=0.5             # [可选|Default:None] 左臂安全限制
/  --robot.right_arm_config.max_relative_target=0.5            # [可选|Default:None] 右臂安全限制
  --robot.use_degrees=false                                    # [可选|Default:False] 是否使用角度单位（单臂）
/  --robot.left_arm_config.use_degrees=false                   # [可选|Default:False] 左臂是否使用角度单位
/  --robot.right_arm_config.use_degrees=false                  # [可选|Default:False] 右臂是否使用角度单位
  --robot.calibration_dir=/path/to/calib                       # [可选|Default:None] 标定文件存储目录

  # ============== 遥操参数 ==============
  --teleop.type=bi_so_leader                                   # [必选] 遥操设备类型：so101_leader/gamepad/keyboard等
  --teleop.port=/dev/ttyUSB1                                   # [必选-单臂] 遥操设备串口；bi_so_leader时用left/right_arm_config.port替代
/  --teleop.left_arm_config.port=/dev/ttyUSB2                  # [必选-双臂] 双臂左臂主机串口
/  --teleop.right_arm_config.port=/dev/ttyUSB3                 # [必选-双臂] 双臂右臂主机串口
  --teleop.id=bimanual_leader                                  # [可选|Default:None] 遥操设备的唯一标识符
  --teleop.use_degrees=false                                   # [可选|Default:False] 是否使用角度单位（单臂）
/  --teleop.left_arm_config.use_degrees=false                  # [可选|Default:False] 左臂是否使用角度单位
/  --teleop.right_arm_config.use_degrees=false                 # [可选|Default:False] 右臂是否使用角度单位
  --teleop.calibration_dir=/path/to/calib                      # [可选|Default:None] 标定文件目录

  # ============== 显示和控制参数 ==============
  --fps=60                                                     # [可选|Default:60] 控制循环频率（帧/秒）
  --teleop_time_s=600                                          # [可选|Default:None] 遥操时间上限（秒），None表示无限制
  --display_data=true                                          # [可选|Default:False] 显示实时反馈和传感器数据
  --display_ip=localhost                                       # [可选|Default:None] Rerun远程服务器地址，需配合display_ip和display_port使用
  --display_port=9876                                          # [可选|Default:None] Rerun远程服务器端口，需配合display_ip使用
  --display_compressed_images=true                             # [可选|Default:False] 远程传输时是否压缩图像；display_ip非空时自动True
```


## 2. lerobot-record - 数据集录制 ----------------------------------------------------------------------------------------------------------
[lerobot_record.py](src/lerobot/scripts/lerobot_record.py)

`lerobot-record` 用于从遥操器或策略模型记录机器人的动作和传感器数据，生成标准化的 LeRobot 数据集。
遥操器（Leader）或策略模型 → 生成动作指令 → 机器人（Follower）执行 → 记录观测+动作 → 保存到数据集 → 上传 Hub

```bash
lerobot-record
  # ============== 机器人参数 ==============
  --robot.type=bi_so_follower                                  # [必选] 从机器人类型
  --robot.port=/dev/ttyUSB0                                    # [必选-单臂] 从机器人串口
  --robot.id=bimanual_follower                                 # [可选|Default:None] 从机器人的唯一标识符
  --robot.cameras='{"front": {"type": "opencv", "index_or_path": 0, "width": 1920, "height": 1080, "fps": 30}}'   # [可选|Default:{}] 相机配置
  --robot.disable_torque_on_disconnect=true                    # [可选|Default:True] 断开连接时是否断电
  --robot.max_relative_target=0.5                              # [可选|Default:None] 安全限制-相对目标最大幅度
  --robot.use_degrees=false                                    # [可选|Default:False] 是否使用角度单位
  --robot.calibration_dir=/path/to/calib                       # [可选|Default:None] 标定文件存储目录

  # ============== 数据集参数 ==============
  --dataset.repo_id=username/my_dataset_name                   # [必选] Hugging Face Hub数据集ID
  --dataset.single_task="Grab the cube"                        # [必选] 任务描述（简洁准确的任务说明）
  --dataset.root=./datasets                                    # [可选|Default:None] 本地数据存储根目录
  --dataset.fps=30                                             # [可选|Default:30] 采样频率（帧/秒）
  --dataset.episode_time_s=60                                  # [可选|Default:60] 每个episode持续时间（秒）
  --dataset.reset_time_s=60                                    # [可选|Default:60] 环境重置持续时间（秒）
  --dataset.num_episodes=50                                    # [可选|Default:50] 要记录的episode总数
  --dataset.video=true                                         # [可选|Default:True] 是否编码为视频格式（True）或保存原始帧
  --dataset.push_to_hub=true                                   # [可选|Default:True] 采集完成后是否自动上传到 Hub
  --dataset.private=false                                      # [可选|Default:False] Hub上是否为私有仓库
  --dataset.tags="lerobot,so100,manipulation"                  # [可选|Default:None] 数据集标签（逗号分隔）
  --dataset.num_image_writer_processes=0                       # [可选|Default:0] 图像写入进程数（0=仅线程, ≥1=使用子进程）
  --dataset.num_image_writer_threads_per_camera=4              # [可选|Default:4] 每个相机的写入线程数
  --dataset.video_encoding_batch_size=5                        # [可选|Default:1] 视频编码批次大小（1=即时编码，>1=延迟批量编码）
  --dataset.vcodec=libsvtav1                                   # [可选|Default:libsvtav1] 视频编码器：h264(更快但更大)|hevc|libsvtav1

  # ============== 遥操参数 ==============
  --teleop.type=bi_so_leader                                   # [可选] 遥操设备类型：so100_leader/keyboard等
  --teleop.port=/dev/ttyUSB2                                   # [可选-单臂] 遥操设备串口
  --teleop.id=bimanual_leader                                  # [可选|Default:None] 遥操设备的唯一标识符
  --teleop.use_degrees=false                                   # [可选|Default:False] 遥操是否使用角度单位
  --teleop.calibration_dir=/path/to/calib                      # [可选|Default:None] 遥操标定文件目录
  --policy.path=username/my_policy                             # [可选] 预训练策略模型路径（HF Hub或本地路径）

  # ============== 显示和控制参数 ==============
  --display_data=true                                          # [可选|Default:False] 是否显示实时观测和动作数据
  --display_ip=localhost                                       # [可选|Default:None] Rerun远程服务器地址
  --display_port=9876                                          # [可选|Default:None] Rerun远程服务器端口
  --display_compressed_images=true                             # [可选|Default:False] 远程传输时是否压缩图像
  --play_sounds=true                                           # [可选|Default:True] 是否播放提示音（episode开始/结束）
  --resume=false                                               # [可选|Default:False] 是否恢复中断的数据采集
```


## 3. lerobot-train - 训练VLA模型 ----------------------------------------------------------------------------------------------------------
[lerobot_train.py](src/lerobot/scripts/lerobot_train.py)

`lerobot-train` 用于在标准化数据集上训练机器人策略模型（ACT、Diffusion、VLA等）。
数据集加载 → 策略初始化 → 数据预处理 → 训练循环 → 周期评估 → 保存检查点 → 推送Hub

```bash
lerobot-train
  # ============== 策略和环境参数 ==============
  --policy.type=act                                            # [必选] 策略类型：act|diffusion|groot|pi0|smolvla|xvla|vqbet|tdmpc|sac|sarm
  --dataset.repo_id=lerobot/aloha_mobile_cabinet               # [必选] 数据集repo_id（HF Hub或本地路径）
  # ============== 策略配置 ==============
  --policy.dim_model=512                                       # [可选|Default:512] ACT/Diffusion模型维度
  --policy.n_action_steps=8                                    # [可选|Default:8] ACT预测的动作步数
  --policy.chunk_size=50                                       # [可选|Default:50] 策略的chunk大小
  --policy.device=cuda                                         # [可选|Default:none] 计算设备（cuda|cpu|mps）
  --policy.push_to_hub=true                                    # [可选|Default:True] 训练完毕是否推送到Hub
  --policy.repo_id=username/my_policy                          # [可选] 如果push_to_hub=true则必选，目标Hub repo
  # ============== 数据集参数 ==============
  --dataset.root=./datasets                                    # [可选|Default:None] 本地数据集根目录
  --dataset.split=train                                        # [可选|Default:train] 使用的数据分割
  --dataset.episodes="[0,1,2,3,4]"                             # [可选|Default:all] 指定使用的episode索引
  --dataset.image_transforms.enable=true                       # [可选|Default:False] 是否启用图像增强（随机裁剪等）
  --dataset.streaming=false                                    # [可选|Default:False] 是否流式加载数据（内存节省）
  # ============== 训练超参数 ==============
  --batch_size=32                                              # [可选|Default:8] 批大小
  --steps=100000                                               # [可选|Default:100000] 总训练步数（迭代次数）
  --eval_freq=20000                                            # [可选|Default:20000] 评估频率（每N步评估一次）
  --log_freq=200                                               # [可选|Default:200] 日志频率（每N步输出日志）
  --save_freq=20000                                            # [可选|Default:20000] 保存频率（每N步保存检查点）
  --save_checkpoint=true                                       # [可选|Default:True] 是否保存检查点
  --num_workers=4                                              # [可选|Default:4] 数据加载器的workers数
  --seed=1000                                                  # [可选|Default:1000] 随机种子（复现性）
  --output_dir=./outputs/train                                 # [可选|Default:自动] 输出目录
  # ============== 优化器和学习率 ==============
  --optimizer.type=adam                                        # [可选|Default:adam] 优化器类型（adam|adamw|sgd）
  --optimizer.lr=1e-4                                          # [可选|Default:策略预设] 学习率
  --optimizer.weight_decay=1e-4                                # [可选|Default:0] L2正则化系数
  --optimizer.grad_clip_norm=1.0                               # [可选|Default:1.0] 梯度裁剪范数
  --scheduler.type=cosine                                      # [可选|Default:策略预设] 学习率调度器：cosine|linear|exponential
  --scheduler.warmup_steps=1000                                # [可选|Default:0] warmup步数
  # ============== 环境配置（评估）=============
  --env.type=pusht                                             # [可选] 评估环境：aloha|libero|metaworld|pusht等
  --env.task_index=0                                           # [可选] 环境任务索引
  --eval.n_episodes=3                                          # [可选|Default:3] 每次评估运行的episode数
  --eval.batch_size=1                                          # [可选|Default:1] 评估时批大小
  # ============== 日志和实验跟踪 ==============
  --wandb.enable=true                                          # [可选|Default:False] 是否启用Weights&Biases日志
  --wandb.project=lerobot                                      # [可选] W&B项目名
  --wandb.entity=username                                      # [可选] W&B工作空间名
  --job_name=my_experiment                                     # [可选|Default:自动] 任务名称（用于目录和日志）
  # ============== 高级功能 ==============
  --peft.enable=true                                           # [可选|Default:False] 是否使用PEFT（参数高效微调）
  --resume=false                                               # [可选|Default:False] 是否从检查点恢复训练
  --use_policy_training_preset=true                            # [可选|Default:True] 是否使用策略的预设超参数
  # ============== RA-BC加权训练（强化学习） ==============
  --use_rabc=false                                             # [可选|Default:False] 是否启用RA-BC奖励加权
  --rabc_progress_path=path/to/sarm_progress.parquet           # [可选] SARM进度文件路径
  --rabc_kappa=0.01                                            # [可选|Default:0.01] RA-BC质量阈值
  --rabc_head_mode=sparse                                      # [可选|Default:sparse] 双头模式：sparse|dense
```

## 4. lerobot-eval - 评估VLA模型 -----------------------------------------------------------------------------------------------------------
[lerobot_eval.py](src/lerobot/scripts/lerobot_eval.py)

`lerobot-eval` 用于评估训练好的策略模型在仿真环境中的性能，支持批量并行评估和视频录制。
加载模型 → 初始化环境 → Rollout执行 → 计算成功率/奖励 → 生成评估视频 → 保存指标

```bash
lerobot-eval
  # ============== 策略参数 ==============
  --policy.path=lerobot/diffusion_pusht                        # [必选] 模型路径（HF Hub repo_id 或本地目录）
  --policy.type=diffusion                                      # [可选] 策略类型：act|diffusion|smolvla|pi0等，path包含config时自动读取
  --policy.device=cuda                                         # [可选|Default:cuda] 推理设备：cuda|cpu|mps
  --policy.use_amp=false                                       # [可选|Default:False] 是否使用混合精度推理
  # ============== 环境参数 ==============
  --env.type=pusht                                             # [必选] 评估环境：pusht|aloha|libero|metaworld等
  --env.task_index=0                                           # [可选|Default:0] 任务索引（多任务环境用）
  --env.render_mode=rgb_array                                  # [可选|Default:rgb_array] 渲染模式
  --trust_remote_code=false                                    # [可选|Default:False] 是否信任Hub环境的远程代码
  # ============== 评估参数 ==============
  --eval.n_episodes=10                                         # [可选|Default:10] 评估episode数量
  --eval.batch_size=10                                         # [可选|Default:1] 并行评估的环境数量
  --eval.max_steps=500                                         # [可选|Default:None] 每个episode的最大步数
  --eval.use_async_envs=false                                  # [可选|Default:False] 是否使用异步环境
  # ============== 视频录制 ==============
  --eval.max_episodes_rendered=3                               # [可选|Default:0] 最多渲染视频的episode数
  --eval.record_video=true                                     # [可选|Default:False] 是否录制视频
  --eval.video_backend=opencv                                  # [可选|Default:opencv] 视频编码：opencv|imageio
  # ============== 输出配置 ==============
  --output_dir=./outputs/eval                                  # [可选|Default:auto] 评估结果输出目录
  --job_name=my_eval                                           # [可选|Default:auto] 任务名称
  --seed=1000                                                  # [可选|Default:1000] 随机种子
  # ============== 数据映射（键名重映射）==============
  --rename_map='{"observation.images.camera_front": "observation.images.camera1"}'  # [可选] 观测键名映射


#  示例：评估 HF Hub 模型
lerobot-eval \
  --policy.path=lerobot/diffusion_pusht \
  --env.type=pusht \
  --eval.batch_size=10 \
  --eval.n_episodes=50 \
  --eval.max_episodes_rendered=3 \
  --policy.device=cuda

# 示例：评估本地训练的模型
lerobot-eval \
  --policy.path=outputs/train/act_aloha/checkpoints/010000/pretrained_model \
  --env.type=aloha \
  --eval.n_episodes=20 \
  --eval.batch_size=5 \
  --policy.device=cuda

# 示例：评估 LIBERO 多任务环境
lerobot-eval \
  --policy.path=outputs/train/groot_libero/checkpoints/final \
  --env.type=libero \
  --env.task_index=5 \
  --eval.n_episodes=30 \
  --eval.batch_size=10 \
  --trust_remote_code=true
```


## 5. gRPC 服务端-客户端 -------------------------------------------------------------------------------------------------------------------
[policy_server.py](src/lerobot/async_inference/policy_server.py)
[robot_client.py](src/lerobot/async_inference/robot_client.py)

`policy_server` 将策略推理与动作执行解耦，实现零空闲帧和高响应性。
策略服务器（远程GPU）→ 异步推理 → 动作块流式传输 → 机器人客户端 → 执行动作 → 持续观测反馈

```bash
# 启动策略服务器
python -m lerobot.async_inference.policy_server
  --host=127.0.0.1                                             # [可选|Default:localhost] 服务器监听地址
  --port=8080                                                  # [可选|Default:8080] 服务器监听端口
  --fps=30                                                     # [可选|Default:30] 推理目标频率

# 启动机器人客户端
python -m lerobot.async_inference.robot_client
  --server_address=127.0.0.1:8080                              # [必选] 策略服务器地址
  --robot.type=so100_follower                                  # [必选] 机器人类型
  --robot.port=/dev/ttyUSB0                                    # [必选] 机器人串口
  --robot.cameras='{"front": {"type": "opencv", "index_or_path": 0}}'  # [必选] 相机配置
  # ============== 策略配置 ==============
  --policy_type=smolvla                                        # [必选] 策略类型
  --pretrained_name_or_path=lerobot/smolvla_base               # [必选] 模型路径
  --policy_device=cuda                                         # [必选] 推理设备
  --actions_per_chunk=50                                       # [必选] 动作块大小
  --chunk_size_threshold=0.5                                   # [关键] 动作块阈值（何时请求新动作）
  --aggregate_fn_name=weighted_average                         # [可选|Default:weighted_average] 动作聚合函数
  --fps=30                                                     # [可选|Default:30] 控制频率
  --task="dummy"                                               # [可选] 任务名称
  --robot.id=black                                             # [可选] 机器人ID
  --client_device=cpu                                          # [可选|Default:cpu] 客户端计算设备
  --debug_visualize_queue_size=True                            # [可选|Default:False] 是否可视化队列大小
```


## 6. WebSocket 策略服务器-----------------------------------------------------------------------------------------------------------------
[lerobot_serve_policy.py](src/lerobot/scripts/lerobot_serve_policy.py)
[websocket_policy_server.py](src/lerobot/serving/websocket_policy_server.py)

`lerobot-serve-policy` 提供 OpenPI 兼容的 WebSocket 接口，支持所有 LeRobot 策略（SmolVLA、ACT、Diffusion、Pi0等）。
策略服务器（远程GPU）→ LeRobot推理 → WebSocket传输 → openpi-client → 机器人执行

### 服务端
```bash
lerobot-serve-policy \
  # ============== 服务器配置 ==============
  --host=0.0.0.0                                               # [可选|Default:0.0.0.0] 监听地址
  --port=8000                                                  # [可选|Default:8000] 监听端口
  # ============== 策略配置 ==============
  --policy.path=lerobot/smolvla_base                           # [必选] 模型路径（HF Hub或本地）
  --policy.type=smolvla                                        # [可选] 策略类型：act|diffusion|smolvla|pi0|groot等
  --policy.device=cuda                                         # [可选|Default:cuda] 推理设备
  # ============== 策略推理参数 ==============
  --policy.chunk_size=8                                        # [可选] 动作块大小
  --policy.n_action_steps=10                                   # [可选] 每次调用的动作步数
  --policy.num_steps=6                                         # [可选] 解码步数（Diffusion/VLA）
  --policy.use_cache=true                                      # [可选] 启用注意力缓存
  --policy.seed=42                                             # [可选] 随机种子（确保推理可复现）
  # ============== 调试选项 ==============
  --debug                                                      # [可选] 启用调试模式
  --log-level=INFO                                             # [可选|Default:INFO] 日志级别

# 示例：SmolVLA 模型
lerobot-serve-policy \
  --policy.path=lerobot/smolvla_base \
  --policy.type=smolvla \
  --host=0.0.0.0 \
  --port=8000

# 示例：本地ACT模型
lerobot-serve-policy \
  --policy.path=./outputs/train/act_aloha/checkpoints/010000/pretrained_model \
  --policy.type=act \
  --port=8000

# 示例：自定义推理参数
lerobot-serve-policy \
  --policy.path=/home/results/smolvla/080000/pretrained_model \
  --policy.type=smolvla \
  --policy.device=mps \
  --policy.num_steps=6 \
  --policy.chunk_size=8 \
  --policy.n_action_steps=10 \
  --policy.use_cache=true \
  --policy.seed=42
```

### 客户端
```python
pip install openpi-client

from openpi_client import websocket_client_policy, image_tools

client = websocket_client_policy.WebsocketClientPolicy(host="192.168.1.100", port=8000)
observation = {
    "observation/image": image_tools.convert_to_uint8(image_tools.resize_with_pad(img, 224, 224)),
    "observation/state": state,
    "prompt": "Pick up the cube"
  }
action_chunk = client.infer(observation)["actions"]
```





