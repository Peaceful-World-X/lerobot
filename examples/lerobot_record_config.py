from dataclasses import asdict, dataclass, field
from pathlib import Path

from lerobot.configs import parser
from lerobot.configs.policies import PreTrainedConfig
from lerobot.robots import RobotConfig
from lerobot.teleoperators import TeleoperatorConfig


@dataclass
class DatasetRecordConfig:
    # 数据集标识符。按照惯例，应该匹配 '{hf_username}/{dataset_name}' 格式（例如 `lerobot/test`）。
    repo_id: str
    # 对录制过程中执行任务的简短但准确的描述（例如 "拿起乐高积木并将其放入右侧的盒子中。"）
    single_task: str
    # 数据集存储的根目录（例如 'dataset/path'）。
    root: str | Path | None = None
    # 限制每秒帧数。
    fps: int = 30
    # 每个回合（episode）的数据录制时长（秒）。
    episode_time_s: int | float = 60
    # 每个回合结束后重置环境的时长（秒）。
    reset_time_s: int | float = 60
    # 要录制的回合数量。
    num_episodes: int = 50
    # 将数据集中的帧编码为视频
    video: bool = True
    # 将数据集上传到 Hugging Face hub。
    push_to_hub: bool = True
    # Upload on private repository on the Hugging Face hub.
    private: bool = False
    # Add tags to your dataset on the hub.
    tags: list[str] | None = None
    # 处理将帧保存为 PNG 的子进程数量。设置为 0 仅使用线程；
    # 设置为 ≥1 使用子进程，每个子进程使用线程写入图像。最佳的进程
    # 和线程数量取决于您的系统。我们建议每个相机使用 4 个线程，0 个进程。
    # 如果 fps 不稳定，请调整线程数。如果仍然不稳定，尝试使用 1 个或更多子进程。
    num_image_writer_processes: int = 0
    # 每个相机将帧写入磁盘为 png 图像的线程数。
    # 过多的线程可能会因为主线程被阻塞而导致遥操作 fps 不稳定。
    # 线程不足可能会导致相机 fps 过低。
    num_image_writer_threads_per_camera: int = 4
	# 在批量编码视频之前要记录的剧集数
	# 立即编码设置为1（默认行为），批量编码设置为更高
    video_encoding_batch_size: int = 1
    # Rename map for the observation to override the image and state keys
    rename_map: dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        if self.single_task is None:
            raise ValueError("You need to provide a task as argument in `single_task`.")


@dataclass
class RecordConfig:
    robot: RobotConfig
    dataset: DatasetRecordConfig
    # Whether to control the robot with a teleoperator
    teleop: TeleoperatorConfig | None = None
    # Whether to control the robot with a policy
    policy: PreTrainedConfig | None = None
    # Display all cameras on screen
    display_data: bool = False
    # Use vocal synthesis to read events.
    play_sounds: bool = True
    # Resume recording on an existing dataset.
    resume: bool = False

    def __post_init__(self):
        # HACK: We parse again the cli args here to get the pretrained path if there was one.
        policy_path = parser.get_path_arg("policy")
        if policy_path:
            cli_overrides = parser.get_cli_overrides("policy")
            self.policy = PreTrainedConfig.from_pretrained(policy_path, cli_overrides=cli_overrides)
            self.policy.pretrained_path = policy_path

        if self.teleop is None and self.policy is None:
            raise ValueError("Choose a policy, a teleoperator or both to control the robot")

    @classmethod
    def __get_path_fields__(cls) -> list[str]:
        """This enables the parser to load config from the policy using `--policy.path=local/dir`"""
        return ["policy"]


""" --------------- record_loop() data flow --------------------------
       [ Robot ]
           V
     [ robot.get_observation() ] ---> raw_obs
           V
     [ robot_observation_processor ] ---> processed_obs
           V
     .-----( ACTION LOGIC )------------------.
     V                                       V
     [ From Teleoperator ]                   [ From Policy ]
     |                                       |
     |  [teleop.get_action] -> raw_action    |   [predict_action]
     |          |                            |          |
     |          V                            |          V
     | [teleop_action_processor]             |          |
     |          |                            |          |
     '---> processed_teleop_action           '---> processed_policy_action
     |                                       |
     '-------------------------.-------------'
                               V
                  [ robot_action_processor ] --> robot_action_to_send
                               V
                    [ robot.send_action() ] -- (Robot Executes)
                               V
                    ( Save to Dataset )
                               V
                  ( Rerun Log / Loop Wait )
"""