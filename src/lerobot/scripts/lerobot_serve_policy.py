#!/usr/bin/env python

# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""LeRobot 策略服务器启动脚本（WebSocket / OpenPI 协议）

使用示例：

1. 快捷启动（使用预训练模型）：
   lerobot-serve-policy \
     --policy.path=lerobot/smolvla_base \
     --policy.type=smolvla \
     --host=0.0.0.0 \
     --port=8000

2. 加载本地微调模型：
   lerobot-serve-policy \
     --policy.path=./outputs/train/smolvla_aloha/checkpoints/010000/pretrained_model \
     --policy.type=smolvla \
     --policy.device=cuda:0

3. 加载 ACT 模型：
   lerobot-serve-policy \
     --policy.path=lerobot/act_aloha \
     --policy.type=act \
     --port=8000

客户端使用（需要安装 openpi-client）：
   pip install openpi-client

   from openpi_client import websocket_client_policy
   client = websocket_client_policy.WebsocketClientPolicy(host="192.168.1.100", port=8000)

   observation = {
       "observation/image": img,           # numpy array或uint8
       "observation/state": state,          # numpy array
       "prompt": "pick up the red cube"     # 任务指令
   }
   action_chunk = client.infer(observation)["actions"]
"""

import logging
from pathlib import Path

from lerobot.serving import LeRobotWebsocketPolicyServer
from lerobot.utils.import_utils import is_package_available


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="LeRobot WebSocket 策略服务器（兼容 OpenPI 客户端协议）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # 服务器配置
    parser.add_argument(
        "--host",
        type=str,
        default="0.0.0.0",
        help="服务器监听地址（0.0.0.0 允许远程连接，localhost 仅本地）",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="服务器监听端口（默认: 8000）",
    )

    # 策略配置
    parser.add_argument(
        "--policy.path",
        dest="policy_path",
        type=str,
        required=True,
        help="策略模型路径（HF Hub repo_id 或本地目录，必须包含 config.json 和权重文件）",
    )
    parser.add_argument(
        "--policy.type",
        dest="policy_type",
        type=str,
        default="smolvla",
        help="策略类型：smolvla, act, diffusion, pi0, pi05, groot, tdmpc, sac 等（默认: smolvla）",
    )
    parser.add_argument(
        "--policy.device",
        dest="device",
        type=str,
        default="cuda",
        help="推理设备：cuda, cuda:0, cpu, mps（默认: cuda）",
    )

    # 策略推理参数
    parser.add_argument(
        "--policy.chunk_size",
        dest="chunk_size",
        type=int,
        help="动作预测块大小（chunk size）",
    )
    parser.add_argument(
        "--policy.n_action_steps",
        dest="n_action_steps",
        type=int,
        help="每次模型调用的动作步数",
    )
    parser.add_argument(
        "--policy.num_steps",
        dest="num_steps",
        type=int,
        help="解码步数（用于 Diffusion/VLA 策略）",
    )
    parser.add_argument(
        "--policy.use_cache",
        dest="use_cache",
        type=lambda x: x.lower() == "true",
        help="启用注意力缓存（true/false）",
    )
    parser.add_argument(
        "--policy.seed",
        dest="seed",
        type=int,
        help="随机种子（用于确保推理结果可复现）",
    )

    # 调试选项
    parser.add_argument(
        "--debug",
        action="store_true",
        help="启用调试模式（向客户端发送完整错误堆栈信息，生产环境不建议启用）",
    )

    # 日志配置
    parser.add_argument(
        "--log-level",
        type=str,
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="日志级别（默认: INFO）",
    )

    args = parser.parse_args()

    # 配置日志
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )

    logger = logging.getLogger(__name__)

    # 检查依赖
    if not is_package_available("websockets"):
        logger.error(
            "websockets 包未安装。请运行: pip install websockets"
        )
        return

    # 验证策略路径
    policy_path = Path(args.policy_path)
    if not policy_path.exists() and "/" not in args.policy_path:
        # 可能是相对路径
        policy_path = Path.cwd() / args.policy_path

    if policy_path.exists() and not policy_path.is_dir():
        logger.error(f"策略路径不是目录: {policy_path}")
        return

    # 如果是本地路径，检查必要文件
    if policy_path.exists():
        config_file = policy_path / "config.json"
        if not config_file.exists():
            logger.error(f"策略目录缺少 config.json: {policy_path}")
            return
        logger.info(f"加载本地策略: {policy_path}")
    else:
        # HuggingFace Hub 路径
        logger.info(f"从 HuggingFace Hub 加载策略: {args.policy_path}")

    # 创建并启动服务器
    logger.info("=" * 70)
    logger.info("LeRobot 策略服务器启动中...")
    logger.info(f"  策略路径: {args.policy_path}")
    logger.info(f"  策略类型: {args.policy_type}")
    logger.info(f"  推理设备: {args.device}")
    logger.info(f"  监听地址: {args.host}:{args.port}")
    logger.info(f"  调试模式: {'启用' if args.debug else '禁用'}")

    # 显示策略配置覆盖
    policy_kwargs = {}
    for key in ["chunk_size", "n_action_steps", "num_steps", "use_cache", "seed"]:
        value = getattr(args, key, None)
        if value is not None:
            policy_kwargs[key] = value
            logger.info(f"  {key}: {value}")

    logger.info("=" * 70)

    try:
        server = LeRobotWebsocketPolicyServer(
            policy_path=args.policy_path,
            policy_type=args.policy_type,
            host=args.host,
            port=args.port,
            device=args.device,
            debug=args.debug,
            policy_kwargs=policy_kwargs if policy_kwargs else None,
        )

        logger.info("\n🚀 服务器已启动！")
        logger.info(f"   客户端可通过 ws://{args.host}:{args.port} 连接")
        logger.info("\n客户端示例代码：")
        logger.info("  from openpi_client import websocket_client_policy")
        logger.info(f"  client = websocket_client_policy.WebsocketClientPolicy(host='{args.host}', port={args.port})")
        logger.info("  action = client.infer(observation)")
        logger.info("\n按 Ctrl+C 停止服务器\n")

        server.serve_forever()

    except KeyboardInterrupt:
        logger.info("\n收到停止信号，关闭服务器...")
    except Exception as e:
        logger.exception(f"服务器启动失败: {e}")
        raise


if __name__ == "__main__":
    main()
