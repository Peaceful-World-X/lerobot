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

"""OpenPI-compatible WebSocket policy server for LeRobot policies.

Usage:
  python -m lerobot.serving.websocket_policy_server \
    --host=0.0.0.0 --port=8000 \
    --policy.path=/path/to/pretrained_model \
    --policy.type=smolvla \
    --policy.device=cuda

Client (on robot machine - requires openpi-client):
  pip install openpi-client

  from openpi_client import websocket_client_policy
  client = websocket_client_policy.WebsocketClientPolicy(host="<server_ip>", port=8000)
  action_chunk = client.infer(observation)["actions"]
"""

import asyncio
import logging
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from lerobot.utils.constants import ACTION

from .msgpack_numpy import Packer, unpackb

logger = logging.getLogger(__name__)

# Default mapping from OpenPI-style observation keys to LeRobot policy keys.
# Client can send either these keys or the target keys directly.
DEFAULT_OBS_KEY_MAP = {
    "observation/image": "observation.images.camera1",
    "observation/exterior_image_1_left": "observation.images.camera1",
    "observation/wrist_image": "observation.images.camera2",
    "observation/wrist_image_left": "observation.images.camera2",
    "observation/exterior_image_1_right": "observation.images.camera2",
    "observation/state": "observation.state",
    "observation/joint_position": "observation.state",
    "prompt": "task",
}


def _ensure_batch_dim(x: np.ndarray) -> np.ndarray:
    """确保数组有batch维度"""
    if x.ndim == 2:
        return x[np.newaxis, ...]
    if x.ndim == 3:
        return x[np.newaxis, ...]
    if x.ndim == 4:
        return x
    return x[np.newaxis, ...]


def _image_to_chw_batch(img: np.ndarray) -> np.ndarray:
    """Convert image to (1, C, H, W) float32 in [0, 1] if needed."""
    x = _ensure_batch_dim(img)
    if x.ndim == 4 and x.shape[-1] in (3, 4):
        # (1, H, W, C) -> (1, C, H, W)
        x = np.transpose(x, (0, 3, 1, 2))
    if x.dtype == np.uint8:
        x = x.astype(np.float32) / 255.0
    return x.astype(np.float32)


def _state_to_batch(st: np.ndarray) -> np.ndarray:
    """将状态转换为批次格式"""
    x = np.asarray(st, dtype=np.float32)
    return _ensure_batch_dim(x)


def _obs_client_to_batch(
    obs: dict,
    key_map: dict[str, str] | None = None,
) -> dict:
    """Convert client observation dict to policy batch (numpy, with batch dim)."""
    key_map = key_map or DEFAULT_OBS_KEY_MAP
    batch = {}
    for client_key, policy_key in key_map.items():
        if client_key not in obs:
            continue
        val = obs[client_key]
        if "images" in policy_key:
            batch[policy_key] = _image_to_chw_batch(val)
        elif policy_key == "observation.state":
            batch[policy_key] = _state_to_batch(val)
        elif policy_key == "task":
            if isinstance(val, (list, tuple)):
                batch[policy_key] = val[0] if val else ""
            else:
                batch[policy_key] = str(val)
            if batch[policy_key] and not batch[policy_key].endswith("\n"):
                batch[policy_key] = batch[policy_key] + "\n"
        else:
            batch[policy_key] = _ensure_batch_dim(np.asarray(val, dtype=np.float32))

    # Pass through any key not in key_map that looks like observation.* (client sends lerobot keys)
    for k, v in obs.items():
        if k in batch:
            continue
        if k.startswith("observation.") or k == "task":
            if isinstance(v, np.ndarray):
                if "images" in k:
                    batch[k] = _image_to_chw_batch(v)
                else:
                    batch[k] = _state_to_batch(v)
            elif k == "task":
                batch[k] = str(v) + "\n" if v and not str(v).endswith("\n") else str(v)
            else:
                batch[k] = v
    return batch


def _batch_numpy_to_torch(batch: dict) -> dict:
    """将numpy批次转换为torch张量"""
    out = {}
    for k, v in batch.items():
        if isinstance(v, np.ndarray):
            out[k] = torch.from_numpy(v)
        else:
            out[k] = v
    return out


class LeRobotWebsocketPolicyServer:
    """WebSocket server that speaks OpenPI protocol and runs a LeRobot policy.

    支持的策略类型：
    - SmolVLA: 轻量级视觉-语言-动作模型
    - ACT: Action Chunking Transformer
    - Diffusion: Diffusion Policy
    - Pi0/Pi0.5: Physical Intelligence 的 VLA 模型
    等所有 LeRobot 策略
    """

    def __init__(
        self,
        policy_path: str | Path,
        policy_type: str = "smolvla",
        host: str = "0.0.0.0",
        port: int = 8000,
        device: str = "cuda",
        obs_key_map: dict[str, str] | None = None,
        debug: bool = False,
        policy_kwargs: dict | None = None,
    ):
        """初始化 WebSocket 策略服务器

        Args:
            policy_path: 预训练模型路径（包含 config.json 和权重文件）
            policy_type: 策略类型（smolvla, act, diffusion等）
            host: 监听地址（0.0.0.0 允许远程连接）
            port: 监听端口
            device: 推理设备（cuda, cpu, mps）
            obs_key_map: 自定义观测键映射（OpenPI风格 -> LeRobot风格）
            debug: 启用调试模式时，错误响应包含完整堆栈跟踪
            policy_kwargs: 策略配置参数覆盖（如 chunk_size, n_action_steps, num_steps, use_cache）
        """
        policy_path = Path(policy_path)
        if not policy_path.is_dir():
            raise FileNotFoundError(f"Policy path not a directory: {policy_path}")

        self._policy_path = policy_path
        self._policy_type = policy_type
        self._host = host
        self._port = port
        self._device = device
        self._obs_key_map = obs_key_map or DEFAULT_OBS_KEY_MAP
        self._debug = debug
        policy_kwargs = policy_kwargs or {}

        # 加载策略模型（支持配置覆盖）
        logger.info(f"Loading policy from {policy_path} (type={policy_type}, device={device})")
        if policy_kwargs:
            logger.info(f"Policy config overrides: {policy_kwargs}")

        from lerobot.configs.policies import PreTrainedConfig

        # 加载配置并应用覆盖
        config = PreTrainedConfig.from_pretrained(str(policy_path))
        for key, value in policy_kwargs.items():
            if hasattr(config, key):
                logger.info(f"  Overriding config.{key}: {getattr(config, key)} -> {value}")
                setattr(config, key, value)
            else:
                logger.warning(f"  Unknown config parameter: {key}={value}")

        policy_cls = get_policy_class(policy_type)
        self._policy = policy_cls.from_pretrained(str(policy_path), config=config)
        self._policy.to(device)
        self._policy.eval()

        # 创建预处理和后处理器
        self._preprocessor, self._postprocessor = make_pre_post_processors(
            self._policy.config,
            pretrained_path=str(policy_path),
        )

        self._metadata = {
            "policy_type": policy_type,
            "policy_path": str(policy_path),
            "device": device,
        }
        self._packer = Packer()
        logger.info(f"Policy loaded successfully: {policy_type}")

    def _infer(self, obs: dict) -> dict:
        """Run one inference step. obs is client-style dict (numpy arrays + prompt)."""
        # 转换观测格式：客户端格式 -> 批次格式（numpy）
        batch = _obs_client_to_batch(obs, self._obs_key_map)

        # numpy -> torch
        batch = _batch_numpy_to_torch(batch)

        # 应用预处理
        batch = self._preprocessor(batch)

        # 推理
        with torch.no_grad():
            action_chunk = self._policy.predict_action_chunk(batch)

        # 后处理
        action_chunk = self._postprocessor(action_chunk)

        # 提取动作数组
        if isinstance(action_chunk, torch.Tensor):
            arr = action_chunk.cpu().numpy()
        elif isinstance(action_chunk, dict) and ACTION in action_chunk:
            arr = action_chunk[ACTION].cpu().numpy()
        else:
            raise TypeError(f"Unexpected postprocessor output: {type(action_chunk)}")

        # 移除批次维度
        if arr.ndim == 3:
            arr = arr[0]

        return {"actions": arr}

    async def _handler(self, websocket):
        """处理单个客户端连接"""
        remote = getattr(websocket, "remote_address", "?")
        logger.info(f"Connection from {remote} opened")

        # 发送元数据（首次握手）
        await websocket.send(self._packer.pack(self._metadata))

        prev_total_time = None
        request_id = 0

        while True:
            try:
                start_time = time.monotonic()

                # 接收观测
                raw = await websocket.recv()
                obs = unpackb(raw)
                if not isinstance(obs, dict):
                    raise TypeError(f"Expected observation dict, got {type(obs)}")

                request_id += 1

                # 推理
                infer_start = time.monotonic()
                action = self._infer(obs)
                infer_ms = (time.monotonic() - infer_start) * 1000

                # 添加时间统计
                action["server_timing"] = {"infer_ms": infer_ms}
                if prev_total_time is not None:
                    action["server_timing"]["prev_total_ms"] = prev_total_time * 1000

                # 发送动作
                await websocket.send(self._packer.pack(action))

                total_ms = (time.monotonic() - start_time) * 1000
                ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
                logger.info(
                    "%s request client=%s req_id=%d infer_ms=%.1f total_ms=%.1f",
                    ts,
                    remote,
                    request_id,
                    infer_ms,
                    total_ms,
                )
                prev_total_time = time.monotonic() - start_time

            except (ConnectionError, asyncio.CancelledError):
                logger.info("Connection closed")
                break
            except Exception as e:
                # Client disconnected without close frame
                try:
                    import websockets.exceptions as ws_exc
                    if isinstance(e, ws_exc.ConnectionClosed):
                        logger.info("Connection closed by client")
                        break
                except ImportError:
                    pass
                logger.exception("Inference error: %s", e)
                try:
                    # 在 debug 模式下发送完整堆栈，否则只发送错误消息
                    if self._debug:
                        error_msg = traceback.format_exc()
                    else:
                        error_msg = f"Error: {type(e).__name__}: {str(e)}"
                    await websocket.send(error_msg)
                except Exception:
                    pass
                raise

    async def _health_check(self, path: str, request_headers) -> tuple[int, list, bytes] | None:
        """健康检查端点处理器 (Kubernetes 就绪探针)

        返回 (status_code, headers, body) 元组来处理 /healthz 请求
        """
        if path == "/healthz":
            return (200, [], b"OK")
        return None  # 让 WebSocket 处理其他路径

    async def run(self):
        """运行 WebSocket 服务器（异步）"""
        try:
            import websockets.asyncio.server as ws_server
        except ImportError:
            raise ImportError(
                "Install websockets for OpenPI-compatible server: pip install websockets"
            ) from None

        async with ws_server.serve(
            self._handler,
            self._host,
            self._port,
            compression=None,
            max_size=None,
            process_request=self._health_check,  # 添加健康检查支持
        ) as server:
            logger.info(
                f"LeRobot WebSocket policy server listening on {self._host}:{self._port} "
                f"(OpenPI protocol, policy={self._policy_type}, debug={self._debug})"
            )
            logger.info(f"Health check endpoint available at http://{self._host}:{self._port}/healthz")
            await server.serve_forever()

    def serve_forever(self) -> None:
        """运行服务器（阻塞式）"""
        asyncio.run(self.run())


def main() -> None:
    """命令行入口"""
    import argparse

    parser = argparse.ArgumentParser(
        description="LeRobot WebSocket policy server (OpenPI protocol)"
    )
    parser.add_argument("--host", default="0.0.0.0", help="Bind host (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    parser.add_argument(
        "--policy.path",
        dest="policy_path",
        required=True,
        help="Path to pretrained_model directory",
    )
    parser.add_argument(
        "--policy.type",
        dest="policy_type",
        default="smolvla",
        help="Policy type (smolvla, act, diffusion, pi0, etc.)",
    )
    parser.add_argument(
        "--policy.device",
        dest="device",
        default="cuda",
        help="Device for inference (cuda, cpu, mps)",
    )
    parser.add_argument(
        "--policy.chunk_size",
        dest="chunk_size",
        type=int,
        help="Chunk size for action prediction",
    )
    parser.add_argument(
        "--policy.n_action_steps",
        dest="n_action_steps",
        type=int,
        help="Number of action steps per model invocation",
    )
    parser.add_argument(
        "--policy.num_steps",
        dest="num_steps",
        type=int,
        help="Number of decoding steps (for diffusion/VLA policies)",
    )
    parser.add_argument(
        "--policy.use_cache",
        dest="use_cache",
        type=lambda x: x.lower() == "true",
        help="Enable attention cache (true/false)",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable debug mode (send full error tracebacks to client)",
    )
    args = parser.parse_args()

    # 构建策略配置覆盖字典
    policy_kwargs = {}
    for key in ["chunk_size", "n_action_steps", "num_steps", "use_cache"]:
        value = getattr(args, key, None)
        if value is not None:
            policy_kwargs[key] = value

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        force=True,
    )

    server = LeRobotWebsocketPolicyServer(
        policy_path=args.policy_path,
        policy_type=args.policy_type,
        host=args.host,
        port=args.port,
        device=args.device,
        debug=args.debug,
        policy_kwargs=policy_kwargs if policy_kwargs else None,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
