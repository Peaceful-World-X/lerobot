# Copyright 2025 The HuggingFace Inc. team. All rights reserved.
#
# OpenPI-compatible WebSocket policy server. Clients use openpi_client.WebsocketClientPolicy(host, port).
#
# Usage:
#   python -m lerobot.serving.websocket_policy_server \
#     --host=0.0.0.0 --port=8000 \
#     --policy.path=/path/to/pretrained_model
#
# Client (on robot machine): pip install openpi-client, then:
#   from openpi_client import websocket_client_policy
#   client = websocket_client_policy.WebsocketClientPolicy(host="<server_ip>", port=8000)
#   action_chunk = client.infer(observation)["actions"]

import asyncio
import logging
import os
import time
from datetime import datetime, timezone
from pathlib import Path

# Maximize CPU utilization (set before importing torch/numpy).
_num_cores = os.cpu_count() or 10
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, str(_num_cores))

import numpy as np
import torch

torch.set_num_threads(_num_cores)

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
    out = {}
    for k, v in batch.items():
        if isinstance(v, np.ndarray):
            out[k] = torch.from_numpy(v)
        else:
            out[k] = v
    return out


class LeRobotWebsocketPolicyServer:
    """WebSocket server that speaks OpenPI protocol and runs a LeRobot policy (e.g. SmolVLA)."""

    def __init__(
        self,
        policy_path: str | Path,
        policy_type: str = "smolvla",
        host: str = "0.0.0.0",
        port: int = 8000,
        device: str = "cuda",
        obs_key_map: dict[str, str] | None = None,
        policy_num_steps: int | None = None,
        policy_chunk_size: int | None = None,
        policy_n_action_steps: int | None = None,
        policy_use_cache: bool | None = None,
        policy_seed: int | None = 42,
    ):
        policy_path = Path(policy_path)
        if not policy_path.is_dir():
            raise FileNotFoundError(f"Policy path not a directory: {policy_path}")
        self._policy_path = policy_path
        self._policy_type = policy_type
        self._host = host
        self._port = port
        self._device = device
        self._obs_key_map = obs_key_map or DEFAULT_OBS_KEY_MAP

        policy_cls = get_policy_class(policy_type)
        self._policy = policy_cls.from_pretrained(str(policy_path))
        cfg = self._policy.config
        if policy_num_steps is not None and hasattr(cfg, "num_steps"):
            cfg.num_steps = policy_num_steps
        if policy_chunk_size is not None and hasattr(cfg, "chunk_size"):
            cfg.chunk_size = policy_chunk_size
        if policy_n_action_steps is not None and hasattr(cfg, "n_action_steps"):
            cfg.n_action_steps = policy_n_action_steps
        if policy_use_cache is not None and hasattr(cfg, "use_cache"):
            cfg.use_cache = policy_use_cache
        self._policy.to(device)
        self._policy.eval()
        # VLM may stay on CPU when loaded with device_map="auto"; use its device for batch
        self._model_device = device
        if hasattr(self._policy, "model") and hasattr(self._policy.model, "vlm_with_expert"):
            try:
                vlm = self._policy.model.vlm_with_expert.vlm
                self._model_device = next(vlm.parameters()).device
            except StopIteration:
                pass
        self._policy.config.device = str(self._model_device)
        # Inference speed: cudnn.benchmark + TF32 matmul (Ampere+) when using CUDA
        _device_type = getattr(self._model_device, "type", None) or str(self._model_device)
        if _device_type == "cuda":
            torch.backends.cudnn.benchmark = True
            if hasattr(torch, "set_float32_matmul_precision"):
                torch.set_float32_matmul_precision("high")
        self._non_blocking = "cuda" in _device_type
        self._preprocessor, self._postprocessor = make_pre_post_processors(
            self._policy.config,
            pretrained_path=str(policy_path),
        )
        self._metadata = {"policy_type": policy_type, "policy_path": str(policy_path)}
        self._packer = Packer()
        self._infer_seed = policy_seed

    def _infer(self, obs: dict) -> dict:
        """Run one inference step. obs is client-style dict (numpy arrays + prompt)."""
        batch = _obs_client_to_batch(obs, self._obs_key_map)
        batch = _batch_numpy_to_torch(batch)
        batch = self._preprocessor(batch)
        # Move batch to model device (non_blocking=True on CUDA for overlap)
        for key in batch:
            if isinstance(batch[key], torch.Tensor):
                batch[key] = batch[key].to(self._model_device, non_blocking=self._non_blocking)
        _seed = self._infer_seed
        torch.manual_seed(_seed)
        np.random.seed(_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(_seed)
        with torch.inference_mode():
            action_chunk = self._policy.predict_action_chunk(batch)
        action_chunk = self._postprocessor(action_chunk)
        if isinstance(action_chunk, torch.Tensor):
            arr = action_chunk.cpu().numpy()
        elif isinstance(action_chunk, dict) and ACTION in action_chunk:
            arr = action_chunk[ACTION].cpu().numpy()
        else:
            raise TypeError(f"Unexpected postprocessor output: {type(action_chunk)}")
        if arr.ndim == 3:
            arr = arr[0]
        return {"actions": arr}

    async def _handler(self, websocket):
        remote = getattr(websocket, "remote_address", "?")
        logger.info("Connection from %s opened", remote)
        await websocket.send(self._packer.pack(self._metadata))
        prev_total_time = None
        request_id = 0
        while True:
            try:
                start_time = time.monotonic()
                raw = await websocket.recv()
                obs = unpackb(raw)
                if not isinstance(obs, dict):
                    raise TypeError(f"Expected observation dict, got {type(obs)}")
                request_id += 1
                infer_start = time.monotonic()
                action = await asyncio.to_thread(self._infer, obs)
                infer_ms = (time.monotonic() - infer_start) * 1000
                action["server_timing"] = {"infer_ms": infer_ms}
                if prev_total_time is not None:
                    action["server_timing"]["prev_total_ms"] = prev_total_time * 1000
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
                # Client disconnected without close frame (e.g. browser/tab closed, network drop)
                try:
                    import websockets.exceptions as ws_exc
                    if isinstance(e, ws_exc.ConnectionClosed):
                        logger.info("Connection closed by client")
                        break
                except ImportError:
                    pass
                logger.exception("Inference error: %s", e)
                try:
                    await websocket.send(str(e))
                except Exception:
                    pass
                raise

    async def run(self):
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
        ) as server:
            logger.info("LeRobot WebSocket policy server on %s:%s (OpenPI protocol)", self._host, self._port)
            await server.serve_forever()

    def serve_forever(self) -> None:
        asyncio.run(self.run())


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="LeRobot WebSocket policy server (OpenPI protocol)")
    parser.add_argument("--host", default="0.0.0.0", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default 8000)")
    parser.add_argument("--policy.path", dest="policy_path", required=True, help="Path to pretrained_model dir")
    parser.add_argument("--policy.type", dest="policy_type", default="smolvla", help="Policy type")
    parser.add_argument("--policy.device", dest="device", default="cuda", help="Device for inference")
    parser.add_argument("--policy.num_steps", dest="policy_num_steps", type=int, default=None, help="SmolVLA: number of diffusion steps")
    parser.add_argument("--policy.chunk_size", dest="policy_chunk_size", type=int, default=None, help="SmolVLA: action chunk size")
    parser.add_argument("--policy.n_action_steps", dest="policy_n_action_steps", type=int, default=None, help="SmolVLA: number of action steps")
    parser.add_argument("--policy.use_cache", dest="policy_use_cache", type=lambda x: x.lower() == "true", default=None, help="SmolVLA: use KV cache (true/false)")
    parser.add_argument("--policy.seed", dest="policy_seed", type=int, default=42, help="Random seed for deterministic inference (default 42)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, force=True)
    server = LeRobotWebsocketPolicyServer(
        policy_path=args.policy_path,
        policy_type=args.policy_type,
        host=args.host,
        port=args.port,
        device=args.device,
        policy_num_steps=args.policy_num_steps,
        policy_chunk_size=args.policy_chunk_size,
        policy_n_action_steps=args.policy_n_action_steps,
        policy_use_cache=args.policy_use_cache,
        policy_seed=args.policy_seed,
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
