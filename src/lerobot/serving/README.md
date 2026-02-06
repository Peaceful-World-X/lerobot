# LeRobot Serving Infrastructure

LeRobot 策略服务模块，提供 WebSocket 接口用于远程策略推理。

## 功能特性

- 🔌 **OpenPI 协议兼容**：使用 `openpi-client` 库即可连接
- 🤖 **支持所有策略**：SmolVLA、ACT、Diffusion、Pi0、Groot 等
- 🚀 **简单部署**：单命令启动服务器
- 🌐 **远程推理**：服务器端高性能 GPU + 客户端轻量级通信
- 🔄 **自动格式转换**：支持 OpenPI 和 LeRobot 两种观测格式
- 🏥 **健康检查**：内置 `/healthz` 端点，方便 Kubernetes 部署
- 🐛 **调试模式**：可选的详细错误堆栈信息

## 快速开始

### 安装

```bash
pip install websockets msgpack msgpack-numpy
```

### 启动服务器

**基础启动：**
```bash
lerobot-serve-policy \
  --policy.path=lerobot/smolvla_base \
  --policy.type=smolvla \
  --host=0.0.0.0 \
  --port=8000
```

**自定义推理参数：**
```bash
lerobot-serve-policy \
  --policy.path=/path/to/pretrained_model \
  --policy.type=smolvla \
  --host=0.0.0.0 \
  --port=8011 \
  --policy.device=mps \
  --policy.num_steps=6 \
  --policy.chunk_size=8 \
  --policy.n_action_steps=10 \
  --policy.use_cache=true
```

### 客户端连接

```python
# 安装客户端（机器人端）
pip install openpi-client

# 连接并推理
from openpi_client import websocket_client_policy

client = websocket_client_policy.WebsocketClientPolicy(
    host="192.168.1.100",
    port=8000
)

observation = {
    "observation/image": img,
    "observation/state": state,
    "prompt": "Pick up the cube"
}

action_chunk = client.infer(observation)["actions"]
```

### 健康检查（Kubernetes 部署）

服务器提供 HTTP 健康检查端点：

```bash
# 检查服务器是否就绪
curl http://localhost:8000/healthz
# 返回: OK

# Kubernetes 配置示例
livenessProbe:
  httpGet:
    path: /healthz
    port: 8000
  initialDelaySeconds: 30
  periodSeconds: 10
```

### 调试模式

开发或调试时，启用 `--debug` 获取详细错误信息：

```bash
lerobot-serve-policy \
  --policy.path=./model \
  --policy.type=smolvla \
  --debug  # 向客户端发送完整堆栈信息
```

⚠️ **生产环境不建议启用 debug 模式**，避免泄露服务器内部信息。

## 模块组成

### `websocket_policy_server.py`

WebSocket 服务器实现，提供：
- `LeRobotWebsocketPolicyServer`：主服务器类
- 观测格式转换（OpenPI ↔ LeRobot）
- 异步 WebSocket 处理
- 性能统计和日志
- 健康检查端点（`/healthz`）
- 可选的详细错误报告（debug 模式）

### `msgpack_numpy.py`

NumPy 数组的 msgpack 序列化支持，兼容 `openpi-client`。

### `__init__.py`

模块导出，提供简洁的 API。

## 观测格式

服务器自动处理两种格式：

### OpenPI 格式（推荐）

```python
{
    "observation/image": np.uint8[H, W, C],           # 主相机
    "observation/wrist_image": np.uint8[H, W, C],     # 手腕相机
    "observation/state": np.float32[D],               # 关节状态
    "prompt": str                                     # 任务描述
}
```

### LeRobot 格式

```python
{
    "observation.images.camera1": torch.float32[C, H, W],  # 范围 [0, 1]
    "observation.images.camera2": torch.float32[C, H, W],
    "observation.state": torch.float32[D],
    "task": str                                            # 以 \n 结尾
}
```

服务器会自动：
- 检测格式并转换
- 添加批次维度
- uint8 → float32 归一化
- HWC → CHW 转置

## 键名映射

| OpenPI 客户端键 | LeRobot 策略键 |
|----------------|----------------|
| `observation/image` | `observation.images.camera1` |
| `observation/exterior_image_1_left` | `observation.images.camera1` |
| `observation/wrist_image` | `observation.images.camera2` |
| `observation/wrist_image_left` | `observation.images.camera2` |
| `observation/state` | `observation.state` |
| `observation/joint_position` | `observation.state` |
| `prompt` | `task` |

可通过 `obs_key_map` 参数自定义映射。

## 性能优化

### 服务器端
- 使用高性能 GPU（`--policy.device=cuda`）
- 启用混合精度推理（部分策略支持）
- 批处理推理（batch_size > 1）

### 客户端端
- 图像在客户端 resize（`image_tools.resize_with_pad`）
- 使用 uint8 格式传输（减少约 4x 带宽）
- 增加 open_loop_horizon（减少请求频率）

### 网络
- 使用有线以太网
- 建议千兆网络（30Hz 双相机约需 9MB/s）

## 与其他方案对比

| 特性 | WebSocket 服务器 | Async Inference | OpenPI 服务器 |
|-----|-----------------|-----------------|--------------|
| 协议 | WebSocket | gRPC | WebSocket |
| 策略支持 | 所有 LeRobot | 所有 LeRobot | π₀ 专用 |
| 客户端 | openpi-client | lerobot[async] | openpi-client |
| 动作聚合 | 手动 | 自动 | 手动 |
| 复杂度 | 简单 | 中等 | 简单 |
| 零空闲帧 | 否 | 是 | 否 |

## 相关文档

- [Guide.md 第7节](../../Guide.md#7lerobot-serve-policy---websocket-策略服务器兼容-openpi-协议)
- [lerobot_serve_policy.py](../scripts/lerobot_serve_policy.py)
- [OpenPI 文档](https://github.com/Physical-Intelligence/openpi)
- [Async Inference](../async_inference/)

## 示例

完整示例见：
- [examples/simple_client/](../../../examples/simple_client/)（如果存在）
- [Guide.md](../../Guide.md)

## License

Apache License 2.0
