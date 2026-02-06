from lerobot.async_inference.configs import PolicyServerConfig
from lerobot.async_inference.policy_server import serve


def main():
    host = ...  # 类似 "127.0.0.1" 如果您要暴露到 localhost
    port = ...  # 类似 8080

    config = PolicyServerConfig(
        host=host,
        port=port,
    )
    serve(config)


if __name__ == "__main__":
    main()
