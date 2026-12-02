import os
from pathlib import Path

from dotenv import load_dotenv


if __name__ == "__main__":
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    missing = [name for name in ("APP_TOKEN", "LLM_BASE_URL") if not os.getenv(name)]
    if missing:
        raise SystemExit(f"请先在 backend/.env 或环境变量中配置：{', '.join(missing)}")

    from agent.base_agent import Agent

    response = Agent()("中国的首都在哪里？")
    print(response)
