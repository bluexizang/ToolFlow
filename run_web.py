"""启动 ToolFlow 客服工作台与独立竞态实验室。"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def bootstrap() -> None:
    if sys.version_info < (3, 10):
        raise RuntimeError("ToolFlow 需要 Python 3.10 及以上版本")
    deps = ROOT / ".deps"
    if deps.is_dir():
        sys.path.insert(0, str(deps))
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)


def main() -> int:
    bootstrap()
    from toolflow.drafter import DrafterConfig
    from toolflow.engine import AfterSalesEngine
    from toolflow.seed import seed_demo_data
    from toolflow.store import Store
    from toolflow.web import WorkbenchServer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--host", choices=["127.0.0.1", "localhost"], default="127.0.0.1"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--db", type=Path, default=ROOT / "state/after_sales.sqlite3")
    parser.add_argument("--no-seed", action="store_true", help="不在空库写入演示工单")
    parser.add_argument("--offline", action="store_true", help="强制离线，不访问云模型")
    args = parser.parse_args()

    store = Store(args.db)
    engine = AfterSalesEngine(store)
    if not args.no_seed and seed_demo_data(store, engine):
        print(f"已初始化演示数据：{args.db}")

    server = WorkbenchServer(
        args.host,
        args.port,
        engine,
        drafter_config=DrafterConfig() if args.offline else None,
    )
    print(f"ToolFlow 客服工作台已启动：http://{args.host}:{server.server_port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n服务已停止")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
