"""仅供中断测试启动的子进程，不接入模型或用户的持久业务库。"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
import time
from typing import Iterator
import sqlite3

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from run_cli import bootstrap

bootstrap()

from tau2.data_model.message import ToolCall, ToolMessage
from toolflow.commerce import CommerceEnvironment


def graph_worker(store: Path, marker: Path, position: str) -> None:
    """在批准后的真实图执行节点中停住，供父进程测试原图恢复。"""
    import json
    from unittest.mock import patch
    from toolflow.model import ModelConfig
    from toolflow.runtime import RetailRuntime
    sys.path.insert(0, str(Path(__file__).parent))
    import test_commerce as commerce_tests
    import test_langgraph as graph_tests

    runtime = RetailRuntime(
        Path(__file__).resolve().parents[1], ModelConfig(),
        retail_mode="extended", store_path=store,
        output_group=str(marker.parent / "sessions"),
    )
    (marker.parent / "run_id.txt").write_text(runtime.state.run_id, "utf-8")
    fixture = graph_tests.raw_call(
        "prepare_registration", commerce_tests.REGISTRATION, "preview",
    )
    with patch.object(runtime.model, "complete", return_value=(fixture, .01)):
        runtime.run_turn("请注册 " + json.dumps(commerce_tests.REGISTRATION))
    original = runtime.environment.get_response

    def stop() -> None:
        marker.write_text(position, "utf-8")
        while True:
            time.sleep(.1)

    def execute(call: ToolCall, **kwargs: str) -> ToolMessage:
        if position == "graph_before_write":
            stop()
        response = original(call, **kwargs)
        stop()
        return response

    with patch.object(runtime.environment, "get_response", side_effect=execute):
        runtime.run_turn("确认")


def main() -> None:
    """在真实事务提交前或提交后停住，由父进程强制结束。"""
    store, marker, position = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
    if position.startswith("graph_"):
        graph_worker(store, marker, position)
        return
    environment = CommerceEnvironment(store)
    original_connect = environment.connect

    def wait_for_termination() -> None:
        marker.write_text(position, encoding="utf-8")
        while True:
            time.sleep(0.1)

    @contextmanager
    def interrupted_connection() -> Iterator[sqlite3.Connection]:
        with original_connect() as connection:
            yield connection
            # SQL 已执行，但尚未退出原连接的事务上下文，因此尚未提交。
            if position == "before_commit":
                wait_for_termination()

    environment.connect = interrupted_connection
    response = environment.get_response(ToolCall(
        id="interrupt-registration", name="register_account",
        arguments={
            "first_name": "Interrupt", "last_name": "Test",
            "email": "interrupt.test@example.invalid", "address1": "12 Test St",
            "address2": "", "city": "Boston", "state": "MA",
            "country": "USA", "zip": "02108",
        },
    ))
    if response.error:
        raise RuntimeError(response.content)
    wait_for_termination()


if __name__ == "__main__":
    main()
