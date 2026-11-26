"""测试真实工具在异常边界的副作用，以及进程被结束后的事务完整性。"""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from run_cli import ROOT, bootstrap

bootstrap()

from tau2.data_model.message import ToolCall, ToolMessage
from toolflow.commerce import CommerceEnvironment
import test_confirmation_flow as confirmation_tests


class BoundaryInterruptionTests(unittest.TestCase):
    """复用已走过真实核对单的状态，不直接注入授权。"""

    def setUp(self) -> None:
        confirmation_tests.ConfirmationFlowTests.setUp(self)

    def review(self) -> None:
        confirmation_tests.ConfirmationFlowTests.review(self)

    def records(self) -> list[dict]:
        return confirmation_tests.ConfirmationFlowTests.records(self)

    def test_interrupt_before_write_keeps_database_and_exit_record(self) -> None:
        self.review()
        before = self.runtime.environment.get_db_hash()
        with patch.object(self.runtime.environment, "get_response", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.runtime.run_turn("确认")
        self.runtime.close("operator_interrupt")
        self.assertEqual(self.runtime.environment.get_db_hash(), before)
        summary = json.loads((self.runtime.output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["stop_reason"], "operator_interrupt")
        self.assertTrue((self.runtime.output / "final_db.json").is_file())

    def test_committed_write_with_lost_response_is_not_retried(self) -> None:
        self.review()
        original = self.runtime.environment.get_response

        def lose_response(call: ToolCall) -> ToolMessage:
            original(call)
            raise TimeoutError("测试：写入已提交但响应丢失")

        with patch.object(self.runtime.environment, "get_response", side_effect=lose_response) as execute:
            message = self.runtime.run_turn("确认")
            self.assertEqual(execute.call_count, 1)
        self.assertIn("可能已经提交", message.content)
        self.assertEqual(self.runtime.state.status, "failed")
        self.assertEqual(self.runtime.state.stop_reason, "write_outcome_error")
        with self.assertRaises(ValueError):
            self.runtime.run_turn("确认")
        self.assertEqual(self.runtime.environment.tools.db.orders["#W2378156"].status, "exchange requested")
        self.assertFalse(any(row["event"] == "final_reply_fallback" for row in self.records()))

    def test_readback_transport_error_never_claims_success(self) -> None:
        self.review()
        original = self.runtime.environment.get_response

        def interrupt_readback(call: ToolCall) -> ToolMessage:
            if call.name == "get_order_details":
                raise OSError("测试：回读连接断开")
            return original(call)

        with patch.object(self.runtime.environment, "get_response", side_effect=interrupt_readback) as execute:
            message = self.runtime.run_turn("确认")
            self.assertEqual(execute.call_count, 2)
        self.assertIn("请勿重复", message.content)
        self.assertEqual(self.runtime.state.status, "failed")
        self.assertEqual(self.runtime.environment.tools.db.orders["#W2378156"].status, "exchange requested")
        self.assertFalse(any(row["event"] in {"final_reply_fallback", "readback_finished"} for row in self.records()))

    def test_model_timeout_before_any_write_preserves_database(self) -> None:
        before = self.runtime.environment.get_db_hash()
        with patch.object(self.runtime.model, "complete", side_effect=TimeoutError("测试：模型超时")):
            message = self.runtime.run_turn("查询我的订单")
        self.assertIn("本轮处理发生异常", message.content)
        self.assertNotIn("可能已经提交", message.content)
        self.assertEqual(self.runtime.state.status, "failed")
        self.assertEqual(self.runtime.environment.get_db_hash(), before)
        self.assertEqual(self.runtime.state.tool_calls, 0)


class ProcessTerminationTests(unittest.TestCase):
    """真正终止测试自建的子进程；不触碰正在运行的用户服务。"""

    def check_termination(self, position: str, expected_users: int) -> None:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            store, marker = root / "retail.sqlite3", root / "ready.txt"
            environment = CommerceEnvironment(store)
            before = len(environment.tools.db.users)
            with (root / "child.log").open("w", encoding="utf-8") as output:
                process = subprocess.Popen(
                    [sys.executable, "-X", "utf8", "-B", str(ROOT / "tests/interrupt_worker.py"),
                     str(store), str(marker), position],
                    cwd=ROOT, stdout=output, stderr=output,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                try:
                    deadline = time.monotonic() + 45
                    while not marker.exists() and process.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.05)
                    self.assertTrue(marker.exists(), "子进程未到达指定中断点，请检查 child.log")
                finally:
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=10)
            # SQLite 的事务上下文不会关闭连接，显式关闭后才能清理 Windows 临时库。
            with closing(sqlite3.connect(store)) as connection:
                self.assertEqual(connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM tool_receipts").fetchone()[0], expected_users)
            restored = CommerceEnvironment(store)
            self.assertEqual(len(restored.tools.db.users), before + expected_users)
            matches = [user for user in restored.tools.db.users.values() if user.email == "interrupt.test@example.invalid"]
            self.assertEqual(len(matches), expected_users)

    def test_kill_before_commit_rolls_back_data_and_receipt(self) -> None:
        self.check_termination("before_commit", 0)

    def test_kill_after_commit_keeps_data_and_receipt(self) -> None:
        self.check_termination("after_commit", 1)
