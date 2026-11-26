"""扩展业务的跨实例幂等和原会话恢复，不调用真实模型。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from io import StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

from run_cli import ROOT, bootstrap

bootstrap()

from toolflow.commerce import CommerceEnvironment
from toolflow.model import ModelConfig
from toolflow.runtime import RetailRuntime
import test_commerce as commerce_tests
import test_langgraph as graph_tests


class DurableOperationTests(commerce_tests.CommerceFixture):
    """同一操作编号返回旧结果，新业务意图必须使用新编号。"""

    def test_purchase_after_reopen_and_changed_call_id_executes_once(self) -> None:
        user = self.register()
        args = self.cart(user)
        before = len(self.environment.tools.db.orders)
        first = self.environment.get_response(
            commerce_tests.proposal("place_order", args, "first-call"),
            operation_id="approved-purchase",
        )
        reopened = CommerceEnvironment(self.environment.store_path)
        # 故意给过期库哈希：已有回执必须先于库版本检查返回。
        reopened.expected_write_hash = "old-database-version"
        second = reopened.get_response(
            commerce_tests.proposal("place_order", args, "retry-call"),
            operation_id="approved-purchase",
        )
        self.assertEqual(first.content, second.content)
        self.assertEqual(second.id, "retry-call")
        self.assertEqual(len(reopened.tools.db.orders), before + 1)

    def test_same_operation_with_changed_arguments_is_rejected(self) -> None:
        user = self.register()
        args = self.cart(user)
        self.environment.get_response(
            commerce_tests.proposal("place_order", args), operation_id="one",
        )
        before = self.environment.get_db_hash()
        with self.assertRaisesRegex(ValueError, "different arguments"):
            self.environment.get_response(
                commerce_tests.proposal("place_order", {**args, "item_ids": []}),
                operation_id="one",
            )
        self.assertEqual(self.environment.get_db_hash(), before)

    def test_new_intent_with_same_arguments_creates_another_order(self) -> None:
        user = self.register()
        before = len(self.environment.tools.db.orders)
        orders = []
        for operation in ("first-purchase", "another-purchase"):
            result = self.environment.get_response(
                commerce_tests.proposal("place_order", self.cart(user)),
                operation_id=operation,
            )
            self.assertFalse(result.error, result.content)
            orders.append(json.loads(result.content)["order_id"])
        self.assertNotEqual(*orders)
        self.assertEqual(len(self.environment.tools.db.orders), before + 2)

    def test_concurrent_same_operation_has_one_side_effect(self) -> None:
        user = self.register()
        before = len(self.environment.tools.db.orders)
        peer = CommerceEnvironment(self.environment.store_path)

        def purchase(entry: tuple[int, CommerceEnvironment]):
            index, environment = entry
            return environment.get_response(
                commerce_tests.proposal("place_order", self.cart(user), str(index)),
                operation_id="shared-approved-purchase",
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(purchase, enumerate((self.environment, peer))))
        self.assertEqual(results[0].content, results[1].content)
        peer.refresh()
        self.assertEqual(len(peer.tools.db.orders), before + 1)


class SessionRecoveryTests(unittest.TestCase):
    """恢复同一编号、原历史、Guard 证据以及待执行图节点。"""

    def setUp(self) -> None:
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.path = Path(self.folder.name)
        self.group = str(self.path / "runs")
        self.runtime = RetailRuntime(
            ROOT, ModelConfig(), retail_mode="extended",
            store_path=self.path / "retail.sqlite3", output_group=self.group,
        )

    def review(self) -> None:
        raw = graph_tests.raw_call(
            "prepare_registration", commerce_tests.REGISTRATION, "preview",
        )
        with patch.object(self.runtime.model, "complete", return_value=(raw, .01)):
            self.runtime.run_turn("请注册 " + json.dumps(commerce_tests.REGISTRATION))

    def reopen(self) -> RetailRuntime:
        return RetailRuntime.resume(
            ROOT, self.runtime.state.run_id, output_group=self.group,
        )

    def test_waiting_confirmation_restores_same_run_and_operation(self) -> None:
        self.review()
        restored = self.reopen()
        self.assertEqual(restored.state.run_id, self.runtime.state.run_id)
        self.assertEqual(restored.output, self.runtime.output)
        self.assertEqual(restored.guard.pending, self.runtime.guard.pending)
        self.assertEqual(restored.provider_history, self.runtime.provider_history)
        with patch.object(restored.model, "complete") as model:
            self.assertIsNone(restored._get_flow().resume_pending())
            model.assert_not_called()
        with patch.object(restored.model, "complete", return_value=(graph_tests.raw_text("已注册。"), .01)):
            restored.run_turn("确认")
        self.assertTrue(restored.guard.user_id)
        self.assertEqual(restored.state.status, "waiting_user")

    def test_request_state_survives_snapshot_and_old_snapshot_is_rebuilt(self) -> None:
        self.review()
        order = self.runtime.environment.tools.db.orders["#W6390527"].model_dump()
        self.runtime.guard.orders[order["order_id"]] = order
        self.runtime.guard.receive("Exchange water bottle and desk lamp.")
        self.runtime.guard.receive("Only exchange the desk lamp. Don't exchange the water bottle.")
        expected = self.runtime.guard.requested_items(order)
        snapshot = self.runtime.export_snapshot()
        self.runtime.restore_snapshot(snapshot)
        self.assertEqual(self.runtime.guard.requested_items(order), expected)
        del snapshot["guard"]["exchange_intents"]
        self.runtime.restore_snapshot(snapshot)
        self.assertEqual(self.runtime.guard.requested_items(order), expected)

    def test_extended_has_readonly_return_and_cancellation_previews(self) -> None:
        from tau2.data_model.message import ToolCall
        for name, args in (
            ("find_user_id_by_name_zip", {"first_name": "Yusuf", "last_name": "Rossi", "zip": "19122"}),
            ("get_user_details", {"user_id": "yusuf_rossi_9620"}),
        ):
            call = ToolCall(id=name, name=name, arguments=args)
            self.runtime.guard.observe(call, self.runtime.environment.get_response(call))
        self.runtime.state.status = "running"
        with patch.object(self.runtime.model, "complete", return_value=(graph_tests.raw_text("请提供具体订单。"), .01)) as model:
            self.runtime._request()
        body = model.call_args.args[0]
        names = {schema["function"]["name"] for schema in body["tools"]}
        self.assertTrue({"prepare_return", "prepare_cancellation", "get_order_details"} <= names)
        self.assertTrue(any("Tools available for THIS request" in (m.get("content") or "") for m in body["messages"]))

    def test_interrupt_after_commit_resumes_from_receipt(self) -> None:
        self.review()
        original = self.runtime.environment.get_response

        def commit_then_interrupt(call, **kwargs):
            original(call, **kwargs)
            raise KeyboardInterrupt

        with patch.object(self.runtime.environment, "get_response", side_effect=commit_then_interrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.runtime.run_turn("确认")
        restored = self.reopen()
        self.assertEqual(restored.flow.next_nodes, ("execute",))
        with patch.object(restored.environment, "make_tool_call", wraps=restored.environment.make_tool_call) as actual:
            with patch.object(restored.model, "complete", return_value=(graph_tests.raw_text("已注册。"), .01)):
                restored.flow.resume_pending()
        # 只允许回读；register_account 不能再次执行。
        self.assertEqual([call.args[0] for call in actual.call_args_list], ["get_user_details"])
        self.assertEqual(restored.state.status, "waiting_user")
        self.assertTrue(restored.guard.user_id)

        events = [json.loads(line) for line in
                  (restored.output / "events.jsonl").read_text("utf-8").splitlines()]
        self.assertEqual(sum(event["event"] == "operation_receipt_reused"
                             for event in events), 1)

    def test_interrupted_before_commit_preserves_approval_but_checks_version(self) -> None:
        self.review()
        with patch.object(self.runtime.environment, "get_response", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.runtime.run_turn("确认")
        # 另一个会话改变数据库，旧批准必须失效。
        peer = CommerceEnvironment(self.runtime.environment.store_path)
        peer.get_response(commerce_tests.proposal(
            "register_account", {**commerce_tests.REGISTRATION,
                                 "email": "other@example.invalid"}, "other",
        ))
        restored = self.reopen()
        with patch.object(restored.model, "complete", return_value=(graph_tests.raw_text("状态已变化，请重新核对。"), .01)):
            restored.flow.resume_pending()
        emails = [user.email for user in restored.environment.tools.db.users.values()]
        self.assertNotIn(commerce_tests.REGISTRATION["email"], emails)

    def test_invalid_run_id_does_not_read_arbitrary_paths(self) -> None:
        with self.assertRaises(ValueError):
            RetailRuntime.resume(ROOT, "../outside", output_group=self.group)

    def test_running_session_cannot_be_restored_concurrently(self) -> None:
        self.review()
        with self.runtime.flow.execution_lock():
            with self.assertRaisesRegex(ValueError, "仍在执行"):
                self.reopen()

    def test_stale_restored_copy_cannot_overwrite_newer_checkpoint(self) -> None:
        self.review()
        first, stale = self.reopen(), self.reopen()
        with patch.object(first.model, "complete", return_value=(graph_tests.raw_text("好的，请告诉我下一步需求。"), .01)):
            first.run_turn("不注册了")
        before = first.environment.get_db_hash()
        with self.assertRaisesRegex(ValueError, "其他进程更新"):
            stale.run_turn("确认")
        self.assertEqual(first.environment.get_db_hash(), before)

    def test_cli_resume_uses_original_session(self) -> None:
        import run_cli
        self.review()
        original_resume = RetailRuntime.resume
        original_id = self.runtime.state.run_id
        with patch.object(RetailRuntime, "resume", side_effect=lambda project, run_id: original_resume(project, run_id, output_group=self.group)) as resume:
            with patch("sys.argv", ["run_cli.py", "--resume", original_id]):
                with patch("toolflow.console.read_user_input", return_value="/finish"), patch("toolflow.local_server.LocalServer.ensure_ready"), patch("sys.stdout", new_callable=StringIO) as output:
                    self.assertEqual(run_cli.main(), 0)
        resume.assert_called_once_with(ROOT, original_id)
        self.assertIn(original_id, output.getvalue())

    def check_process_recovery(self, position: str) -> None:
        marker = self.path / "ready.txt"
        store = self.path / "process.sqlite3"
        with (self.path / "child.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                [sys.executable, "-X", "utf8", "-B",
                 str(ROOT / "tests/interrupt_worker.py"),
                 str(store), str(marker), position],
                cwd=ROOT, stdout=log, stderr=log,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            try:
                deadline = time.monotonic() + 60
                while not marker.exists() and process.poll() is None:
                    if time.monotonic() > deadline:
                        break
                    time.sleep(.05)
                self.assertTrue(marker.exists(), "未到达指定中断点")
            finally:
                if process.poll() is None:
                    process.kill()
                process.wait(timeout=10)
        run_id = (self.path / "run_id.txt").read_text("utf-8")
        restored = RetailRuntime.resume(
            ROOT, run_id, output_group=str(self.path / "sessions"),
        )
        with patch.object(restored.environment, "make_tool_call", wraps=restored.environment.make_tool_call) as actual:
            with patch.object(restored.model, "complete", return_value=(graph_tests.raw_text("已注册。"), .01)):
                restored.flow.resume_pending()
        names = [call.args[0] for call in actual.call_args_list]
        expected = (["register_account", "get_user_details"]
                    if position == "graph_before_write" else ["get_user_details"])
        self.assertEqual(names, expected)
        self.assertEqual(restored.state.run_id, run_id)
        self.assertEqual(restored.state.status, "waiting_user")
        self.assertEqual(restored.flow.next_nodes, ("wait_user",))
        self.assertTrue(restored.guard.user_id)

    def test_killed_after_approval_resumes_same_write_once(self) -> None:
        self.check_process_recovery("graph_before_write")

    def test_killed_after_commit_only_reads_saved_receipt(self) -> None:
        self.check_process_recovery("graph_after_commit")
