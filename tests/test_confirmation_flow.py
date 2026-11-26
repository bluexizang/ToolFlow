"""确认后确定执行的契约：先写入和回查，再请求模型措辞；不重复写入。"""

from __future__ import annotations

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from run_cli import bootstrap

bootstrap()

from tau2.domains.retail.environment import get_tasks
import test_langgraph as graph_tests
import test_commerce as commerce_tests


class ConfirmationFlowTests(unittest.TestCase):
    """只在模型传输边界使用离线回复，真实运行官方 Retail 工具。"""

    def setUp(self) -> None:
        graph_tests.LangGraphTests.setUp(self)
        task = next(task for task in get_tasks() if task.id == "0")
        self.actions = task.evaluation_criteria.actions
        self.approved = deepcopy(self.actions[4].arguments)

    def review(self) -> None:
        """通过真实查询和模型预检到达待确认点，不直接注入授权状态。"""
        action = self.actions[0]
        fixtures = [
            graph_tests.raw_call(action.name, action.arguments, "identity"),
            graph_tests.raw_call(
                "get_user_details", {"user_id": "yusuf_rossi_9620"}, "profile"
            ),
        ]
        fixtures += [
            graph_tests.raw_call(a.name, a.arguments, f"read{i}")
            for i, a in enumerate(self.actions[1:4])
        ]
        fixtures.append(
            graph_tests.raw_call("prepare_exchange", self.approved, "preview")
        )
        with patch.object(
            self.runtime.model,
            "complete",
            side_effect=[(raw, 0.01) for raw in fixtures],
        ):
            self.runtime.run_turn(
                "Yusuf Rossi 19122。订单 #W2378156：键盘换 clicky 青轴，全尺寸不变；"
                "RGB 没货可以无背光；黑色恒温器换 Google Assistant，黑色不变。用原信用卡退差价。"
            )
        self.assertIsNotNone(self.runtime.guard.pending)
        self.assertEqual(self.runtime.flow.next_nodes, ("wait_user",))

    def records(self) -> list[dict]:
        """读取实际事件，不从模型文字推断写入是否发生。"""
        path = self.runtime.output / "events.jsonl"
        return [
            json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
        ]

    def test_confirmation_executes_exact_plan_before_next_model_request(self) -> None:
        self.review()
        calls_before = self.runtime.state.model_calls

        def summarize(body: dict) -> tuple[dict, float]:
            """下一次模型请求必须发生在真实写入和回查之后。"""
            self.assertEqual(
                self.runtime.environment.tools.db.orders["#W2378156"].status,
                "exchange requested",
            )
            self.assertTrue(
                any(
                    r["event"] == "readback_finished"
                    and r["data"]["matches_write_result"]
                    for r in self.records()
                )
            )
            self.assertEqual(body["tool_choice"], "none")
            self.assertIn("ALREADY executed", body["messages"][-1]["content"])
            return (
                graph_tests.raw_text(
                    "已提交换货申请，差价退回 $16.63，模拟记录回查一致。"
                ),
                0.01,
            )

        with patch.object(
            self.runtime.model, "complete", side_effect=summarize
        ) as model, patch.object(
            self.runtime.environment,
            "get_response",
            wraps=self.runtime.environment.get_response,
        ) as execute:
            message = self.runtime.run_turn("确认")
            writes = [
                c.args[0]
                for c in execute.call_args_list
                if c.args[0].name == "exchange_delivered_order_items"
            ]
            self.assertEqual(len(writes), 1)
            self.assertEqual(writes[0].arguments, self.approved)
            self.assertTrue(writes[0].id.startswith("tf_confirmed_"))
            self.assertEqual(execute.call_count, 2)
            self.assertEqual(model.call_count, 1)
        self.assertIn("16.63", message.content)
        self.assertEqual(self.runtime.state.model_calls, calls_before + 1)
        self.assertIsNone(self.runtime.guard.pending)
        self.assertIsNone(self.runtime.guard.confirmed)
        assistant = [r for r in self.records() if r["event"] == "assistant_message"]
        self.assertTrue(
            any(r["data"]["source"] == "runtime_confirmation" for r in assistant)
        )
        self.assertEqual(assistant[-1]["data"]["source"], "model_postwrite")
        pending_ids: set[str] = set()
        for item in self.runtime.provider_history:
            pending_ids.update(call["id"] for call in item.get("tool_calls", []))
            if item["role"] == "tool":
                self.assertIn(item["tool_call_id"], pending_ids)
                pending_ids.remove(item["tool_call_id"])
        self.assertFalse(pending_ids)

    def test_rejection_invalidates_old_plan_without_writing(self) -> None:
        self.review()
        before = self.runtime.environment.get_db_hash()
        with patch.object(
            self.runtime.model,
            "complete",
            return_value=(
                graph_tests.raw_text("已撤销刚才的方案，没有提交换货申请。"),
                0.01,
            ),
        ), patch.object(self.runtime.environment, "get_response") as execute:
            self.runtime.run_turn("不要执行")
            self.runtime.run_turn("确认")
            execute.assert_not_called()
        self.assertEqual(self.runtime.environment.get_db_hash(), before)
        self.assertIsNone(self.runtime.guard.pending)
        self.assertIsNone(self.runtime.guard.confirmed)

    def test_qualified_confirmation_is_a_revision_not_approval(self) -> None:
        self.review()
        with patch.object(
            self.runtime.model,
            "complete",
            return_value=(
                graph_tests.raw_text("请说明希望修改的换货要求，我会重新核对方案。"),
                0.01,
            ),
        ), patch.object(self.runtime.environment, "get_response") as execute:
            self.runtime.run_turn("确认，但是恒温器改成白色")
            execute.assert_not_called()
        self.assertIsNone(self.runtime.guard.pending)
        self.assertFalse(
            any(r["event"] == "confirmed_call_created" for r in self.records())
        )

    def test_stale_confirmation_never_writes_without_fresh_review(self) -> None:
        self.review()
        self.runtime.environment.tools.db.orders["#W2378156"].address.city = "Changed"
        with patch.object(
            self.runtime.model,
            "complete",
            return_value=(
                graph_tests.raw_text("订单状态信息发生变化，请重新提供本次处理需求。"),
                0.01,
            ),
        ), patch.object(self.runtime.environment, "get_response") as execute:
            self.runtime.run_turn("确认")
            execute.assert_not_called()
        self.assertEqual(
            self.runtime.environment.tools.db.orders["#W2378156"].status, "delivered"
        )
        self.assertTrue(
            any(r["data"].get("code") == "STALE_CONFIRMATION" for r in self.records())
        )

    def test_model_cannot_change_or_repeat_write_during_final_reply(self) -> None:
        self.review()
        altered = {**self.approved, "payment_method_id": "invented"}
        with patch.object(
            self.runtime.model,
            "complete",
            return_value=(
                graph_tests.raw_call(
                    "exchange_delivered_order_items", altered, "bad-summary"
                ),
                0.01,
            ),
        ), patch.object(
            self.runtime.environment,
            "get_response",
            wraps=self.runtime.environment.get_response,
        ) as execute:
            message = self.runtime.run_turn("确认")
            self.assertEqual(execute.call_count, 2)
        self.assertIn("回查一致", message.content)
        self.assertEqual(self.runtime.state.status, "waiting_user")
        self.assertTrue(
            any(r["event"] == "final_reply_fallback" for r in self.records())
        )

    def test_failed_final_reply_keeps_success_and_never_retries_write(self) -> None:
        self.review()
        with patch.object(
            self.runtime.model,
            "complete",
            side_effect=RuntimeError("provider unavailable"),
        ), patch.object(
            self.runtime.environment,
            "get_response",
            wraps=self.runtime.environment.get_response,
        ) as execute:
            message = self.runtime.run_turn("确认")
            self.assertEqual(execute.call_count, 2)
        self.assertIn("回查一致", message.content)
        self.assertEqual(self.runtime.state.status, "waiting_user")
        self.assertIsNone(self.runtime.state.stop_reason)
        self.assertEqual(
            self.runtime.environment.tools.db.orders["#W2378156"].status,
            "exchange requested",
        )

    def test_model_budget_cannot_force_approved_action_to_be_regenerated(self) -> None:
        self.review()
        self.runtime.max_model_calls = self.runtime.state.model_calls
        with patch.object(self.runtime.model, "complete") as model:
            message = self.runtime.run_turn("确认")
            model.assert_not_called()
        self.assertIn("回查一致", message.content)
        self.assertEqual(
            self.runtime.environment.tools.db.orders["#W2378156"].status,
            "exchange requested",
        )

    def test_extended_registration_and_purchase_use_the_same_direct_path(self) -> None:
        """用户常用的扩展模式也经过真实确认、事务写入和回查。"""
        from pathlib import Path
        from run_cli import ROOT
        from toolflow.model import ModelConfig
        from toolflow.runtime import RetailRuntime

        runtime = RetailRuntime(
            ROOT,
            ModelConfig(),
            retail_mode="extended",
            store_path=Path(self.temp.name) / "retail.sqlite3",
            output_group=self.temp.name,
        )
        registration = commerce_tests.REGISTRATION
        with patch.object(
            runtime.model,
            "complete",
            return_value=(
                graph_tests.raw_call(
                    "prepare_registration", registration, "register-preview"
                ),
                0.01,
            ),
        ):
            runtime.run_turn("请注册 " + json.dumps(registration))
        with patch.object(
            runtime.model,
            "complete",
            return_value=(
                graph_tests.raw_text("模拟账号已创建，记录已回查一致。"),
                0.01,
            ),
        ) as model, patch.object(
            runtime.environment, "get_response", wraps=runtime.environment.get_response
        ) as execute:
            runtime.run_turn("确认")
            self.assertEqual(model.call_count, 1)
            self.assertEqual(
                [c.args[0].name for c in execute.call_args_list],
                ["register_account", "get_user_details"],
            )
        profile = runtime.guard.profile
        cart = {
            "user_id": profile["user_id"],
            "item_ids": [commerce_tests.ITEM] * 2,
            "payment_method_id": next(iter(profile["payment_methods"])),
        }
        fixtures = [
            graph_tests.raw_call("list_all_product_types", {}, "catalog"),
            graph_tests.raw_call(
                "get_product_details", {"product_id": commerce_tests.PRODUCT}, "product"
            ),
            graph_tests.raw_call("prepare_purchase", cart, "purchase-preview"),
        ]
        with patch.object(
            runtime.model, "complete", side_effect=[(r, 0.01) for r in fixtures]
        ):
            runtime.run_turn("买两个全尺寸 clicky 无背光键盘，用当前地址和测试卡。")
        with patch.object(
            runtime.model,
            "complete",
            return_value=(
                graph_tests.raw_text("模拟订单已创建，共两件，记录已回查一致。"),
                0.01,
            ),
        ) as model, patch.object(
            runtime.environment, "get_response", wraps=runtime.environment.get_response
        ) as execute:
            runtime.run_turn("确认")
            self.assertEqual(model.call_count, 1)
            self.assertEqual(
                [c.args[0].name for c in execute.call_args_list],
                ["place_order", "get_order_details"],
            )
        self.assertEqual(runtime.state.status, "waiting_user")
