"""用协议级模型回放验证查询权限、跨轮状态、后端报价和失败边界。"""

from __future__ import annotations

import json
import tempfile
import unittest
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx

from toolflow import AfterSalesEngine, CatalogChange, Sandbox, Store, WorkbenchError
from toolflow.conversation import CustomerScope
from toolflow.seed import seed_demo_data
from toolflow_support import CustomerServiceAgent, DrafterConfig

Row = dict[str, Any]


def call(name: str, key: str, **args: Any) -> Row:
    """构造一条原生函数调用。"""
    return {
        "type": "function",
        "id": key,
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def answer(**content: Any) -> Row:
    """模拟一条完整的模型回复。"""
    return {"content": json.dumps(content, ensure_ascii=False)}


def fixed(message: Row) -> Callable[[Row], Row]:
    """为当前子用例绑定模型响应。"""
    return lambda _: message


class ModelToolTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name) / "tools.db")
        self.engine = AfterSalesEngine(self.store)
        seed_demo_data(self.store, self.engine)
        self.tid = "TK-1003"
        self.detail = self.engine.get_ticket_detail(self.tid)
        self.item_id = self.detail["order"]["items"][1]["id"]

    def agent(self, step: Callable[[Row], Row], **options: Any) -> CustomerServiceAgent:
        """模拟远端协议，真实调用 SDK、商家引擎和数据库。"""

        def transport(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            self.assertEqual(request.url.path, "/v1/chat/completions")
            message = step(body)
            return httpx.Response(200, json={"choices": [{"message": message}]})

        return CustomerServiceAgent(
            self.engine,
            DrafterConfig(
                base_url="http://localhost/v1", model="test", max_retries=0, **options
            ),
            transport=httpx.MockTransport(transport),
        )

    def test_model_selects_reads_then_backend_reprices(self) -> None:
        self.engine.add_message(self.tid, "仅限内部查看", role="agent")
        self.engine.add_message(self.tid, "您想换哪个颜色？", role="reply")
        text = "如果可以的话，台灯换成深空灰，差价多少？"
        before = self.engine.add_message(self.tid, text)
        history: list[Row] = []

        def step(body: Row) -> Row:
            self.assertEqual(body["tool_choice"], "auto")
            self.assertEqual(
                {t["function"]["name"] for t in body["tools"]},
                {"get_order", "list_variants", "get_service_progress"},
            )
            messages = body["messages"]
            payload = json.dumps(messages, ensure_ascii=False)
            for secret in (
                "仅限内部查看",
                "shipping_address",
                "customer_id",
                "C-103",
                "params_hash",
                "13700001122",
                "陈明浩",
                "idempotency_key",
            ):
                self.assertNotIn(secret, payload)
            self.assertEqual(self.engine.get_ticket_detail(self.tid), before)
            history.append(body)
            if len(history) == 1:
                self.assertNotIn("SKU-LMP", payload)
                self.assertIn("您想换哪个颜色", payload)
                self.assertIn(text, payload)
                return {
                    "content": None,
                    "tool_calls": [
                        call("get_service_progress", "a"),
                        call("get_order", "b"),
                    ],
                }
            if len(history) == 2:
                self.assertEqual(
                    [m["role"] for m in messages[-3:]], ["assistant", "tool", "tool"]
                )
                self.assertEqual([m["tool_call_id"] for m in messages[-2:]], ["a", "b"])
                order = json.loads(messages[-1]["content"])
                lamp = next(i for i in order["items"] if i["sku_id"] == "SKU-LMP-WHT")
                self.assertEqual(lamp["qty_remaining"], 1)
                return {
                    "tool_calls": [
                        call("list_variants", "c", order_item_id=lamp["order_item_id"])
                    ]
                }
            self.assertEqual(messages[-1]["tool_call_id"], "c")
            variants = json.loads(messages[-1]["content"])["variants"]
            self.assertEqual(
                {v["sku_id"] for v in variants}, {"SKU-LMP-GRY", "SKU-LMP-WHT"}
            )
            target = next(v for v in variants if v["variant_label"] == "深空灰")
            self.assertEqual(target["unit_price_cents"], 27900)
            Sandbox(self.store).change_sku(
                "SKU-LMP-GRY",
                CatalogChange(
                    event_id="raise", expected_version=1, unit_price_cents=29900
                ),
            )
            return answer(
                action="exchange_items",
                items=[
                    {
                        "order_item_id": self.item_id,
                        "qty": 1,
                        "new_sku_id": target["sku_id"],
                    }
                ],
                reason="补款一元",
            )

        with patch.object(
            self.engine, "available_variants", wraps=self.engine.available_variants
        ) as variants:
            result = self.agent(step).plan(self.tid)
            variants.assert_called_once_with(self.detail["order"]["order_id"])
        self.assertEqual(
            result["tools_used"], ["get_service_progress", "get_order", "list_variants"]
        )
        self.assertEqual(result["ticket"]["revision"], before["ticket"]["revision"] + 1)
        self.assertEqual(result["active_proposal"]["computed_charge_cents"], 4000)
        self.assertIn("¥40.00", result["reply"]["message"])
        self.assertIn("深空灰", result["reply"]["message"])
        self.assertNotIn("一元", result["reply"]["message"])
        self.assertEqual(
            self.engine.get_ticket_detail(self.tid)["reply"], result["reply"]
        )
        self.assertFalse(result["ledger"])
        self.assertFalse(result["advice"])

    def test_no_semantic_interception_or_spec_prefetch(self) -> None:
        for text in (
            "订单发了吗？如果没发帮我取消",
            "我不想取消订单了，帮我换成黑色",
            "如果可以的话，帮我换成黑色",
            "不用退了，帮我换一个新的",
            "怎么退货？我现在就要申请退款",
            "先别操作",
        ):
            with (
                self.subTest(text=text),
                patch.object(self.engine, "available_variants") as read,
            ):
                self.engine.add_message(self.tid, text)

                def clarify(body: Row, text: str = text) -> Row:
                    conversation = json.loads(body["messages"][-1]["content"])[
                        "conversation"
                    ]
                    self.assertEqual(conversation[-1]["content"], text)
                    return answer(action="clarify", message="请确认商品。")

                result = self.agent(clarify).plan(self.tid)
                self.assertEqual(result["reply"]["source"], "llm")
                self.assertFalse(result["tools_used"])
                read.assert_not_called()

    def test_only_whitelisted_scoped_arguments(self) -> None:
        for request in (
            call("execute_proposal", "a"),
            call("calculator", "b"),
            call("get_order", "c", customer_id="C-101"),
            call("list_variants", "d", order_item_id=100000),
            call("list_variants", "e", order_item_id=True),
            call("get_order", "f", order_id="other"),
        ):
            with (
                self.subTest(request=request),
                patch.object(self.engine, "available_variants") as read,
            ):
                with self.assertRaises(WorkbenchError) as caught:
                    self.agent(fixed({"tool_calls": [request]})).plan(self.tid)
                self.assertIn(
                    caught.exception.code,
                    {"TOOL_DENIED", "TOOL_SCOPE", "INVALID_LLM_DRAFT"},
                )
                read.assert_not_called()
                self.assertEqual(self.engine.get_ticket_detail(self.tid), self.detail)

    def test_loop_and_duplicate_call_ids_fail_closed(self) -> None:
        for limit, requests in [
            ({"max_tool_rounds": 1}, [call("get_order", "x")]),
            ({"max_tool_calls": 1}, [call("get_order", "a"), call("get_order", "b")]),
            ({}, [call("get_order", "a"), call("get_service_progress", "a")]),
        ]:
            with self.subTest(limit=limit), self.assertRaises(WorkbenchError) as caught:
                self.agent(fixed({"tool_calls": requests}), **limit).plan(self.tid)
            self.assertEqual(
                caught.exception.code, "TOOL_LIMIT" if limit else "INVALID_LLM_DRAFT"
            )
            self.assertEqual(self.engine.get_ticket_detail(self.tid), self.detail)

    def test_customer_changes_mind_during_tool_loop(self) -> None:
        scope = CustomerScope.from_case(self.detail)
        self.engine = AfterSalesEngine(self.store, customer=scope)

        def step(body: Row) -> Row:
            if len(body["messages"]) == 2:
                return {"tool_calls": [call("get_order", "query")]}
            self.engine.add_message(self.tid, "不要换了")
            return answer(action="answer", message="过期回复")

        with self.assertRaises(WorkbenchError) as caught:
            self.agent(step).plan(self.tid)
        self.assertEqual(caught.exception.code, "STALE_CONTEXT")
        case = self.engine.get_ticket_detail(self.tid)
        self.assertIsNone(case["active_proposal"])
        self.assertEqual(case["messages"][-1]["content"], "不要换了")

    def test_failed_model_never_falls_back(self) -> None:
        def offline(_: Row) -> Row:
            raise httpx.ConnectTimeout("timeout")

        with self.assertRaises(WorkbenchError) as caught:
            self.agent(offline).plan(self.tid)
        self.assertEqual(caught.exception.code, "LLM_UNAVAILABLE")
        self.assertEqual(self.engine.get_ticket_detail(self.tid), self.detail)

    def test_partial_configuration_and_truncated_json_fail_closed(self) -> None:
        partial = CustomerServiceAgent(self.engine, DrafterConfig(model="test"))
        with self.assertRaises(WorkbenchError) as caught:
            partial.plan(self.tid)
        self.assertEqual(caught.exception.code, "LLM_CONFIG")
        for message in (
            {"content": "{"},
            {"refusal": "blocked", **answer(action="cancel_order")},
            answer(action="cancel_order", source="manual"),
            answer(action="cancel_order", message="已经退款"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaises(WorkbenchError) as caught,
            ):
                self.agent(fixed(message)).plan(self.tid)
            self.assertEqual(caught.exception.code, "INVALID_LLM_DRAFT")
        self.assertEqual(self.engine.get_ticket_detail(self.tid), self.detail)

    def test_untrusted_scope_blocks_model_access(self) -> None:
        with (
            patch.object(
                self.engine,
                "get_ticket_detail",
                return_value={
                    **self.detail,
                    "order": {**self.detail["order"], "customer_id": "another"},
                },
            ),
            self.assertRaises(WorkbenchError) as caught,
        ):
            self.agent(lambda _: self.fail("不能调用模型")).plan(self.tid)
        self.assertEqual(caught.exception.code, "GATEWAY_MISMATCH")
