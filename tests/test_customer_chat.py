"""已登录客户会话的 HTTP 权限、消息可见性、竞态和回执测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from threading import Thread
from typing import Any
from unittest.mock import patch

import httpx

from toolflow import (
    AfterSalesEngine,
    CatalogChange,
    PaymentEvent,
    Store,
    WorkbenchError,
)
from toolflow.conversation import CustomerScope
from toolflow.seed import seed_demo_data
from toolflow.web import WorkbenchServer
from toolflow_support import CustomerServiceAgent, DrafterConfig


class ChatTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = Store(Path(tmp.name) / "customers.db")
        self.engine = AfterSalesEngine(self.store)
        seed_demo_data(self.store, self.engine)
        self.server = WorkbenchServer(
            "127.0.0.1", 0, self.engine, drafter_config=DrafterConfig()
        )
        thread = Thread(target=self.server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(thread.join, 5)
        self.addCleanup(self.server.shutdown)
        self.client = httpx.Client(
            base_url=f"http://127.0.0.1:{self.server.server_port}", trust_env=False
        )
        self.addCleanup(self.client.close)
        self.tid = "TK-1003"
        self.path = "/api/tickets/" + self.tid
        self.staff = {"X-ToolFlow-Token": self.server.token}
        response = self.client.post(self.path + "/session", headers=self.staff, json={})
        response.raise_for_status()
        self.login = {"X-ToolFlow-Session": response.json()["session"]}

    def chat(self, content: str | None = None) -> dict[str, Any]:
        """走客户实际使用的读取和消息入口。"""
        if content:
            result = self.client.post(
                "/api/chat", headers=self.login, json={"content": content}
            )
        else:
            result = self.client.get("/api/chat", headers=self.login)
        result.raise_for_status()
        return result.json()

    def proposal(self) -> dict[str, Any]:
        return self.engine.get_ticket_detail(self.tid)["active_proposal"]

    def test_online_chat_uses_tools_and_carries_public_history(self) -> None:
        self.server.drafter_config = DrafterConfig(
            base_url="http://localhost/v1", model="mock"
        )
        self.engine.add_message(self.tid, "内部处理说明", role="agent")
        calls: list[dict[str, Any]] = []

        def step(request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content)
            calls.append(body)
            messages = body["messages"]
            self.assertNotIn("内部处理说明", str(messages))
            message: dict[str, Any]
            if len(calls) == 1:
                message = {
                    "tool_calls": [
                        {
                            "id": "status",
                            "type": "function",
                            "function": {"name": "get_order", "arguments": "{}"},
                        }
                    ]
                }
            elif len(calls) == 2:
                self.assertEqual(
                    json.loads(messages[-1]["content"])["status"], "delivered"
                )
                message = {
                    "content": json.dumps(
                        {"action": "clarify", "message": "您指的是水瓶还是台灯？"}
                    )
                }
            else:
                history = json.loads(messages[-1]["content"])["conversation"]
                self.assertEqual(
                    history[-2], {"role": "agent", "content": "您指的是水瓶还是台灯？"}
                )
                message = {
                    "content": json.dumps(
                        {"action": "answer", "message": "这笔订单已签收。"}
                    )
                }
            return httpx.Response(200, json={"choices": [{"message": message}]})

        self.server.agent.transport = httpx.MockTransport(step)
        first = self.chat("如果可以的话，帮我查查订单状态。")
        self.assertEqual(first["messages"][-1]["content"], "您指的是水瓶还是台灯？")
        second = self.chat("台灯")
        self.assertEqual(second["messages"][-1]["content"], "这笔订单已签收。")
        self.assertEqual(len(calls), 3)
        self.assertEqual(self.engine.list_ledger(), [])

    def test_customer_role_and_field_visibility(self) -> None:
        self.engine.add_message(self.tid, "内部备注", role="agent")
        self.engine.add_message(self.tid, "你好，有什么可以帮助您？", role="reply")
        view = self.chat()
        self.assertEqual(
            set(view), {"order_id", "status", "items", "messages", "settlement"}
        )
        self.assertNotIn("内部备注", str(view))
        self.assertNotIn("13700001122", str(view))
        self.assertIn("帮助您", str(view))
        self.assertEqual(
            self.client.get("/api/chat", headers=self.staff).status_code, 403
        )
        self.assertEqual(
            self.client.get(self.path, headers=self.login).status_code, 403
        )
        self.assertEqual(
            self.client.post(
                self.path + "/execute", headers=self.login, json={}
            ).status_code,
            403,
        )
        for name in (
            "role",
            "order_id",
            "customer_id",
            "ticket_id",
            "supervisor_approved",
        ):
            response = self.client.post(
                "/api/chat", headers=self.login, json={"content": "abc", name: "other"}
            )
            self.assertEqual(response.status_code, 400)
        self.assertEqual(view, self.chat())
        with self.store.connect(write=True) as conn:
            conn.execute(
                "UPDATE orders SET customer_id = 'other' WHERE order_id = ?",
                (view["order_id"],),
            )
        self.assertEqual(
            self.client.get("/api/chat", headers=self.login).status_code, 403
        )
        self.assertEqual(
            self.client.post(
                "/api/chat", headers=self.login, json={"content": "不应保存"}
            ).status_code,
            403,
        )
        self.assertNotIn(
            "不应保存", str(self.engine.get_ticket_detail(self.tid)["messages"])
        )

    def test_quote_reprice_authorize_payment_and_replay(self) -> None:
        view = self.chat("只把护眼台灯换成深空灰")
        self.assertEqual(view["status"], "proposed")
        self.assertIn("¥20.00", view["messages"][-1]["content"])
        self.assertEqual(view["settlement"]["charge_cents"], 2000)
        self.assertEqual(self.engine.list_ledger(), [])
        proposal = self.proposal()
        self.server.sandbox.change_sku(
            "SKU-LMP-GRY",
            CatalogChange(event_id="price", expected_version=1, unit_price_cents=29900),
        )
        with self.assertRaises(WorkbenchError) as caught:
            self.server.agent.execute(
                self.tid,
                proposal["proposal_id"],
                idempotency_key="old",
                expected_params_hash=proposal["params_hash"],
                supervisor_approved=True,
            )
        self.assertEqual(caught.exception.code, "QUOTE_CHANGED")
        self.assertIn("¥40.00", self.chat()["messages"][-1]["content"])
        updated = self.proposal()
        args = {
            "ticket_id": self.tid,
            "proposal_id": updated["proposal_id"],
            "idempotency_key": "current",
            "expected_params_hash": updated["params_hash"],
        }
        result = self.server.agent.execute(**args, supervisor_approved=True)
        self.assertIn("已预留", result["reply"]["message"])
        self.assertEqual(
            self.chat()["messages"][-1]["content"], result["reply"]["message"]
        )
        event = PaymentEvent(
            proposal_id=updated["proposal_id"],
            kind="paid",
            event_id="p1",
            amount_cents=4000,
        )
        self.server.sandbox.payment_event(event)
        final = self.chat()
        self.assertIn("换货已完成", final["messages"][-1]["content"])
        self.assertEqual(final["status"], "resolved")
        self.assertIsNone(final["settlement"])
        self.server.sandbox.payment_event(event)
        replay = self.server.agent.lookup_receipt(**args)
        self.assertIn("原操作", replay["reply"]["message"])
        self.assertEqual(final, self.chat())
        self.assertEqual(len(self.engine.list_ledger()), 1)

    def test_advice_is_visible_only_for_chat_and_handoff_stops_planning(self) -> None:
        before = self.engine.add_message(self.tid, "什么时候发货？")
        self.server.agent.plan(self.tid)
        self.assertEqual(len(before["messages"]), len(self.chat()["messages"]))
        view = self.chat("现在订单状态如何？")
        self.assertEqual(view["messages"][-1]["role"], "agent")
        self.assertIn("已签收", view["messages"][-1]["content"])
        revision = self.engine.get_ticket_detail(self.tid)["ticket"]["revision"]
        self.engine.set_owner(self.tid, "human", revision)
        with patch("toolflow.web.CustomerServiceAgent.plan") as plan:
            result = self.chat("只把护眼台灯换成深空灰")
            plan.assert_not_called()
        self.assertEqual(result["status"], "human")
        self.assertEqual(result["messages"][-1]["role"], "customer")
        self.assertIsNone(self.proposal())

    def test_failure_between_publish_and_commit_rolls_back_both(self) -> None:
        scope = CustomerScope.from_case(self.engine.get_ticket_detail(self.tid))
        customer = AfterSalesEngine(self.store, customer=scope)
        before = customer.add_message(self.tid, "只把护眼台灯换成深空灰")

        with (
            patch("toolflow.engine.publish", side_effect=RuntimeError("interrupted")),
            self.assertRaises(RuntimeError),
        ):
            CustomerServiceAgent(customer).plan(self.tid)
        self.assertEqual(before, customer.get_ticket_detail(self.tid))

    def test_no_success_before_verified_and_no_duplicates_after_recovery(self) -> None:
        pending = self.proposal()

        def disconnect(stage: str) -> None:
            if stage == "before_readback":
                raise TimeoutError

        with self.assertRaises(TimeoutError):
            self.engine.execute_proposal(
                self.tid,
                pending["proposal_id"],
                idempotency_key="dropped",
                supervisor_approved=True,
                fault_hook=disconnect,
            )
        waiting = self.chat()
        self.assertEqual(waiting["status"], "verifying")
        self.assertNotIn("已预留", str(waiting["messages"]))
        self.engine.recover_pending()
        final = self.chat()
        self.assertEqual(final["status"], "awaiting_payment")
        self.assertIn("已预留", final["messages"][-1]["content"])
        self.engine.recover_pending()
        self.assertEqual(final, self.chat())
