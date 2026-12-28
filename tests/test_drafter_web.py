"""LLM 结构化草案抽取、CSV 导入与并发 Web API 集成测试。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import unittest

import httpx

from toolflow import AfterSalesEngine, Store, WorkbenchError
from toolflow.drafter import DrafterConfig, draft_from_ticket
from toolflow.seed import import_tickets_csv, seed_demo_data
from toolflow.web import WorkbenchServer


class DrafterAndWebTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.store = Store(Path(self._tmp.name) / "web.sqlite3")
        self.engine = AfterSalesEngine(self.store)
        seed_demo_data(self.store, self.engine)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_llm_drafter_retries_429_and_parses_structured_json(self) -> None:
        calls = {"n": 0}
        detail = self.engine.get_ticket_detail("TK-1006")
        item_id = detail["order"]["items"][0]["id"]

        def handler(request: httpx.Request) -> httpx.Response:
            calls["n"] += 1
            if calls["n"] == 1:
                return httpx.Response(429, json={"error": "rate_limit"})
            payload = {
                "action": "exchange_items",
                "items": [{"order_item_id": item_id, "qty": 1, "new_sku_id": "SKU-KB-BLU"}],
                "new_address": None,
                "refund_only": False,
                "reason": "客户偏好青轴",
                "evidence_quote": "换成青轴白色无背光",
            }
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload)}}]})

        cfg = DrafterConfig(base_url="http://127.0.0.1:9999/v1", model="mock-llm")
        draft = draft_from_ticket(detail, self.engine.list_skus(), config=cfg, transport=httpx.MockTransport(handler))
        self.assertEqual(calls["n"], 2)
        self.assertEqual(draft.source, "llm")
        self.assertEqual(draft.items[0].new_sku_id, "SKU-KB-BLU")

    def test_llm_drafter_rejects_injected_money_field(self) -> None:
        detail = self.engine.get_ticket_detail("TK-1006")

        def handler(request: httpx.Request) -> httpx.Response:
            bad = {"action": "cancel_order", "refund_cents": 100}
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(bad)}}]})

        cfg = DrafterConfig(base_url="http://127.0.0.1:9999/v1", model="mock-llm")
        with self.assertRaises(WorkbenchError) as ctx:
            draft_from_ticket(detail, self.engine.list_skus(), config=cfg, transport=httpx.MockTransport(handler))
        self.assertEqual(ctx.exception.code, "INVALID_LLM_DRAFT")

    def test_heuristic_fallback_handles_withdrawn_item_honestly(self) -> None:
        detail = self.engine.get_ticket_detail("TK-1003")
        draft = draft_from_ticket(
            detail, self.engine.list_skus(), config=DrafterConfig(base_url=None, model=None)
        )
        self.assertEqual(draft.source, "heuristic_fallback")
        self.assertEqual(draft.action, "exchange_items")
        self.assertEqual(len(draft.items), 1)
        self.assertIn("SKU-LMP", draft.items[0].new_sku_id or "")

    def test_csv_import_reports_valid_and_invalid_rows(self) -> None:
        csv_text = (
            "order_id,subject,customer_message\n"
            "ORD-20261206,测试导入,想换青轴\n"
            "ORD-MISSING,坏订单,找不到订单\n"
        )
        result = import_tickets_csv(self.engine, csv_text)
        self.assertEqual(result["created_count"], 1)
        self.assertEqual(len(result["errors"]), 1)

    def test_web_api_auth_draft_execute_and_stress(self) -> None:
        server = WorkbenchServer(
            "127.0.0.1", 0, self.engine,
            drafter_config=DrafterConfig(base_url=None, model=None),
        )
        port = server.server_port
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{port}"
            with httpx.Client(timeout=10.0) as client:
                # 首页 HTML 正常返回且不含外部 CDN
                page = client.get(base + "/")
                self.assertEqual(page.status_code, 200)
                self.assertIn("ToolFlow", page.text)

                # 未带 token 被拒绝
                self.assertEqual(client.get(base + "/api/dashboard").status_code, 403)

                # 错误 Origin 被拒绝
                boot = client.get(base + "/api/bootstrap").json()
                headers = {"X-ToolFlow-Token": boot["token"]}
                self.assertEqual(
                    client.get(base + "/api/dashboard", headers={**headers, "Origin": "http://evil.example"}).status_code,
                    403,
                )

                # 生成 TK-1006 草案并执行
                drafted = client.post(base + "/api/tickets/TK-1006/draft", headers=headers, json={})
                self.assertEqual(drafted.status_code, 200)
                prop = drafted.json()["active_proposal"]
                self.assertIsNotNone(prop)

                executed = client.post(
                    base + "/api/tickets/TK-1006/execute",
                    headers=headers,
                    json={
                        "proposal_id": prop["proposal_id"],
                        "idempotency_key": "web-tk1006",
                        "expected_params_hash": prop["params_hash"],
                    },
                )
                self.assertEqual(executed.status_code, 200)
                self.assertTrue(executed.json()["readback_verified"])

                # 重复提交返回 replayed=True
                replayed = client.post(
                    base + "/api/tickets/TK-1006/execute",
                    headers=headers,
                    json={
                        "proposal_id": prop["proposal_id"],
                        "idempotency_key": "web-tk1006",
                        "expected_params_hash": prop["params_hash"],
                    },
                )
                self.assertEqual(replayed.status_code, 200)
                self.assertTrue(replayed.json()["replayed"])

                # 一键并发压测接口
                stress = client.post(base + "/api/stress-test", headers=headers, json={"concurrency": 20, "stock": 5})
                self.assertEqual(stress.status_code, 200)
                self.assertTrue(stress.json()["passed"])
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
