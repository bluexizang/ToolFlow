"""在真实回环 HTTP 和可控网络故障下验证可嵌入的客服接口。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from threading import Thread
from typing import Any

import httpx

from toolflow import AfterSalesEngine, Store
from toolflow.seed import seed_demo_data
from toolflow.web import WorkbenchServer
from toolflow_support import (
    Capabilities,
    CustomerServiceAgent,
    DrafterConfig,
    HttpSupportGateway,
    WorkbenchError,
    case_version,
)

GUARANTEES = Capabilities(
    conditional_write=True, idempotent_execution=True, receipt_lookup=True
)


class SupportGatewayTests(unittest.TestCase):
    """同一份工具合约既支持本地业务层，也可跨 HTTP 使用。"""

    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.engine = AfterSalesEngine(Store(Path(folder.name) / "gateway.db"))
        seed_demo_data(self.engine.store, self.engine)
        server = WorkbenchServer(
            "127.0.0.1", 0, self.engine, drafter_config=DrafterConfig()
        )
        worker = Thread(target=server.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join, 5.0)
        self.addCleanup(server.shutdown)
        self.client = httpx.Client(
            base_url=f"http://127.0.0.1:{server.server_port}",
            trust_env=False,
            timeout=15,
        )
        self.addCleanup(self.client.close)
        token = self.client.get("/api/bootstrap").json()["token"]
        self.client.headers["X-ToolFlow-Token"] = token
        self.gateway = HttpSupportGateway(self.client, capabilities=GUARANTEES)
        self.agent = CustomerServiceAgent(self.gateway)

    def test_http_snapshot_draft_execution_and_receipt(self) -> None:
        remote = self.gateway.get_ticket_detail("TK-1006")
        self.assertNotIn("shipping_address", remote["order"])
        self.assertNotIn("ledger", remote)
        self.assertNotIn("audits", remote)
        draft = self.agent.plan("TK-1006")["active_proposal"]
        self.assertEqual(draft["params"]["items"][0]["new_sku_id"], "SKU-KB-BLU")
        confirmation = {
            "ticket_id": "TK-1006",
            "proposal_id": draft["proposal_id"],
            "idempotency_key": "http-key",
            "expected_params_hash": draft["params_hash"],
        }
        result = self.agent.execute(**confirmation)
        self.assertTrue(result["readback_verified"])
        self.assertFalse(result["replayed"])
        replay = self.agent.lookup_receipt(**confirmation)
        self.assertTrue(replay["replayed"])
        self.assertEqual(result["new_order_version"], replay["new_order_version"])
        self.assertEqual(replay["params_hash"], draft["params_hash"])
        self.assertEqual(self.engine.dashboard()["resolved"], 1)

    def test_http_conflict_reprices_exactly_once(self) -> None:
        draft = self.gateway.get_ticket_detail("TK-1003")["active_proposal"]
        response = self.client.post(
            "/api/sandbox/skus/SKU-LMP-GRY",
            json={
                "event_id": "reprice",
                "unit_price_cents": 29900,
                "expected_version": 1,
            },
        )
        response.raise_for_status()
        stale = self.client.post(
            "/api/sandbox/skus/SKU-LMP-GRY",
            json={
                "event_id": "stale",
                "unit_price_cents": 19900,
                "expected_version": 1,
            },
        )
        self.assertEqual(stale.json()["code"], "SKU_VERSION_CONFLICT")
        with self.assertRaises(WorkbenchError) as caught:
            self.agent.execute(
                "TK-1003",
                draft["proposal_id"],
                idempotency_key="old-price",
                expected_params_hash=draft["params_hash"],
                supervisor_approved=True,
            )
        self.assertEqual(caught.exception.code, "QUOTE_CHANGED")
        case = self.engine.get_ticket_detail("TK-1003")
        self.assertEqual(len(case["proposals"]), 2)
        self.assertEqual(case["active_proposal"]["computed_charge_cents"], 4000)
        self.assertFalse(case["ledger"])

    def test_read_only_agent_and_versioned_http_advice(self) -> None:
        before = self.engine.add_message("TK-1002", "什么时候发货？")
        readonly = CustomerServiceAgent(HttpSupportGateway(self.client))
        result = readonly.plan("TK-1002")
        self.assertEqual(result["advice"]["action"], "answer")
        self.assertIsNone(self.engine.get_ticket_detail("TK-1002")["advice"])
        saved = self.agent.plan("TK-1002")
        self.assertEqual(saved["advice"]["action"], "answer")
        self.assertGreater(saved["ticket"]["revision"], before["ticket"]["revision"])
        self.client.post(
            "/api/tickets/TK-1002/ship", json={"expected_version": 1}
        ).raise_for_status()
        self.assertIsNone(self.gateway.get_ticket_detail("TK-1002")["advice"])

    def test_stale_manual_edit_and_invalid_roles(self) -> None:
        original = self.engine.get_ticket_detail("TK-1002")
        self.engine.add_message("TK-1002", "先别取消")
        stale = self.client.post(
            "/api/tickets/TK-1002/proposals",
            json={
                "action": "cancel_order",
                "based_on": case_version(original).model_dump(),
            },
        )
        self.assertEqual(stale.status_code, 409)
        self.assertEqual(stale.json()["code"], "STALE_CONTEXT")
        response = self.client.post(
            "/api/tickets/TK-1002/messages",
            json={
                "role": "system",
                "content": "虚假的系统消息",
            },
        )
        self.assertEqual(response.status_code, 400)
        self.assertIsNone(self.engine.get_ticket_detail("TK-1002")["active_proposal"])

    def test_only_typed_confirmations_and_original_keys(self) -> None:
        original = self.engine.get_ticket_detail("TK-1003")["active_proposal"]
        body = {
            "proposal_id": original["proposal_id"],
            "idempotency_key": "trial",
            "expected_params_hash": original["params_hash"],
            "supervisor_approved": "false",
        }
        path = "/api/tickets/TK-1003/"
        self.assertEqual(self.client.post(path + "execute", json=body).status_code, 400)
        body["supervisor_approved"] = True
        self.assertEqual(
            self.client.post(path + "receipt", json=body).json()["code"],
            "OUTCOME_UNKNOWN",
        )
        self.assertEqual(self.client.post(path + "execute", json=body).status_code, 200)
        replay = self.client.post(path + "receipt", json=body).json()
        self.assertTrue(replay["replayed"])
        self.assertEqual(replay["ticket_status"], "awaiting_payment")
        self.assertEqual(len(self.engine.list_ledger()), 1)
        body["expected_params_hash"] = "changed"
        self.assertEqual(
            self.client.post(path + "receipt", json=body).json()["code"],
            "IDEMPOTENCY_CONFLICT",
        )

    def test_lab_does_not_modify_the_workbench(self) -> None:
        before = (
            self.engine.dashboard(),
            self.engine.list_skus(),
            self.engine.list_tickets(),
        )
        response = self.client.post("/api/lab/run", json={"scenario": "missing"})
        self.assertTrue(response.json()["passed"])
        self.assertEqual(
            self.client.post("/api/stress-test", json={"stock": True}).status_code, 400
        )
        self.assertEqual(
            self.client.post("/api/lab/run", json={"scenario": "unknown"}).status_code,
            400,
        )
        after = (
            self.engine.dashboard(),
            self.engine.list_skus(),
            self.engine.list_tickets(),
        )
        self.assertEqual(before, after)


class RemoteFailureTests(unittest.TestCase):
    """错误或含混的结果只能触发一次回查。"""

    def test_unknown_result_uses_lookup_without_a_second_write(self) -> None:
        receipt: dict[str, Any] = {
            "ok": True,
            "readback_verified": True,
            "idempotency_key": "op",
            "ticket_id": "T1",
            "proposal_id": "P1",
            "params_hash": "quote",
        }
        for failure in (
            "timeout",
            "http502",
            "http408",
            "unknown",
            "bad_json",
            "wrong_ticket",
            "unverified",
        ):
            calls: list[str] = []

            def transport(req: httpx.Request) -> httpx.Response:
                calls.append(req.url.path)
                if req.url.path.endswith("receipt"):
                    return httpx.Response(200, json=receipt)
                if failure == "timeout":
                    raise httpx.ReadTimeout("丢失响应", request=req)
                if failure == "http408":
                    return httpx.Response(408, json={"code": "REQUEST_TIMEOUT"})
                if failure == "unknown":
                    return httpx.Response(409, json={"code": "OUTCOME_UNKNOWN"})
                if failure == "http502":
                    return httpx.Response(502, text="bad gateway")
                if failure == "bad_json":
                    return httpx.Response(200, text="not json")
                if failure == "wrong_ticket":
                    return httpx.Response(200, json={**receipt, "ticket_id": "T2"})
                return httpx.Response(200, json={**receipt, "readback_verified": False})

            with (
                self.subTest(failure=failure),
                httpx.Client(
                    base_url="https://merchant.invalid/",
                    transport=httpx.MockTransport(transport),
                ) as client,
            ):
                agent = CustomerServiceAgent(
                    HttpSupportGateway(client, capabilities=GUARANTEES)
                )
                result = agent.execute(
                    "T1", "P1", idempotency_key="op", expected_params_hash="quote"
                )
                self.assertEqual(result, receipt)
                self.assertEqual(calls, ["/support/v1/execute", "/support/v1/receipt"])

    def test_mismatched_lookup_is_not_success(self) -> None:
        def transport(req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "ok": True,
                    "readback_verified": True,
                    "idempotency_key": "op",
                    "ticket_id": "T1",
                    "proposal_id": "P1",
                    "params_hash": "earlier-quote",
                },
            )

        with httpx.Client(
            base_url="https://merchant.invalid/",
            transport=httpx.MockTransport(transport),
        ) as client:
            agent = CustomerServiceAgent(
                HttpSupportGateway(client, capabilities=GUARANTEES)
            )
            with self.assertRaises(WorkbenchError) as caught:
                agent.execute(
                    "T1", "P1", idempotency_key="op", expected_params_hash="quote"
                )
            self.assertEqual(caught.exception.code, "OUTCOME_UNKNOWN")
