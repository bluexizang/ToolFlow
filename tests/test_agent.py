"""客服适配边界、无交易回复、报价与交接的行为测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import httpx
from pydantic import ValidationError

from toolflow import (
    AfterSalesEngine,
    Capabilities,
    CatalogChange,
    CustomerServiceAgent,
    DraftProposal,
    PolicyConfig,
    ProposalItem,
    Sandbox,
    Store,
    WorkbenchError,
)
from toolflow.agent import case_version
from toolflow.drafter import DrafterConfig
from toolflow.seed import seed_demo_data


class ServiceAgentTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = Store(Path(temp.name) / "support.db")
        self.engine = AfterSalesEngine(self.store, PolicyConfig(auto_execute_l0=True))
        seed_demo_data(self.store, self.engine)
        self.agent = CustomerServiceAgent(self.engine)
        self.shop = Sandbox(self.store)

    def test_inquiries_and_ambiguous_requests_never_execute(self) -> None:
        for text in (
            "什么时候发货？",
            "现在还可以取消吗？",
            "不要取消了",
            "谢谢",
            "改一下地址",
        ):
            with self.subTest(text=text):
                self.engine.add_message("TK-1002", text)
                case = self.agent.plan("TK-1002")
                self.assertIsNone(case["active_proposal"])
                self.assertIsNotNone(case["advice"])
                self.assertEqual(case["order"]["version"], 1)
                self.assertEqual(case["ledger"], [])

    def test_uncertain_customer_words_require_clarification(self) -> None:
        for text in (
            "我想问一下可以退款吗？",
            "退换货的规则是什么",
            "先别退款",
            "不用退款",
            "如果能换成青轴我就买",
            "取消退款",
            "支持退货吗？",
        ):
            with self.subTest(text=text):
                self.engine.add_message("TK-1006", text)
                result = self.agent.plan("TK-1006")
                self.assertIsNone(result["active_proposal"])
                self.assertIsNotNone(result["advice"])

    def test_drafts_reject_unrelated_or_coerced_fields(self) -> None:
        for bad in [
            {"action": "cancel_order", "items": [{"order_item_id": 1, "qty": 1}]},
            {
                "action": "return_refund",
                "items": [{"order_item_id": 1, "qty": 1, "new_sku_id": "A"}],
            },
            {"action": "exchange_items", "refund_only": True},
            {"action": "return_refund", "refund_only": "false"},
            {"action": "return_refund", "items": [{"order_item_id": 1, "qty": True}]},
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValidationError):
                DraftProposal.model_validate(bad)
        with self.assertRaises(TypeError):
            Capabilities(conditional_write="false")  # type: ignore[arg-type]

    def test_frequency_checks_only_include_recent_tickets(self) -> None:
        with self.store.connect(write=True) as conn:
            conn.execute(
                "UPDATE after_sales_tickets SET created_at = '2000-01-01T00:00:00.000+00:00' "
                "WHERE ticket_id = 'TK-1005'"
            )
        case = self.engine.create_ticket(
            order_id="ORD-20261201", subject="取消", customer_message="请取消订单"
        )
        result = self.agent.plan(case["ticket"]["ticket_id"])
        self.assertEqual(result["active_proposal"]["risk_level"], "L0")

    def test_generated_cancellation_needs_confirmation_even_with_auto_l0(self) -> None:
        self.engine.add_message("TK-1002", "帮我取消订单")
        case = self.agent.plan("TK-1002")
        self.assertEqual(case["active_proposal"]["action"], "cancel_order")
        self.assertEqual(case["ticket"]["status"], "proposed")
        self.assertFalse(case["ledger"])

    def test_manual_stale_edit_cannot_replace_newer_proposal(self) -> None:
        snapshot = self.engine.get_ticket_detail("TK-1002")
        old = DraftProposal(action="cancel_order", based_on=case_version(snapshot))
        updated = self.engine.save_proposal("TK-1002", old)
        with self.assertRaises(WorkbenchError) as caught:
            self.engine.save_proposal("TK-1002", old)
        self.assertEqual(caught.exception.code, "STALE_CONTEXT")
        self.assertEqual(
            self.engine.get_ticket_detail("TK-1002")["active_proposal"],
            updated["active_proposal"],
        )

    def test_handoff_round_trip_does_not_restore_a_stale_request(self) -> None:
        case = self.engine.get_ticket_detail("TK-1002")
        human = self.engine.set_owner("TK-1002", "human", case["ticket"]["revision"])
        self.engine.set_owner("TK-1002", "agent", human["ticket"]["revision"])
        with self.assertRaises(WorkbenchError) as caught:
            self.engine.save_proposal(
                "TK-1002",
                DraftProposal(action="cancel_order", based_on=case_version(case)),
            )
        self.assertEqual(caught.exception.code, "STALE_CONTEXT")

    def test_model_cannot_author_its_own_version(self) -> None:
        def answer(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "content": '{"action":"cancel_order","based_on":{}}'
                            }
                        }
                    ]
                },
            )

        agent = CustomerServiceAgent(
            self.engine,
            DrafterConfig(base_url="http://127.0.0.1/mock", model="stub"),
            transport=httpx.MockTransport(answer),
        )
        with self.assertRaises(WorkbenchError) as caught:
            agent.plan("TK-1002")
        self.assertEqual(caught.exception.code, "INVALID_LLM_DRAFT")

    def test_repricing_after_customer_confirmation_changes_approval(self) -> None:
        p = self.engine.get_ticket_detail("TK-1003")["active_proposal"]
        self.shop.change_sku(
            "SKU-LMP-GRY",
            CatalogChange(event_id="price", expected_version=1, unit_price_cents=29900),
        )
        with self.assertRaises(WorkbenchError) as caught:
            self.agent.execute(
                "TK-1003",
                p["proposal_id"],
                expected_params_hash=p["params_hash"],
                idempotency_key="initial",
                supervisor_approved=True,
            )
        self.assertEqual(caught.exception.code, "QUOTE_CHANGED")
        new = self.engine.get_ticket_detail("TK-1003")["active_proposal"]
        self.assertNotEqual(new["params_hash"], p["params_hash"])
        self.assertEqual(new["computed_charge_cents"], 4000)
        self.assertFalse(self.engine.list_ledger())
        with self.assertRaises(WorkbenchError) as caught:
            self.agent.execute(
                "TK-1003",
                new["proposal_id"],
                expected_params_hash=p["params_hash"],
                idempotency_key="stale",
                supervisor_approved=True,
            )
        self.assertEqual(caught.exception.code, "PROPOSAL_HASH_MISMATCH")

    def test_changed_line_prices_with_unchanged_total_are_rejected(self) -> None:
        case = self.engine.get_ticket_detail("TK-1003")
        targets = {"SKU-BOT-BLK": "SKU-BOT-SLV", "SKU-LMP-WHT": "SKU-LMP-GRY"}
        draft = DraftProposal(
            action="exchange_items",
            items=[
                ProposalItem(
                    order_item_id=i["id"], new_sku_id=targets[i["sku_id"]], qty=1
                )
                for i in case["order"]["items"]
            ],
        )
        prop = self.engine.save_proposal("TK-1003", draft)["active_proposal"]
        self.assertEqual(prop["computed_charge_cents"], 1000)
        for sku, price in [("SKU-BOT-SLV", 12900), ("SKU-LMP-GRY", 26900)]:
            self.shop.change_sku(
                sku,
                CatalogChange(event_id=sku, expected_version=1, unit_price_cents=price),
            )
        with self.assertRaises(WorkbenchError) as caught:
            self.engine.execute_proposal(
                "TK-1003",
                prop["proposal_id"],
                idempotency_key="net",
                supervisor_approved=True,
            )
        self.assertEqual(caught.exception.code, "QUOTE_CHANGED")
        self.assertFalse(self.engine.list_ledger())

    def test_unavailable_variant_opens_clarification_only(self) -> None:
        prop = self.agent.plan("TK-1006")["active_proposal"]
        self.shop.change_sku(
            "SKU-KB-BLU",
            CatalogChange(event_id="unlist", expected_version=1, listed=False),
        )
        with self.assertRaises(WorkbenchError) as caught:
            self.agent.execute(
                "TK-1006",
                prop["proposal_id"],
                idempotency_key="kb",
                expected_params_hash=prop["params_hash"],
            )
        self.assertEqual(caught.exception.code, "SKU_UNLISTED")
        case = self.engine.get_ticket_detail("TK-1006")
        self.assertIsNone(case["active_proposal"])
        self.assertIn("茶轴", case["advice"]["message"])
        self.assertEqual(case["order"]["version"], 1)

    def test_no_silent_substitution_on_missing_details(self) -> None:
        for tid, text in [
            ("TK-1006", "能帮我换一下吗？"),
            ("TK-1003", "我要退一个"),
            ("TK-1004", "我想退货"),
        ]:
            self.engine.add_message(tid, text)
            detail = self.agent.plan(tid)
            self.assertEqual(detail["advice"]["action"], "clarify")
            self.assertIsNone(detail["active_proposal"])

    def test_outcome_unknown_never_reissues_a_write(self) -> None:
        p = self.engine.get_ticket_detail("TK-1002")["active_proposal"]
        with patch.object(
            self.engine, "execute_proposal", side_effect=TimeoutError
        ) as writes:
            with self.assertRaises(WorkbenchError) as caught:
                self.agent.execute(
                    "TK-1002",
                    p["proposal_id"],
                    idempotency_key="unknown",
                    expected_params_hash=p["params_hash"],
                )
        self.assertEqual(caught.exception.code, "OUTCOME_UNKNOWN")
        self.assertEqual(writes.call_count, 1)
        self.assertFalse(self.engine.list_ledger())

    def test_adapter_with_no_database_and_no_write_guarantees(self) -> None:
        """模拟只读接入方，缺少条件写保证时任何变更均不得发出。"""
        remote = Mock()
        remote.capabilities = Capabilities()
        snapshot: dict[str, Any] = {
            "ticket": {
                "ticket_id": "T",
                "revision": 2,
                "owner": "agent",
                "order_id": "external",
                "status": "open",
            },
            "order": {"version": 1, "status": "pending_shipment"},
            "messages": [{"role": "customer", "content": "请取消订单"}],
        }
        remote.get_ticket_detail.return_value = snapshot
        remote.available_variants.return_value = []
        agent = CustomerServiceAgent(remote)
        self.assertEqual(agent.plan("T")["advice"]["action"], "handoff")
        with self.assertRaises(WorkbenchError) as caught:
            agent.execute("T", "P", idempotency_key="k", expected_params_hash="v")
        self.assertEqual(caught.exception.code, "MANUAL_REQUIRED")
        remote.execute_proposal.assert_not_called()
        remote.save_proposal.assert_not_called()
        remote.record_advice.assert_not_called()
