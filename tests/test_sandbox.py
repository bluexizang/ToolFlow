"""商品、库存与资金事件的交错执行和持久化测试。"""

from __future__ import annotations

import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path
from threading import Barrier
from typing import Any

from toolflow import (
    AfterSalesEngine,
    CatalogChange,
    DraftProposal,
    NewSku,
    PaymentEvent,
    ProposalItem,
    SampleCase,
    Sandbox,
    Store,
    WorkbenchError,
)
from toolflow.agent import case_version
from toolflow.lab.scenarios import SCENARIOS, run_scenarios
from toolflow.lab.stress import stress
from toolflow.seed import seed_demo_data


class SandboxTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = Store(Path(temp.name) / "lab.db")
        self.engine = AfterSalesEngine(self.store)
        seed_demo_data(self.store, self.engine)
        self.shop = Sandbox(self.store)

    def sku(self, key: str = "SKU-LMP-GRY") -> dict[str, Any]:
        return next(x for x in self.engine.list_skus() if x["sku_id"] == key)

    def reserve(self) -> tuple[str, datetime]:
        prop = self.engine.get_ticket_detail("TK-1003")["active_proposal"]
        result = self.engine.execute_proposal(
            "TK-1003",
            prop["proposal_id"],
            idempotency_key="reserve",
            expected_params_hash=prop["params_hash"],
            supervisor_approved=True,
        )
        self.assertEqual(result["ticket_status"], "awaiting_payment")
        self.assertEqual(self.engine.dashboard()["awaiting_payment"], 1)
        self.assertEqual(len(self.engine.list_tickets(status="awaiting_payment")), 1)
        self.assertEqual(self.sku()["available_qty"], 1)
        return prop["proposal_id"], datetime.fromisoformat(result["hold_expires_at"])

    def test_same_display_name_does_not_define_a_product(self) -> None:
        sku = self.sku("SKU-KB-RED")
        other = NewSku(
            sku_id="DUP",
            product_id="NEW-MODEL",
            product_name=sku["product_name"],
            variant_label="青轴",
            unit_price_cents=500,
            available_qty=3,
        )
        self.shop.add_sku(other)
        case = self.engine.get_ticket_detail("TK-1006")
        variants = self.engine.available_variants(case["order"]["order_id"])
        self.assertNotIn("DUP", {s["sku_id"] for s in variants})
        item = ProposalItem(
            order_item_id=case["order"]["items"][0]["id"], qty=1, new_sku_id="DUP"
        )
        with self.assertRaises(WorkbenchError) as caught:
            self.engine.save_proposal(
                "TK-1006", DraftProposal(action="exchange_items", items=[item])
            )
        self.assertEqual(caught.exception.code, "WRONG_PRODUCT")

    def test_create_historical_case_is_atomic_and_idempotent(self) -> None:
        request = SampleCase(
            event_id="sample",
            sku_id="SKU-LMP-GRY",
            qty=2,
            expected_version=1,
            order_status="delivered",
            customer_message="我要退一件",
        )
        gate = Barrier(3, timeout=15)

        def create(_: int) -> dict[str, Any]:
            gate.wait()
            return self.shop.sample_case(request)

        with ThreadPoolExecutor(max_workers=3) as pool:
            responses = list(pool.map(create, range(3)))
        self.assertEqual(sum(r["replayed"] for r in responses), 2)
        self.assertEqual(len({r["ticket_id"] for r in responses}), 1)
        self.assertEqual(self.engine.dashboard()["tickets_total"], 7)
        self.assertEqual(self.sku()["available_qty"], 2)
        self.shop.change_sku(
            "SKU-LMP-GRY",
            CatalogChange(
                event_id="raise",
                expected_version=1,
                unit_price_cents=30000,
            ),
        )
        stored = self.engine.get_ticket_detail(responses[0]["ticket_id"])
        self.assertEqual(stored["order"]["paid_amount_cents"], 55800)
        self.assertEqual(stored["order"]["items"][0]["unit_price_cents"], 27900)
        with self.assertRaises(WorkbenchError) as caught:
            self.shop.sample_case(request.model_copy(update={"event_id": "second"}))
        self.assertEqual(caught.exception.code, "SKU_VERSION_CONFLICT")
        self.assertEqual(self.engine.dashboard()["tickets_total"], 7)

    def test_missing_hold_is_detected_before_readback(self) -> None:
        prop = self.engine.get_ticket_detail("TK-1003")["active_proposal"]

        def remove_hold(stage: str) -> None:
            if stage == "before_readback":
                with self.store.connect(write=True) as conn:
                    conn.execute(
                        "DELETE FROM exchange_holds WHERE proposal_id = ?",
                        (prop["proposal_id"],),
                    )

        with self.assertRaises(WorkbenchError) as caught:
            self.engine.execute_proposal(
                "TK-1003",
                prop["proposal_id"],
                idempotency_key="hold",
                supervisor_approved=True,
                fault_hook=remove_hold,
            )
        self.assertEqual(caught.exception.code, "READBACK_MISMATCH")
        self.assertEqual(self.engine.dashboard()["needs_reconciliation"], 1)

    def test_no_cross_product_exchange(self) -> None:
        detail = self.engine.get_ticket_detail("TK-1006")
        item = ProposalItem(
            order_item_id=detail["order"]["items"][0]["id"],
            qty=1,
            new_sku_id="SKU-BOT-SLV",
        )
        with self.assertRaises(WorkbenchError) as caught:
            self.engine.save_proposal(
                "TK-1006", DraftProposal(action="exchange_items", items=[item])
            )
        self.assertEqual(caught.exception.code, "WRONG_PRODUCT")

    def test_new_sku_change_retry_stale_and_negative_stock(self) -> None:
        new = NewSku(
            sku_id="A",
            product_name="耳机",
            variant_label="测试色",
            unit_price_cents=101,
            available_qty=2,
        )
        self.shop.add_sku(new)
        with self.assertRaises(WorkbenchError):
            self.shop.add_sku(new)
        request = CatalogChange(
            expected_version=1,
            event_id="test",
            stock_delta=-1,
            listed=False,
            unit_price_cents=102,
        )
        result = self.shop.change_sku("A", request)
        replay = self.shop.change_sku("A", request)
        self.assertTrue(replay["replayed"])
        self.assertEqual(result["available_qty"], 1)
        self.assertEqual(result["version"], 2)
        self.assertEqual(result["listed"], 0)
        for expected, version, key in [
            ("IDEMPOTENCY_CONFLICT", 2, "test"),
            ("SKU_VERSION_CONFLICT", 1, "other"),
            ("OUT_OF_STOCK", 2, "excess"),
        ]:
            with self.assertRaises(WorkbenchError) as caught:
                self.shop.change_sku(
                    "A",
                    CatalogChange(
                        expected_version=version, event_id=key, stock_delta=-2
                    ),
                )
            self.assertEqual(caught.exception.code, expected)
        self.assertEqual(self.sku("A")["available_qty"], 1)

    def test_two_simultaneous_plans_are_conditionally_saved(self) -> None:
        detail = self.engine.get_ticket_detail("TK-1002")
        gate = Barrier(2, timeout=10)
        draft = DraftProposal(action="cancel_order", based_on=case_version(detail))

        def save(_: int) -> str:
            gate.wait()
            try:
                self.engine.save_proposal("TK-1002", draft)
                return "saved"
            except WorkbenchError as error:
                return error.code

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertCountEqual(pool.map(save, range(2)), ["saved", "STALE_CONTEXT"])

    def test_pending_payment_does_not_block_unrelated_item(self) -> None:
        pid, _ = self.reserve()
        case = self.engine.create_ticket(
            order_id="ORD-20261203", subject="退水瓶", customer_message="请退水瓶"
        )
        lines = {i["sku_id"]: i for i in case["order"]["items"]}
        lamp, bottle = lines["SKU-LMP-WHT"], lines["SKU-BOT-BLK"]
        tid = case["ticket"]["ticket_id"]
        self.assertEqual(lamp["held_qty"], 1)
        self.assertEqual(lamp["returned_qty"], 0)
        with self.assertRaises(WorkbenchError) as caught:
            self.engine.save_proposal(
                tid,
                DraftProposal(
                    action="return_refund",
                    items=[ProposalItem(order_item_id=lamp["id"], qty=1)],
                ),
            )
        self.assertEqual(caught.exception.code, "RETURN_QTY_EXCEEDED")
        other = self.engine.save_proposal(
            tid,
            DraftProposal(
                action="return_refund",
                items=[ProposalItem(order_item_id=bottle["id"], qty=1)],
            ),
        )
        self.engine.execute_proposal(
            tid, other["active_proposal"]["proposal_id"], idempotency_key="bottle"
        )
        self.shop.payment_event(
            PaymentEvent(
                event_id="payment", proposal_id=pid, kind="paid", amount_cents=2000
            )
        )
        final = self.engine.get_ticket_detail("TK-1003")
        self.assertEqual(final["order"]["refunded_cents"], 12900)
        self.assertEqual(final["ticket"]["status"], "resolved")
        self.assertEqual([i["returned_qty"] for i in final["order"]["items"]], [1, 1])
        self.assertEqual(self.sku()["available_qty"], 1)

    def test_sweep_after_restart_releases_exactly_once(self) -> None:
        _, cutoff = self.reserve()
        shop = Sandbox(Store(self.store.path))
        self.assertEqual(shop.expire_due(at=cutoff - timedelta(milliseconds=1)), 0)
        with ThreadPoolExecutor(max_workers=4) as pool:
            counts = list(pool.map(lambda _: shop.expire_due(at=cutoff), range(4)))
        self.assertEqual(sum(counts), 1)
        self.assertEqual(shop.expire_due(at=cutoff), 0)
        self.assertEqual(self.sku()["available_qty"], 2)
        self.assertEqual(self.engine.dashboard()["awaiting_payment"], 0)
        self.assertEqual(
            self.engine.get_ticket_detail("TK-1003")["ticket"]["status"], "open"
        )

    def test_wrong_amount_or_duplicate_notification_cannot_consume_another_hold(
        self,
    ) -> None:
        pid, deadline = self.reserve()
        for amount, kind, code in [
            (1000, "paid", "PAYMENT_MISMATCH"),
            (0, "expired", "HOLD_ACTIVE"),
        ]:
            with self.assertRaises(WorkbenchError) as caught:
                self.shop.payment_event(
                    PaymentEvent(
                        event_id="retry",
                        kind=kind,
                        amount_cents=amount,
                        proposal_id=pid,
                    )
                )
            self.assertEqual(caught.exception.code, code)
        event = PaymentEvent(
            event_id="retry", kind="paid", amount_cents=2000, proposal_id=pid
        )
        self.assertTrue(self.shop.payment_event(event)["applied"])
        self.assertTrue(self.shop.payment_event(event)["replayed"])
        self.assertFalse(
            self.shop.payment_event(event.model_copy(update={"event_id": "again"}))[
                "applied"
            ]
        )
        expired = PaymentEvent(
            event_id="retry", kind="expired", amount_cents=0, proposal_id=pid
        )
        with self.assertRaises(WorkbenchError) as caught:
            self.shop.payment_event(expired, at=deadline)
        self.assertEqual(caught.exception.code, "IDEMPOTENCY_CONFLICT")
        self.assertFalse(
            self.shop.payment_event(
                expired.model_copy(update={"event_id": "timeout"}), at=deadline
            )["applied"]
        )
        self.assertEqual(self.sku()["available_qty"], 1)
        self.assertEqual(
            self.engine.get_ticket_detail("TK-1003")["order"]["version"], 3
        )

    def test_late_payment_of_expired_hold_never_overwrites_another_hold(self) -> None:
        old, deadline = self.reserve()
        self.shop.expire_due(at=deadline)
        previous = self.engine.get_ticket_detail("TK-1003")["proposals"][0]
        replacement = self.engine.save_proposal(
            "TK-1003", DraftProposal.model_validate(previous["params"])
        )["active_proposal"]
        new_id = replacement["proposal_id"]
        self.engine.execute_proposal(
            "TK-1003", new_id, idempotency_key="new-op", supervisor_approved=True
        )
        self.shop.payment_event(
            PaymentEvent(
                event_id="late",
                proposal_id=old,
                kind="paid",
                amount_cents=2000,
            )
        )
        current = self.engine.get_ticket_detail("TK-1003")
        self.assertEqual(current["hold"]["proposal_id"], new_id)
        self.assertEqual(current["ticket"]["status"], "awaiting_payment")
        self.assertEqual(self.engine.dashboard()["needs_reconciliation"], 1)
        self.shop.payment_event(
            PaymentEvent(
                event_id="new",
                proposal_id=new_id,
                kind="paid",
                amount_cents=2000,
            )
        )
        self.assertEqual(
            self.engine.get_ticket_detail("TK-1003")["ticket"]["status"], "resolved"
        )
        self.assertEqual(self.sku()["available_qty"], 1)

    def test_legal_next_order_change_before_readback(self) -> None:
        prop = self.engine.get_ticket_detail("TK-1001")["active_proposal"]

        def ship(stage: str) -> None:
            if stage == "before_readback":
                self.shop.ship_order("ORD-20261201", 2)

        result = self.engine.execute_proposal(
            "TK-1001", prop["proposal_id"], idempotency_key="address", fault_hook=ship
        )
        self.assertEqual(result["new_order_version"], 2)
        self.assertTrue(result["readback_verified"])
        self.assertEqual(
            self.engine.get_ticket_detail("TK-1001")["order"]["status"], "shipped"
        )

    def test_precommit_hook_observes_uncommitted_work_rolled_back(self) -> None:
        prop = self.engine.get_ticket_detail("TK-1003")["active_proposal"]

        def interrupt(stage: str) -> None:
            if stage == "before_commit":
                raise TimeoutError

        with self.assertRaises(TimeoutError):
            self.engine.execute_proposal(
                "TK-1003",
                prop["proposal_id"],
                idempotency_key="pre",
                supervisor_approved=True,
                fault_hook=interrupt,
            )
        self.assertEqual(self.sku()["available_qty"], 2)
        self.assertEqual(
            self.engine.get_ticket_detail("TK-1003")["ticket"]["status"], "proposed"
        )
        with self.store.connect() as conn:
            for table in (
                "refund_ledger",
                "inventory_movements",
                "order_changes",
                "exchange_holds",
                "idempotency_receipts",
            ):
                self.assertEqual(
                    conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0], 0
                )


class ExperimentTests(unittest.TestCase):
    def test_all_schedules_have_real_success_criteria(self) -> None:
        report = run_scenarios()
        self.assertTrue(report["passed"], report)
        self.assertEqual(len(report["scenarios"]), len(SCENARIOS))
        evidence = {r["id"]: r["evidence"] for r in report["scenarios"]}
        self.assertEqual(evidence["duplicate"]["receipts"], 1)
        self.assertEqual(evidence["duplicate"]["replays"], 5)
        self.assertEqual(evidence["missing"]["manual_reviews"], 1)
        self.assertFalse(evidence["missing"]["inventory"][0]["balanced"])
        self.assertEqual(evidence["price"]["ledger"], [])
        self.assertTrue(all(len(row["trace"]) >= 2 for row in report["scenarios"]))

    def test_more_stock_than_requests_is_not_overselling(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            report = stress(Store(Path(folder) / "stock.db"), concurrency=3, stock=15)
        self.assertEqual(report["exchange_committed"], 3)
        self.assertEqual(report["final_stock"], 12)
        self.assertTrue(report["passed"], report)
