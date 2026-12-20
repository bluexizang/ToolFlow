"""业务规则、金额精算、风险分级与提案状态机测试。"""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from toolflow import (
    Address,
    AfterSalesEngine,
    DraftProposal,
    PolicyConfig,
    ProposalItem,
    Store,
    WorkbenchError,
)
from toolflow.seed import seed_demo_data


class PolicyAndEngineTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "test.sqlite3"
        self.store = Store(self.db_path)
        self.engine = AfterSalesEngine(self.store)
        seed_demo_data(self.store, self.engine)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_l0_modify_address_executes_and_verifies_readback(self) -> None:
        detail = self.engine.get_ticket_detail("TK-1001")
        prop = detail["active_proposal"]
        self.assertEqual(prop["risk_level"], "L0")
        result = self.engine.execute_proposal(
            "TK-1001", prop["proposal_id"],
            idempotency_key="k-tk1001", expected_params_hash=prop["params_hash"],
        )
        self.assertTrue(result["ok"])
        self.assertTrue(result["readback_verified"])
        self.assertEqual(result["new_order_version"], 2)
        after = self.engine.get_ticket_detail("TK-1001")
        self.assertEqual(after["ticket"]["status"], "resolved")
        self.assertIn("漕河泾田林路", after["order"]["shipping_address"]["detail"])

    def test_l0_auto_execute_policy(self) -> None:
        auto_engine = AfterSalesEngine(self.store, PolicyConfig(auto_execute_l0=True))
        ticket = auto_engine.create_ticket(
            order_id="ORD-20261202", subject="自动取消测试", customer_message="不想要了取消"
        )
        updated = auto_engine.save_proposal(
            ticket["ticket"]["ticket_id"],
            DraftProposal(action="cancel_order", reason="规则内自动取消"),
        )
        self.assertEqual(updated["ticket"]["status"], "resolved")
        self.assertEqual(updated["order"]["status"], "cancelled")
        self.assertEqual(updated["order"]["refunded_cents"], 25_900)

    def test_exchange_positive_diff_and_low_stock_l2_gate(self) -> None:
        detail = self.engine.get_ticket_detail("TK-1003")
        prop = detail["active_proposal"]
        # 护眼台灯 Pro 259 -> 深空灰 279，补差 20 元；库存 2 -> 1 触发 L2。
        self.assertEqual(prop["risk_level"], "L2")
        self.assertEqual(prop["computed_refund_cents"], 0)
        self.assertEqual(prop["computed_charge_cents"], 2_000)

        with self.assertRaises(WorkbenchError) as ctx:
            self.engine.execute_proposal(
                "TK-1003", prop["proposal_id"], idempotency_key="k-tk1003-unapproved"
            )
        self.assertEqual(ctx.exception.code, "SUPERVISOR_REQUIRED")

        result = self.engine.execute_proposal(
            "TK-1003", prop["proposal_id"],
            idempotency_key="k-tk1003-ok", supervisor_approved=True,
        )
        self.assertTrue(result["readback_verified"])
        self.assertEqual(result["charge_cents"], 2_000)
        skus = {s["sku_id"]: s["available_qty"] for s in self.engine.list_skus()}
        self.assertEqual(skus["SKU-LMP-GRY"], 1)

    def test_exchange_negative_diff_refunds_difference(self) -> None:
        detail = self.engine.get_ticket_detail("TK-1003")
        bottle = next(i for i in detail["order"]["items"] if i["sku_id"] == "SKU-BOT-BLK")
        # 水瓶 129 -> 拉丝银 119，应退差价 10 元
        saved = self.engine.save_proposal(
            "TK-1003",
            DraftProposal(
                action="exchange_items",
                items=[ProposalItem(order_item_id=bottle["id"], qty=1, new_sku_id="SKU-BOT-SLV")],
            ),
        )
        prop = saved["active_proposal"]
        self.assertEqual(prop["computed_refund_cents"], 1_000)
        self.assertEqual(prop["computed_charge_cents"], 0)
        res = self.engine.execute_proposal("TK-1003", prop["proposal_id"], idempotency_key="k-neg-diff")
        self.assertEqual(res["refund_cents"], 1_000)
        self.assertTrue(res["readback_verified"])

    def test_partial_return_and_second_return_cannot_exceed_paid(self) -> None:
        d1 = self.engine.get_ticket_detail("TK-1004")
        p1 = d1["active_proposal"]
        self.assertEqual(p1["computed_refund_cents"], 39_900)
        self.engine.execute_proposal("TK-1004", p1["proposal_id"], idempotency_key="k-ret-1")

        # 同一订单再开一张工单：试图退 2 件应立即被拦截（仅剩 1 件）
        t2 = self.engine.create_ticket(
            order_id="ORD-20261204", subject="再退两把", customer_message="再退两把"
        )
        item_id = t2["order"]["items"][0]["id"]
        with self.assertRaises(WorkbenchError) as ctx:
            self.engine.save_proposal(
                t2["ticket"]["ticket_id"],
                DraftProposal(action="return_refund", items=[ProposalItem(order_item_id=item_id, qty=2)]),
            )
        self.assertEqual(ctx.exception.code, "RETURN_QTY_EXCEEDED")

        # 合法退剩余 1 件成功，累计退款精确等于实付 798.00 元
        saved = self.engine.save_proposal(
            t2["ticket"]["ticket_id"],
            DraftProposal(action="return_refund", items=[ProposalItem(order_item_id=item_id, qty=1)]),
        )
        self.engine.execute_proposal(
            t2["ticket"]["ticket_id"], saved["active_proposal"]["proposal_id"], idempotency_key="k-ret-2"
        )
        final_order = self.engine.get_ticket_detail(t2["ticket"]["ticket_id"])["order"]
        self.assertEqual(final_order["refunded_cents"], 79_800)
        self.assertEqual(final_order["remaining_refundable_cents"], 0)

    def test_customer_message_invalidates_pending_proposal(self) -> None:
        detail = self.engine.get_ticket_detail("TK-1004")
        old_pid = detail["active_proposal"]["proposal_id"]
        updated = self.engine.add_message("TK-1004", "等等，我再想想先不退了", role="customer")
        self.assertEqual(updated["ticket"]["status"], "open")
        self.assertIsNone(updated["active_proposal"])
        with self.assertRaises(WorkbenchError) as ctx:
            self.engine.execute_proposal("TK-1004", old_pid, idempotency_key="k-stale")
        self.assertEqual(ctx.exception.code, "PROPOSAL_NOT_PENDING")

    def test_hash_mismatch_and_invalid_state_rejected(self) -> None:
        detail = self.engine.get_ticket_detail("TK-1002")
        prop = detail["active_proposal"]
        with self.assertRaises(WorkbenchError) as ctx:
            self.engine.execute_proposal(
                "TK-1002", prop["proposal_id"],
                idempotency_key="k-bad-hash", expected_params_hash="deadbeef",
            )
        self.assertEqual(ctx.exception.code, "PROPOSAL_HASH_MISMATCH")

        # 已签收订单不允许改址
        with self.assertRaises(WorkbenchError) as ctx2:
            self.engine.save_proposal(
                "TK-1004",
                DraftProposal(
                    action="modify_address",
                    new_address=Address(recipient="A", phone="13800001111", province="上海", city="上海", detail="路1号"),
                ),
            )
        self.assertEqual(ctx2.exception.code, "INVALID_ORDER_STATE")

    def test_frequent_customer_triggers_l2_risk(self) -> None:
        # 演示数据中林致远（C-101）已有 TK-1001 和 TK-1005，再建 1 张达阈值 3 -> L2
        t = self.engine.create_ticket(
            order_id="ORD-20261201", subject="第三次售后", customer_message="改地址"
        )
        saved = self.engine.save_proposal(
            t["ticket"]["ticket_id"],
            DraftProposal(
                action="modify_address",
                new_address=Address(recipient="林致远", phone="13812345678", province="上海", city="上海", detail="新路2号"),
            ),
        )
        self.assertEqual(saved["active_proposal"]["risk_level"], "L2")
        self.assertTrue(any("频次风控" in r for r in saved["active_proposal"]["reasons"]))

    def test_reject_proposal_closes_ticket(self) -> None:
        detail = self.engine.get_ticket_detail("TK-1005")
        pid = detail["active_proposal"]["proposal_id"]
        after = self.engine.reject_proposal("TK-1005", pid, note="仅退款不符合政策")
        self.assertEqual(after["ticket"]["status"], "rejected")
        self.assertEqual(after["order"]["refunded_cents"], 0)


if __name__ == "__main__":
    unittest.main()
