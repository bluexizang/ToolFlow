"""崩溃恢复、幂等重放与写后回读不一致停机测试。"""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from toolflow import AfterSalesEngine, Store, WorkbenchError
from toolflow.seed import seed_demo_data

WORKER = Path(__file__).parent / "crash_worker.py"


class RecoveryTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "recovery.sqlite3"
        self.store = Store(self.db_path)
        self.engine = AfterSalesEngine(self.store)
        seed_demo_data(self.store, self.engine)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_crash_before_commit_rolls_back_cleanly(self) -> None:
        prop = self.engine.get_ticket_detail("TK-1002")["active_proposal"]
        proc = subprocess.run(
            [sys.executable, str(WORKER), str(self.db_path), "TK-1002", prop["proposal_id"], "crash-pre", "before_commit"],
            check=False,
        )
        self.assertEqual(proc.returncode, 99)

        # 事务完整回滚：订单仍是 pending_shipment，退款为 0
        mid = self.engine.get_ticket_detail("TK-1002")
        self.assertEqual(mid["order"]["status"], "pending_shipment")
        self.assertEqual(mid["order"]["refunded_cents"], 0)
        self.assertEqual(mid["ticket"]["status"], "proposed")

        # 随后用同一个幂等键重试可正常提交一次
        res = self.engine.execute_proposal("TK-1002", prop["proposal_id"], idempotency_key="crash-pre")
        self.assertFalse(res["replayed"])
        self.assertTrue(res["readback_verified"])

    def test_crash_after_commit_replays_receipt_without_double_refund(self) -> None:
        prop = self.engine.get_ticket_detail("TK-1004")["active_proposal"]
        proc = subprocess.run(
            [sys.executable, str(WORKER), str(self.db_path), "TK-1004", prop["proposal_id"], "crash-post", "after_commit"],
            check=False,
        )
        self.assertEqual(proc.returncode, 99)

        # 重启后以同一幂等键再次调用，必须返回旧回执，绝不重复退款
        replay = self.engine.execute_proposal("TK-1004", prop["proposal_id"], idempotency_key="crash-post")
        self.assertTrue(replay["replayed"])
        self.assertEqual(replay["refund_cents"], 39_900)
        with self.store.connect() as conn:
            cnt = conn.execute(
                "SELECT COUNT(*) FROM refund_ledger WHERE order_id = 'ORD-20261204'"
            ).fetchone()[0]
        self.assertEqual(cnt, 1)

    def test_idempotency_key_conflict_rejected(self) -> None:
        p1 = self.engine.get_ticket_detail("TK-1001")["active_proposal"]
        p2 = self.engine.get_ticket_detail("TK-1002")["active_proposal"]
        self.engine.execute_proposal("TK-1001", p1["proposal_id"], idempotency_key="shared-key")
        with self.assertRaises(WorkbenchError) as ctx:
            self.engine.execute_proposal("TK-1002", p2["proposal_id"], idempotency_key="shared-key")
        self.assertEqual(ctx.exception.code, "IDEMPOTENCY_CONFLICT")

    def test_readback_mismatch_pauses_ticket_for_reconciliation(self) -> None:
        prop = self.engine.get_ticket_detail("TK-1002")["active_proposal"]

        def tamper_after_commit(stage: str) -> None:
            if stage == "before_readback":
                with self.store.connect(write=True) as conn:
                    conn.execute(
                        "UPDATE orders SET version = version + 5 WHERE order_id = 'ORD-20261202'"
                    )

        with self.assertRaises(WorkbenchError) as ctx:
            self.engine.execute_proposal(
                "TK-1002", prop["proposal_id"],
                idempotency_key="tamper-key", fault_hook=tamper_after_commit,
            )
        self.assertEqual(ctx.exception.code, "READBACK_MISMATCH")
        after = self.engine.get_ticket_detail("TK-1002")
        self.assertEqual(after["ticket"]["status"], "needs_reconciliation")
        self.assertIn("回读不一致", after["ticket"]["last_error"])


if __name__ == "__main__":
    unittest.main()
