"""真多线程并发压测：防超卖、防超退、乐观锁冲突与并发幂等重放。"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import tempfile
import unittest

from toolflow import AfterSalesEngine, DraftProposal, ProposalItem, Store, WorkbenchError
from toolflow.seed import seed_demo_data


class ConcurrencyTests(unittest.TestCase):
    def test_50_concurrent_exchange_and_refund_stress(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = AfterSalesEngine.run_self_stress_test(
                str(Path(tmp) / "stress.sqlite3"), concurrency=50, stock=10
            )
            self.assertTrue(report["passed"], msg=str(report))
            self.assertEqual(report["exchange_succeeded"], 10)
            self.assertEqual(report["exchange_blocked"], 40)
            self.assertEqual(report["final_stock"], 0)
            self.assertEqual(report["oversell_count"], 0)
            self.assertEqual(report["refund_succeeded"], 1)
            self.assertEqual(report["refund_blocked"], 49)
            self.assertEqual(report["total_refunded_cents"], 10_000)
            self.assertFalse(report["over_refund"])

    def test_dual_agent_optimistic_lock_conflict(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "opt.sqlite3")
            engine = AfterSalesEngine(store)
            seed_demo_data(store, engine)

            # 两个客服基于同一个 ORD-20261202 (v1) 分别生成改址与取消方案
            t_cancel = engine.get_ticket_detail("TK-1002")
            t_addr = engine.create_ticket(
                order_id="ORD-20261202", subject="并发改址", customer_message="改到新地址"
            )
            p_addr = engine.save_proposal(
                t_addr["ticket"]["ticket_id"],
                DraftProposal(
                    action="modify_address",
                    new_address={
                        "recipient": "周晴", "phone": "13987654321",
                        "province": "浙江", "city": "杭州", "detail": "并发新路 9 号",
                    },
                ),
            )["active_proposal"]
            p_cancel = t_cancel["active_proposal"]

            outcomes: list[str] = []
            with ThreadPoolExecutor(max_workers=2) as pool:
                futs = [
                    pool.submit(
                        engine.execute_proposal, "TK-1002", p_cancel["proposal_id"],
                        idempotency_key="dual-cancel", supervisor_approved=True,
                    ),
                    pool.submit(
                        engine.execute_proposal, t_addr["ticket"]["ticket_id"], p_addr["proposal_id"],
                        idempotency_key="dual-addr", supervisor_approved=True,
                    ),
                ]
                for fut in as_completed(futs):
                    try:
                        fut.result()
                        outcomes.append("ok")
                    except WorkbenchError as err:
                        outcomes.append(err.code)

            self.assertEqual(outcomes.count("ok"), 1)
            self.assertEqual(outcomes.count("ORDER_VERSION_CONFLICT"), 1)

    def test_concurrent_identical_idempotency_key_executes_once(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            store = Store(Path(tmp) / "idem.sqlite3")
            engine = AfterSalesEngine(store)
            seed_demo_data(store, engine)
            prop = engine.get_ticket_detail("TK-1002")["active_proposal"]

            results = []
            with ThreadPoolExecutor(max_workers=12) as pool:
                futs = [
                    pool.submit(
                        engine.execute_proposal, "TK-1002", prop["proposal_id"],
                        idempotency_key="same-click-key",
                    )
                    for _ in range(12)
                ]
                for fut in as_completed(futs):
                    results.append(fut.result())

            self.assertEqual(sum(1 for r in results if not r["replayed"]), 1)
            self.assertEqual(sum(1 for r in results if r["replayed"]), 11)
            with store.connect() as conn:
                ledger_rows = conn.execute(
                    "SELECT COUNT(*) FROM refund_ledger WHERE order_id = 'ORD-20261202'"
                ).fetchone()[0]
            self.assertEqual(ledger_rows, 1)


if __name__ == "__main__":
    unittest.main()
